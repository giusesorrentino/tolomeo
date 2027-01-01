"""
The filling of the holes of a scan, for :meth:`Scan.patch <tolomeo.scan.Scan.patch>`.

Here are the bookkeeping of the holes and the fill with a spline; the constrained
realization of the noise is in :mod:`~tolomeo._signal.realization`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import make_lsq_spline
from scipy.stats import median_abs_deviation

from .._lib.messages import _warn
from .._lib.units import _SECONDS_PER_DAY
from .._signal.realization import fill_column
from ._tod import _JUMP_FACTOR

# _scan imports this module: here Scan is only an annotation
if TYPE_CHECKING:
    from ._scan import Scan

# samples fitted on each side of a gap, in units of the length of the gap
_GAP_FIT_WINDOW_FACTOR = 2

# spacing, in seconds, of the interior knots of the spline of patch(mode="spline"): the
# spline follows the variations slower than about twice the spacing, and the faster ones
# are left to the white noise. A choice, not a standard value
_SPLINE_KNOT_SPACING = 0.5


def _patch_scan(
    scan: Scan,
    mode: str,
    where: str,
    side: str,
    rngs: list[np.random.Generator],
    background: NDArray[np.bool_] | None,
    empty_spectrum: str,
    workers: int,
) -> Scan:
    """
    Insert the missing samples and fill the holes of ``scan``.

    The work of :meth:`Scan.patch <tolomeo.scan.Scan.patch>`, which checks the arguments
    and makes ``rngs``, one generator per detector. If there is nothing to fill, the copy
    has the same ``tod`` object as ``scan``.
    """
    tod, coords = scan.tod, scan.pointing
    sample_rate = tod.sample_rate

    # time from the first sample, in seconds (tod.time is in MJD). A jump is a
    # time step longer than _JUMP_FACTOR sampling steps; jump_end is the first
    # sample after it. Only the jumps inside a chunk are filled: two chunks are
    # independent, and the time between them (minutes to days) is not a gap of the
    # TOD. With "flag" no sample is inserted
    seconds = (tod.time - tod.time[0]) * _SECONDS_PER_DAY
    steps = np.diff(seconds)
    jump_end = np.flatnonzero(steps > _JUMP_FACTOR / sample_rate) + 1
    jump_end = jump_end[~np.isin(jump_end, tod.chunks)]
    if where == "flag":
        jump_end = jump_end[:0]
    jump_start = jump_end - 1  # the last sample before the jump

    # number of missing samples in every gap, and for every new sample the index
    # of the original sample it goes before. np.insert reads all the indices on
    # the original array, and inserts the values of a repeated index in order
    gap_len = np.round(steps[jump_start] * sample_rate).astype(int) - 1
    insert_index = np.repeat(jump_end, gap_len)

    # True for the original samples of the new TOD, False for the inserted ones;
    # the new samples are flagged, so that the map leaves them out
    original = np.insert(np.ones(tod.n_samples, dtype=bool), insert_index, False)
    flags = np.insert(tod.flags, insert_index, False)
    # the background on the samples of the new TOD, one column per detector (a 1D
    # one is repeated, as a read-only view); its value on the inserted samples
    # does not matter, since they are not known
    if background is not None:
        background = background.reshape(tod.n_samples, -1)
        background = np.insert(background, insert_index, True, axis=0)
        background = np.broadcast_to(background, (background.shape[0], tod.n_det))

    # the samples kept as they are: all the original ones with "gap" (the flagged
    # ones too), only the good ones with "flag" and "both", so that the flagged
    # ones are filled as well
    known = original if where == "gap" else flags
    if known.all():
        return scan.model_copy()

    # times of the new samples, one sampling step apart after the sample before
    # the gap; the original times are kept as they are
    new_seconds = [
        seconds[start] + np.arange(1, length + 1) / sample_rate
        for start, length in zip(jump_start, gap_len, strict=True)
    ]
    inserted_seconds = np.concatenate([np.empty(0), *new_seconds])
    new_times = tod.time[0] + inserted_seconds / _SECONDS_PER_DAY
    time = np.insert(tod.time, insert_index, new_times)
    seconds = (time - time[0]) * _SECONDS_PER_DAY

    # every filled sample is patched, so that the spectra use it
    patched = (
        np.zeros(tod.n_samples, dtype=bool) if tod._patched is None else tod._patched
    )
    patched = np.insert(patched, insert_index, True) | ~known

    # every boundary moves by the number of new samples before it, which
    # searchsorted counts. For a gap right on a boundary of subscans,
    # side="right" counts its samples as before the boundary (they join the
    # previous subscan), "left" as after it (they join the next one). No sample
    # goes on a boundary of chunks, so there the side does not matter
    n_before = np.searchsorted(
        insert_index, tod.segments, side="right" if side == "previous" else "left"
    )
    segments = tod.segments + n_before
    chunks = tod.chunks + np.searchsorted(insert_index, tod.chunks)

    # the new signal of all the detectors, with zeros in the new samples until
    # they are filled, one column per thread (columns do not share memory)
    signal = np.insert(tod.signal, insert_index, 0.0, axis=0)

    # stretches of the new TOD, each all known or all to fill and inside one chunk:
    # they end where `known` changes and at every boundary of chunks. A hole is a
    # stretch to fill
    edges = np.union1d(np.flatnonzero(np.diff(known.astype(np.int8))) + 1, chunks)
    starts, stops = edges[:-1], edges[1:]
    lengths = stops - starts
    is_hole = ~known[starts]

    # the windows of the spline, for mode="spline" and for the holes of
    # mode="constrained" with no spectrum. Samples fitted on each side of every
    # hole: at least _GAP_FIT_WINDOW_FACTOR times the hole and a quarter of the
    # shortest known stretch, but at most the known stretch next to it, in the
    # same chunk; none on a side where the hole touches the boundary of the chunk
    chunk_of = np.searchsorted(chunks, starts, side="right") - 1
    # (no known stretch at all: nothing to fit, and _spline_fill gives zeros)
    min_window = lengths[~is_hole].min() // 4 if (~is_hole).any() else 0
    holes = []
    for i in np.flatnonzero(is_hole):
        want = max(min_window, _GAP_FIT_WINDOW_FACTOR * lengths[i])
        left = right = 0
        if i > 0 and chunk_of[i - 1] == chunk_of[i]:
            left = min(want, lengths[i - 1])
        if i + 1 < starts.size and chunk_of[i + 1] == chunk_of[i]:
            right = min(want, lengths[i + 1])
        fit = np.r_[starts[i] - left : starts[i], stops[i] : stops[i] + right]
        holes.append((slice(starts[i], stops[i]), fit))

    if mode == "spline":

        def patch_detector(j: int) -> None:
            """The fill of every hole of detector ``j``, from its window."""
            for hole, fit in holes:
                signal[hole, j] = _spline_fill(
                    seconds[fit], signal[fit, j], seconds[hole], rngs[j]
                )

    else:
        # (detector, chunk) with no spectrum, filled with the spline; appended from
        # the threads, read after them
        no_spectrum = []

        # the spectrum of every chunk with holes, in the thread of each detector:
        # Welch on the stretches of samples that are known and inside `background`
        # (different for every detector), so that neither the fills nor the source
        # enter it. Blocks chosen on those same stretches, as estimate_inverse_noise
        # does on its own, so that a mask that cuts them still leaves whole blocks;
        # with its floor so that every variance is positive
        def patch_detector(j: int) -> None:
            """The constrained realization of detector ``j``, chunk by chunk."""
            for c, (a, b) in enumerate(pairwise(chunks)):
                rows = slice(a, b)
                cell = (rows, j)
                if known[rows].all() or not known[rows].any():
                    continue  # nothing to fill, or nothing to fill it from
                # not &=: known[rows] is a view, and known must not change
                good = known[rows]
                if background is not None:
                    good = good & background[cell]
                filled = fill_column(
                    signal[cell],
                    known[rows],
                    good,
                    time[rows],
                    sample_rate,
                    rngs[j],
                )
                if filled is None:
                    if empty_spectrum == "raise":
                        raise ValueError(
                            f"Detector {scan.channel_ids[j]} has no Welch block "
                            f"in chunk {c}: its known samples inside `background` "
                            "make no stretch as long as a block. Use a background "
                            "that masks less, or empty_spectrum='warn' to fill "
                            "these holes with the spline."
                        )
                    no_spectrum.append((j, c))
                    for hole, fit in holes:
                        if a <= hole.start < b:
                            signal[hole, j] = _spline_fill(
                                seconds[fit], signal[fit, j], seconds[hole], rngs[j]
                            )
                    continue
                signal[cell] = filled

    # one detector per thread, each with its own generator; list() raises the
    # exception of a thread, if any
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(patch_detector, range(tod.n_det)))
    if mode != "spline" and no_spectrum:
        channels = sorted({scan.channel_ids[j] for j, _ in no_spectrum})
        _warn(
            f"{len(no_spectrum)} chunks of detectors had no Welch block, and their "
            f"holes were filled with the spline (channels {channels}).",
            RuntimeWarning,
        )

    # no pointing for the new samples (NaN: they fall outside every map); the
    # position of the source, when there is one, is copied from the sample before
    # the gap. The flagged samples keep their pointing
    pointing = {
        name: np.insert(getattr(coords, name), insert_index, np.nan)
        for name in ("ra", "dec", "az", "el", "par_angle")
    }
    for name in ("source_ra", "source_dec"):
        values = getattr(coords, name)
        if values is not None:
            pointing[name] = np.insert(values, insert_index, values[insert_index - 1])

    new_tod = tod.model_copy(
        update={
            "signal": signal,
            "time": time,
            "flags": flags,
            "segments": segments,
            "chunks": chunks,
        }
    )
    new_tod._patched = patched
    return scan.model_copy(
        update={"tod": new_tod, "pointing": coords.model_copy(update=pointing)}
    )


def _spline_fill(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    x_new: NDArray[np.float64],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """
    Signal at the times ``x_new`` of a hole, from the samples ``(x, y)`` around it.

    A cubic least-squares spline fitted on ``(x, y)``, with its interior knots every
    ``_SPLINE_KNOT_SPACING`` seconds on each side of the hole and none inside it, plus
    white noise with the standard deviation of the residuals of the fit: the spline
    gives the slow part of the signal, the noise its fluctuations. When the samples
    are on one side of the hole only, or too few for the knots, the slow part is
    their mean, since a spline would extrapolate. With no sample at all, zeros.
    """
    if x.size == 0:
        return np.zeros(x_new.size)

    k = 3  # cubic
    left, right = x[x < x_new[0]], x[x > x_new[-1]]
    # interior knots from the outer end of each side towards the hole, so that the
    # last knot before the hole and the first after it are within one spacing of it
    interior = np.r_[
        np.arange(left[0], left[-1], _SPLINE_KNOT_SPACING)[1:] if left.size else [],
        np.arange(right[-1], right[0], -_SPLINE_KNOT_SPACING)[1:][::-1]
        if right.size
        else [],
    ]
    # twice as many samples as coefficients, so that the fit is well determined
    if left.size and right.size and x.size >= 2 * (interior.size + k + 1):
        knots = np.r_[[x[0]] * (k + 1), interior, [x[-1]] * (k + 1)]
        spline = make_lsq_spline(x, y, knots, k=k)
        model, model_new = spline(x), spline(x_new)
    else:
        model = np.full(x.size, y.mean())
        model_new = np.full(x_new.size, y.mean())

    # scale="normal" turns the median absolute deviation of the residuals into a
    # standard deviation for Gaussian noise (x 1.4826)
    sigma = median_abs_deviation(y - model, scale="normal")
    return model_new + sigma * rng.standard_normal(x_new.size)
