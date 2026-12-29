"""
Welch's method on a TOD with holes: the length of the blocks, the spectrum of the good
samples only, and the preparation of a TOD for a spectral estimate.

Used by the noise model (``mapmaking``), by the plots of the spectra (``plotting``) and
by the filling of the holes (:mod:`~tolomeo._signal.realization`).
"""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import welch

from .._lib.units import _SECONDS_PER_DAY

# floor of a power spectrum, relative to its median: without it a bin with almost no
# power would get an enormous weight
_FLOOR_FACTOR = 1e-6

# largest fraction of the good samples that the automatic block length may leave in
# segments shorter than one block. A choice, not a standard value
_MAX_DISCARDED = 0.1

# smallest number of Welch blocks on the whole TOD that the automatic block length
# must leave: with K blocks a bin of the spectrum fluctuates by about 1 / sqrt(K), and
# its inverse, the weight of the map, is biased high by about 1 / (K - 1). A choice,
# not a standard value
_MIN_BLOCKS = 32


def _auto_nperseg(
    time: NDArray[np.float64],
    ok: NDArray[np.bool_],
    sample_rate: float,
) -> int:
    r"""
    Block length chosen from the segments of the TOD and from its length.

    Welch's method assumes that the samples of a block are taken every
    ``1 / sample_rate``. A segment is a run of good samples with no flagged sample
    and no gap in time inside it, and a block of ``nperseg`` samples fits in a segment
    only if the segment is at least that long; otherwise it crosses a flagged sample
    or a gap in time.

    Parameters
    ----------
    time : :class:`~numpy.ndarray`
        Time of every sample, in MJD. Shape ``(n_samples,)``.
    ok : :class:`~numpy.ndarray` of bool
        True for the good samples (``scan.tod.spectrum_flags``). Shape
        ``(n_samples,)``.
    sample_rate : float
        Sampling frequency in Hz.

    Returns
    -------
    int
        ``nperseg``, a power of two.

    Raises
    ------
    ValueError
        If no sample is good.

    Notes
    -----
    Two consecutive good samples are ``1 / sample_rate`` apart when they are
    contiguous, and at least ``2 / sample_rate`` apart when a flagged sample or a gap
    in time lies between them. The threshold ``1.5 / sample_rate`` separates the two
    cases and tolerates a small jitter of the time stamps.

    ``nperseg`` sets the frequency resolution, ``sample_rate / nperseg``, which is the
    lowest frequency above zero in the spectra, and the longest time over which the
    filter of ``gls_map`` models the noise correlations. A longer block is therefore
    better, as long as most of the samples are in segments that can hold it.

    The rule is: the longest power of two such that the segments shorter than it
    hold at most a fraction :math:`\epsilon` (``_MAX_DISCARDED``) of the good samples.
    With :math:`\ell_k` the lengths of the segments,

    .. math::

        n_{\rm perseg} = \max \left\{ 2^n \;:\;
        \frac{\sum_{\ell_k < 2^n} \ell_k}{\sum_k \ell_k} \le \epsilon,\;
        2^n \le \frac{2N}{K_{\min} + 1} \right\},

    and at least 2. The second condition keeps enough blocks in the average of
    Welch's method. The spectra are estimated on the whole TOD of :math:`N` samples,
    with blocks that overlap by half: a block of :math:`n` samples gives
    :math:`K = \lfloor (N - n) / (n/2) \rfloor + 1` blocks, and :math:`K \ge K_{\min}`
    (``_MIN_BLOCKS``) if and only if :math:`n \le 2N/(K_{\min} + 1)`. It matters for a
    continuous TOD, as a patched scan (:meth:`~tolomeo.scan.Scan.patch`): with one
    segment the first condition alone would give a block as long as the TOD, and a
    spectrum averaged over one to three blocks, whose bins fluctuate by tens of
    percent and whose inverse, the weight of the map, is biased high.

    Powers of two keep the FFTs fast. The values of :math:`\epsilon` and
    :math:`K_{\min}` are choices, not results from the literature. The segments only
    choose the length: the spectra are still estimated on the whole TOD.
    """
    # with no good sample there is no segment, and ok_idx[0] below would fail
    if not ok.any():
        raise ValueError("No good sample: cannot find the segments of the TOD.")

    # index in the full TOD of every good sample. Entry p is where the p-th good
    # sample sits, so this array converts positions in time[ok] into TOD indices
    ok_idx = np.flatnonzero(ok)

    # time between consecutive good samples, in seconds (time is in MJD, i.e. days):
    # dt[p] is the distance between the good samples p and p + 1
    dt = np.diff(time[ok]) * _SECONDS_PER_DAY

    # positions in time[ok] of the first good sample after every discontinuity:
    # where dt is longer than one sample, the good sample p + 1 starts a new segment
    after_jump = np.flatnonzero(dt > 1.5 / sample_rate) + 1

    # start of every segment (the first good sample, then the first one after every
    # jump) and its stop, one after its last good sample as in a slice
    starts = np.insert(ok_idx[after_jump], 0, ok_idx[0])
    stops = np.append(ok_idx[after_jump - 1] + 1, ok_idx[-1] + 1)

    # length of every segment, in samples
    lengths = stops - starts
    total = lengths.sum()

    # start from the longest power of two that fits in the longest segment: a longer
    # block would fit in no segment at all. bit_length gives it exactly, without the
    # rounding of a float log2
    nperseg = 1 << (int(lengths.max()).bit_length() - 1)

    # and not longer than the longest power of two that still gives _MIN_BLOCKS Welch
    # blocks on the whole TOD (see the Notes); at least 2, also for a tiny TOD
    max_nperseg = max(int(2 * time.size / (_MIN_BLOCKS + 1)), 2)
    # (and at least 2 when every segment is a single sample)
    nperseg = max(min(nperseg, 1 << (max_nperseg.bit_length() - 1)), 2)

    # halve the block until the segments shorter than it hold at most a fraction
    # _MAX_DISCARDED of the good samples. The smallest block has 2 samples, the
    # shortest that gives n_freqs >= 2
    while nperseg > 2:
        discarded = lengths[lengths < nperseg].sum() / total
        if discarded <= _MAX_DISCARDED:
            break
        nperseg //= 2

    return nperseg


def _welch_on_runs(
    x: NDArray[np.float64],
    good: NDArray[np.bool_],
    sample_rate: float,
    nperseg: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Welch's method on the runs of good samples only.

    Every run of contiguous good samples at least ``nperseg`` long gets its own
    estimate, with the blocks of :func:`scipy.signal.welch` (Hann window, half
    overlap); the estimates are averaged with the number of blocks of each run as
    weight, which is the average over all the blocks. No block crosses a bad sample,
    so the values of the bad samples never enter the spectrum. ``x`` is one detector,
    ``(n_samples,)``, or several, ``(n_samples, n_det)``, with the same ``good``: the
    spectra of all the columns come from one call of Welch per run.

    Returns
    -------
    freqs, psd : :class:`~numpy.ndarray` of float64
        Frequencies, in Hz, and one-sided PSD of every column. Shape
        ``(nperseg // 2 + 1,)`` and ``(nperseg // 2 + 1,)`` or
        ``(nperseg // 2 + 1, n_det)``. The PSD is NaN if no run holds a block.
    """
    # first and one-past-last sample of every run of good samples
    edges = np.flatnonzero(np.diff(np.r_[0, good.astype(np.int8), 0]))
    freqs = np.fft.rfftfreq(nperseg, 1 / sample_rate)
    total, n_blocks = np.zeros((freqs.size, *x.shape[1:])), 0
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if stop - start < nperseg:
            continue
        # blocks of welch with noverlap = nperseg // 2; the tail that does not fill a
        # block is dropped
        n = (stop - start - nperseg) // (nperseg // 2) + 1
        _, psd = welch(
            x[start:stop], fs=sample_rate, window="hann", nperseg=nperseg, axis=0
        )
        total += n * psd
        n_blocks += n
    if n_blocks == 0:  # no run as long as a block: no spectrum
        return freqs, np.full_like(total, np.nan)
    return freqs, total / n_blocks


def _prepare_for_spectrum(
    tod: NDArray[np.float64],
    background: NDArray[np.bool_] | None,
) -> NDArray[np.float64]:
    """
    Return a copy of ``tod`` ready for the spectral estimate.

    The masked samples (``background`` False, for instance the ones on a bright source)
    are replaced by a straight line through the good samples, and the mean of the good
    samples is subtracted. ``tod`` itself is not modified.

    Parameters
    ----------
    tod : :class:`~numpy.ndarray`
        TOD of one detector. Shape ``(n_samples,)``.
    background : :class:`~numpy.ndarray` of bool, optional
        True for the good samples. None means all the samples are good.
        Shape ``(n_samples,)``.
    """
    if background is None:
        background = np.ones(tod.shape, dtype=bool)

    if background.shape != tod.shape:
        raise ValueError("`background` must have the same shape as `tod`.")

    if not background.any():
        raise ValueError("Every sample is masked: cannot estimate the noise spectrum.")

    # work on a copy: the array we received must not change
    tod = tod.copy()

    source = ~background

    # np.interp returns only the values at the masked samples (the first argument),
    # so we write them back into tod, in the masked positions
    t = np.arange(tod.size)
    tod[source] = np.interp(t[source], t[background], tod[background])

    # the mean is computed on the good samples only
    tod -= tod[background].mean()

    return tod
