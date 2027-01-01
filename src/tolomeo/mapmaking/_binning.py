"""
Sums of the samples into the pixels: the binned map, and what the GLS map and the
destriper share.
"""

from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from .._lib.parallel import _resolve_workers
from ..map import MapGeometry
from ..scan import Scan
from ._pointing import _pointing_matrix
from ._results import FillSeeds, MapResult, Observation, SolverInfo

__all__ = ["binned_map"]

# rows of the TOD summed at a time by _bin: with some hundreds of detectors a block is a
# few MB. Much smaller blocks spend the time adding maps, much larger ones are slower too
_BLOCK = 2048


def binned_map(
    scan: Scan, geometry: MapGeometry, *, workers: int | None = -1
) -> MapResult:
    """
    Mean of the samples in every pixel, with its error, for quick checks.

    A sample is used if it falls inside the map, is not flagged in ``scan.tod.flags``
    and is finite. No noise weighting: every used sample counts the same.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        ``scan.tod.signal`` is ``(n_samples, n_det)`` float64; NaN samples are skipped.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid; the maps have shape ``(ny, nx)``.
    workers : int or None, optional
        Threads of the pointing, with the convention of :func:`gls_map`. Defaults to
        ``-1``: all the cores.

    Returns
    -------
    :class:`~tolomeo.mapmaking.MapResult`
        ``image`` (mean, NaN where ``hits == 0``), ``hits`` and ``error`` (sample standard
        deviation over ``sqrt(hits)``, NaN where ``hits <= 1``), all ``(ny, nx)``. The
        error is right only for white noise, and near a bright source it is too large: the
        samples of a pixel differ also because the signal changes across it. ``solver``
        is ``"binned"``, without ``weights``; the unit and the rest come from ``scan``.
    """
    workers = _resolve_workers(workers)

    # (n_samples, n_det) signal, one column per detector
    tod = scan.tod.signal
    n_pixels = geometry.n_pixels

    # pixel of every sample and whether it falls inside the map, both (n_samples, n_det)
    pixels, valid = _pointing_matrix(scan.pointing, scan.offsets, geometry, workers)

    # a sample is used only if it is inside the map, not flagged in the TOD and finite.
    # scan.tod.flags is (n_samples,): [:, None] repeats it for every detector
    used = valid & scan.tod.flags[:, None] & np.isfinite(tod)

    # for every pixel: the number of samples (hits), the sum of their values and the sum
    # of their squared values
    hits = _bin(pixels, used, n_pixels).astype(np.int64)
    total = _bin(pixels, used, n_pixels, values=tod)
    sumsq = _bin(pixels, used, n_pixels, values=tod, power=2)

    # the mean needs at least one sample in the pixel, the standard deviation at least two
    observed = hits > 0
    observed_std = hits > 1

    mean = np.full(n_pixels, np.nan)
    var = np.full(n_pixels, np.nan)

    mean[observed] = total[observed] / hits[observed]
    # unbiased sample variance from the sums: (sum v^2 - (sum v)^2 / n) / (n - 1)
    var[observed_std] = (
        sumsq[observed_std] - total[observed_std] ** 2 / hits[observed_std]
    ) / (hits[observed_std] - 1)
    # rounding can make a tiny variance slightly negative: clip it before the square root
    std = np.sqrt(np.maximum(var, 0.0))
    # error of the mean; hits is 0 only where std is NaN
    error = std / np.sqrt(np.maximum(hits, 1))

    # flat maps back to 2-D images, (ny, nx)
    mean = mean.reshape((geometry.ny, geometry.nx))
    hits = hits.reshape((geometry.ny, geometry.nx))
    error = error.reshape((geometry.ny, geometry.nx))

    # mean elevation of the samples in the map, None if there are none
    seen = used.any(axis=1)
    mean_el = None
    if seen.any():
        mean_el = float(np.nanmean(np.rad2deg(scan.pointing.el[seen])))

    return MapResult(
        image=mean,
        hits=hits,
        error=error,
        geometry=geometry,
        unit=scan.tod.unit,
        temperature_type=scan.tod.temperature_type,
        frequency=scan.tod.frequency,
        gain=scan.tod.gain,
        solver=SolverInfo(name="binned", n_iter=0, residual=0.0),
        fill_seeds=FillSeeds(patch=scan.tod.patch_seeds),
        destriper=scan.tod.destriper,
        observation=Observation(
            source_name=scan.pointing.source_name,
            mjd=float(np.nanmin(scan.tod.time)),
            mean_elevation=mean_el,
        ),
    )


def _bin(
    pixels: NDArray[np.integer],
    used: NDArray[np.bool_],
    n_pixels: int,
    *,
    values: NDArray[np.float64] | None = None,
    power: int = 1,
    weights: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    r"""
    Sum over the used samples of every pixel.

    For every pixel :math:`p` it computes

    .. math::

        \mathrm{out}_p = \sum_j w_j \sum_{t:\ p_{tj} = p} v_{tj}^{\,k},

    where the inner sum runs over the used samples :math:`t` of detector :math:`j`
    that fall in :math:`p`, :math:`v` is ``values``, :math:`k` is ``power`` and
    :math:`w_j` is ``weights``. The map maker uses it for four sums:

    * no ``values`` and no ``weights``: the hits :math:`N_p`;
    * ``values=tod``: :math:`\sum d`, the numerator of the binned map;
    * ``values=tod`` and ``power=2``: :math:`\sum d^2`, for its standard deviation;
    * ``weights=lag_zero``: :math:`\sum_j \ell_j N_{pj}`, with :math:`N_{pj}` the
      samples of detector :math:`j` in :math:`p`: the weight map, proportional to the
      diagonal of :math:`P^T N^{-1} P` (see :class:`~tolomeo.mapmaking.InverseNoise`).

    In blocks of ``_BLOCK`` rows (:func:`_bin_block`), so that no array as large as the
    TOD is created. By rows because the TOD is stored so: one detector at a time reads a
    value every few kB, which is several times slower.

    Parameters
    ----------
    pixels, used : :class:`~numpy.ndarray`
        Pixel of every sample, and whether it is used. Shape ``(n_samples, n_det)``.
    n_pixels : int
        Pixels of the map.
    values : :class:`~numpy.ndarray` of float64, optional
        What is summed, raised to ``power``. None means 1 for every sample: the sum is
        the number of samples. It can be NaN where ``used`` is False. Shape
        ``(n_samples, n_det)``.
    power : int
        Power of ``values``. Defaults to ``1``.
    weights : :class:`~numpy.ndarray` of float64, optional
        One factor per detector, applied to its samples (for example ``lag_zero``).
        Shape ``(n_det,)``.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        Shape ``(n_pixels,)``.
    """
    n_samples = len(pixels)
    total = np.zeros(n_pixels + 1)  # the last one is the virtual pixel
    for start in range(0, n_samples, _BLOCK):
        rows = slice(start, start + _BLOCK)
        # the samples that are not used go to a virtual pixel after the last one
        block = np.where(used[rows], pixels[rows], n_pixels)

        v = None
        if values is not None:
            v = values[rows] ** power
        if weights is not None:
            v = np.broadcast_to(weights, block.shape) if v is None else v * weights

        sums = _bin_block(block, n_pixels, v)
        total += sums

    return total[:n_pixels]


def _bin_block(
    pixels: NDArray[np.integer],
    n_pixels: int,
    values: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """
    Sum over the samples of every pixel, for some rows of a TOD.

    Parameters
    ----------
    pixels : :class:`~numpy.ndarray`
        Pixel of every sample; the samples that are not used are in the virtual pixel
        ``n_pixels``. Shape ``(n_rows, n_det)``.
    n_pixels : int
        Pixels of the map.
    values : :class:`~numpy.ndarray` of float64, optional
        What is summed. None counts the samples. Shape ``(n_rows, n_det)``.

    Returns
    -------
    :class:`~numpy.ndarray`
        The last element is the virtual pixel. Shape ``(n_pixels + 1,)``.
    """
    return np.bincount(
        pixels.ravel(),
        weights=values.ravel() if values is not None else None,
        minlength=n_pixels + 1,
    )


def _unbias_error(
    error: NDArray[np.float64],
    pixels: NDArray[np.integer],
    used: NDArray[np.bool_],
    segments: NDArray[np.int64],
    weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""
    Error of a map whose noise comes from the data, without the bias of few subscans.

    The noise is the data without their map, and the map is made from the same subscans:
    the error is too small, as a variance divided by :math:`n` instead of :math:`n - 1`.
    In pixel :math:`p` it is divided by

    .. math::

        \sqrt{1 - \sum_k h_{kp}^2},

    with :math:`h_{kp}` the fraction of the weight of the pixel that comes from subscan
    :math:`k`.

    Parameters
    ----------
    error : :class:`~numpy.ndarray` of float64
        Error of every pixel, NaN where there are no samples. It is not modified. Shape
        ``(ny, nx)``.
    pixels, used : :class:`~numpy.ndarray`
        Pixel of every sample, and whether it is used. Shape ``(n_samples, n_det)``.
    segments : :class:`~numpy.ndarray` of int64
        Boundaries of the subscans. Shape ``(n_subscans + 1,)``.
    weights : :class:`~numpy.ndarray` of float64
        Weight of a sample of every detector. Shape ``(n_det,)``.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        NaN in the pixels seen by fewer than two subscans. Shape ``(ny, nx)``.
    """
    n_pixels = error.size

    # the map is made from the same subscans: the n - 1 of a variance
    sum_w2 = np.zeros(n_pixels)
    sum_w = np.zeros(n_pixels)
    for start, stop in pairwise(segments):
        rows = slice(start, stop)
        w = _bin(pixels[rows], used[rows], n_pixels, weights=weights)
        sum_w2 += w**2
        sum_w += w

    tot = np.where(sum_w > 0, sum_w, 1)
    left = 1 - sum_w2 / tot**2
    left = left.reshape(error.shape)

    # with one subscan `left` is 0 up to rounding, also below 0
    return np.divide(
        error,
        np.sqrt(np.maximum(left, 0)),
        where=left > 1e-6,
        out=np.full_like(error, np.nan),
    )
