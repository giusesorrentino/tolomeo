import logging
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from ..._lib.messages import _log_progress, _warn
from ..._lib.parallel import _resolve_workers
from ..._lib.seeds import _resolve_seed
from ...map import MapGeometry
from ...scan import Scan
from .._maps import _bin
from .._noise import InverseNoise
from .._results import FillSeeds, MapResult, NoiseSims, Observation, SolverInfo
from ._baselines import Baselines, _expand, remove_baselines
from ._destripe import _pointing_and_weights, _solve_baselines, _weighted_map

logger = logging.getLogger(__name__)

__all__ = ["destriped_map"]


def _destriped_error(
    scan: Scan,
    geometry: MapGeometry,
    baselines: Baselines,
    inv_noise: InverseNoise | None,
    residual: NDArray[np.float64],
    n_sims: int,
    *,
    seed: int | None,
    workers: int,
) -> tuple[NDArray[np.float64], int]:
    r"""
    Error of every pixel of a destriped map, from ``n_sims`` maps of noise only.

    The destriper is linear: on :math:`P m + F a + n` the error of the map is what it
    makes of the noise :math:`n` alone. The noise of the simulations is the one of the
    data, ``residual``: :math:`r = y - F a - P m`. In every simulation each subscan
    :math:`k` takes a random sign :math:`s_k = \pm 1`, the same for all the detectors,

    .. math::

        n_{tj} = s_{k(t)}\, r_{tj},

    and this TOD is destriped and mapped as the data. Then

    .. math::

        \sigma_p = \sqrt{\frac{1}{n_\mathrm{sims}} \sum_i x_{i,p}^2},

    with :math:`x_i` the map of the simulation :math:`i`. The mean is not subtracted: the
    maps of noise have mean zero.

    The noise is independent only between the subscans: its correlation in time and
    between the detectors is the one of the data. What is left of the offsets and of the
    common modes in :math:`r` does not matter: with other signs it is still of the form
    :math:`F a`, and the destriper removes it. For the GLS map,
    :func:`~tolomeo.mapmaking._error._error_map` does the same, or draws the noise from
    the spectra of the detectors, independent of each other.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        The scan of the data: its pointing, flags and chunks are those of the
        simulations. It is not modified.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.
    baselines : :class:`Baselines`
        From :func:`destripe` on ``scan``: the simulations use its settings (common mode,
        length of the baselines and mask).
    inv_noise : :class:`~tolomeo.mapmaking.InverseNoise` or None
        The weights of the detectors, as for the data.
    residual : :class:`~numpy.ndarray` of float64
        The scan without ``baselines`` and without its map, 0 in the samples that are not
        used. It is not modified. Shape ``(n_samples, n_det)``.
    n_sims : int
        Number of simulations.
    seed : int or None
        Seed of the random numbers. None gives different ones at every call.
    workers : int
        Number of threads, already resolved by ``_resolve_workers``.

    Returns
    -------
    error : :class:`~numpy.ndarray` of float64
        :math:`\sigma_p`, in the unit of the map, NaN in the pixels never observed. It is
        too small where few subscans see the pixel: :func:`destriped_map` corrects it.
        Shape ``(ny, nx)``.
    n_failed : int
        Number of simulations that did not converge.

    Warns
    -----
    RuntimeWarning
        If some simulations did not converge.
    """
    rng = np.random.default_rng(seed)
    squares = []
    n_failed = 0  # simulations that did not converge
    n_subscan = len(scan.tod.segments) - 1

    for i in range(n_sims):
        _log_progress(logger, "Simulation", i, n_sims)
        # one sign per subscan, the same for all the detectors
        sign = rng.choice([-1, 1], size=(n_subscan, 1))
        signal = _expand(sign, scan.tod.segments) * residual

        tod = scan.tod.model_copy(update={"signal": signal})
        simulated = scan.model_copy(update={"tod": tod})

        # as the data: the offsets and the common modes are fitted again, with the same
        # coefficients
        found = _solve_baselines(
            simulated,
            geometry,
            inv_noise,
            baselines.coefficients,
            baseline_length=baselines.baseline_length,
            mask=baselines.mask,
            workers=workers,
            log_level=logging.DEBUG,  # the progress is that of the simulations
        )
        x = destriped_map(simulated, geometry, found, inv_noise, workers=workers).image

        n_failed += not found.converged
        squares.append(x**2)
    _log_progress(logger, "Simulation", n_sims, n_sims)

    if n_failed > 0:
        _warn(
            f"{n_failed} of the {n_sims} simulations of the error map did not "
            "converge: the errors can be wrong.",
            RuntimeWarning,
        )

    sigma_pixel = np.sqrt(np.sum(squares, axis=0) / n_sims)
    return sigma_pixel, n_failed


def destriped_map(
    scan: Scan,
    geometry: MapGeometry,
    baselines: Baselines,
    inv_noise: InverseNoise | None = None,
    *,
    min_hits_frac: float | None = None,
    error_sims: int | None = None,
    seed: int | None = 1,
    workers: int | None = -1,
) -> MapResult:
    r"""
    Map of a scan without the offsets of its baselines and its common mode: the binned
    map of :math:`y - F a`, weighted by :math:`C_n^{-1}` (Keihänen et al. 2010, eq. 10).

    With the common mode the background of the map is at 0: :func:`destripe` leaves no
    plane.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        The scan given to :func:`destripe`.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid; the map has shape ``(ny, nx)``. It may be finer than the one of
        :func:`destripe`.
    baselines : :class:`Baselines`
        The offsets, and the common mode if any, of :func:`destripe`.
    inv_noise : :class:`~tolomeo.mapmaking.InverseNoise`, optional
        The noise model given to :func:`destripe`, for the weights of the detectors.
        Defaults to ``None``: the same weight for every detector.
    min_hits_frac : float, optional
        Use only the samples that fall in the pixels with at least ``min_hits_frac`` times
        the hits of the most observed pixel, as in :func:`~tolomeo.mapmaking.gls_map`: the
        others stay empty (hits 0). At the edge of the map few detectors, in one subscan,
        see a pixel: what an offset does not remove from their TOD stays in it. Between 0
        (included) and 1 (excluded). None means every pixel. Defaults to ``None``.
    error_sims : int, optional
        Number of simulations of the noise, at least 2, for the ``error`` of every pixel:
        each one costs as much as another :func:`destripe`. The noise is the one of the
        data, the scan without ``baselines`` and without its map, with a random sign for
        every subscan: it keeps the correlation between the detectors. The offsets and
        the common modes are fitted again in every simulation, on ``geometry``, so their
        error is in the map too.

        The map comes from the same subscans, so the error of pixel :math:`p` is divided
        by :math:`\sqrt{1 - \sum_k h_{kp}^2}`, with :math:`h_{kp}` the fraction of its
        weight that comes from subscan :math:`k`: it is the :math:`n - 1` of a variance,
        and with one subscan the error is not known (NaN). For the same reason more
        simulations than subscans in a pixel add little. What repeats in all the subscans,
        as the errors of the gains, is not noise and is not in the error: half the
        difference of the maps of two halves of the detectors shows it.
        Defaults to ``None``: no error map.
    seed : int or None, optional
        Seed of the simulations. None draws a new one at every call. The one used is in
        ``noise_sims.seed`` of the result. Defaults to ``1``.
    workers : int or None, optional
        Threads of the pointing and of the simulations, with the convention of
        :func:`~tolomeo.mapmaking.gls_map`. Defaults to ``-1``: all the cores.

    Returns
    -------
    :class:`~tolomeo.mapmaking.MapResult`
        The map, with the hits, the weight map, ``n_iter`` and ``residual`` of
        ``baselines`` and the metadata of the scan (unit, frequency, gain, source,
        MJD), as from :func:`~tolomeo.mapmaking.gls_map`. With ``error_sims``, also
        ``error``, NaN in the pixels seen by fewer than two subscans.

    Raises
    ------
    ValueError
        If ``baselines`` is not of ``scan`` (another number of samples or of
        detectors), if ``min_hits_frac`` is not in [0, 1), or if ``error_sims`` is less
        than 2.
    """
    if min_hits_frac is not None and not 0.0 <= min_hits_frac < 1.0:
        raise ValueError(f"`min_hits_frac` must be in [0, 1), got {min_hits_frac}.")
    if error_sims is not None and error_sims < 2:
        raise ValueError(f"`error_sims` must be at least 2, got {error_sims}.")

    destriped = remove_baselines(scan, baselines)
    cleaned = destriped.tod.signal

    workers = _resolve_workers(workers)

    pixels, used, weights = _pointing_and_weights(scan, geometry, inv_noise, workers)

    hits = _bin(pixels, used, geometry.n_pixels).astype(np.int64)

    # pixels with too few hits: their samples are not used, and the pixels stay empty
    if min_hits_frac is not None:
        keep = hits >= min_hits_frac * hits.max()
        n_pix_drop = int(((hits > 0) & ~keep).sum())
        n_samp_drop = int(hits[~keep].sum())
        # pixels is 0 where used is False, so keep[pixels] is always a valid index
        used &= keep[pixels]
        logger.info(
            f"[POINTING] min_hits_frac = {min_hits_frac}: {n_samp_drop} samples in "
            f"{n_pix_drop} pixels with fewer than {min_hits_frac * hits.max():.0f} hits "
            "are not used"
        )
        hits[~keep] = 0

    image, den = _weighted_map(cleaned, pixels, used, weights, geometry)

    error, noise_sims = None, None
    if error_sims is not None:
        logger.info(f"[DESTRIPER] Error map from {error_sims} simulations of the noise")
        seed = _resolve_seed(seed)

        # the residual: the TOD without its map read back along the pointing
        flat_img = image.ravel()
        cleaned -= flat_img[pixels]
        cleaned[~used] = 0.0

        error, n_failed = _destriped_error(
            scan,
            geometry,
            baselines,
            inv_noise,
            cleaned,
            error_sims,
            seed=seed,
            workers=workers,
        )

        error[den == 0] = np.nan  # the simulations have all the pixels

        # the map is made from the same subscans: the n - 1 of a variance
        sum_w2 = np.zeros(geometry.n_pixels)
        for start, stop in pairwise(scan.tod.segments):
            rows = slice(start, stop)
            w = _bin(pixels[rows], used[rows], geometry.n_pixels, weights=weights)
            sum_w2 += w**2

        tot = np.where(den > 0, den, 1)
        left = 1 - sum_w2.reshape(den.shape) / tot**2

        # with one subscan `left` is 0 up to rounding, also below 0
        error = np.divide(
            error,
            np.sqrt(np.maximum(left, 0)),
            where=left > 1e-6,
            out=np.full_like(error, np.nan),
        )

        noise_sims = NoiseSims(n_sims=error_sims, n_failed=n_failed, seed=seed)

    el = np.rad2deg(scan.pointing.el)
    mean_el = np.nanmean(el[used.any(axis=1)])

    return MapResult(
        image=image,
        hits=hits.reshape(image.shape),
        weights=den,
        error=error,
        geometry=geometry,
        unit=scan.tod.unit,
        temperature_type=scan.tod.temperature_type,
        frequency=scan.tod.frequency,
        gain=scan.tod.gain,
        solver=SolverInfo(
            name="cg",
            n_iter=baselines.n_iter,
            residual=baselines.residual,
            converged=baselines.converged,
        ),
        noise_sims=noise_sims,
        fill_seeds=FillSeeds(patch=scan.tod.patch_seeds),
        observation=Observation(
            source_name=scan.pointing.source_name,
            mjd=float(np.nanmin(scan.tod.time)),
            mean_elevation=float(mean_el),
        ),
    )
