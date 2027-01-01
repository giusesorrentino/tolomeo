import logging
import time
from itertools import pairwise
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .._lib.messages import _warn
from .._lib.parallel import _resolve_workers
from .._lib.seeds import _resolve_seed
from .._typing import ResidualNorm, Solver
from ..map import MapGeometry
from ..scan import Scan
from ._error import _error_map
from ._noise import InverseNoise
from ._operators import _normal_equations
from ._pointing import _pointing_matrix
from ._results import FillSeeds, MapResult, NoiseSims, Observation, SolverInfo
from ._solver import _conjugate_gradient, _minimal_residual

__all__ = ["binned_map", "gls_map"]

logger = logging.getLogger(__name__)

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
        observation=Observation(
            source_name=scan.pointing.source_name,
            mjd=float(np.nanmin(scan.tod.time)),
            mean_elevation=mean_el,
        ),
    )


def gls_map(
    scan: Scan,
    geometry: MapGeometry,
    inv_noise: InverseNoise,
    *,
    initial_map: NDArray[np.float64] | None = None,
    solver: Solver = "cg",
    residual_norm: ResidualNorm = "plain",
    tol: float = 1e-3,
    maxiter: int = 300,
    min_hits_frac: float | None = None,
    error_sims: int | None = None,
    error_from: Literal["spectra", "data"] = "spectra",
    seed: int | None = 1,
    workers: int | None = -1,
) -> MapResult:
    """
    Generalized least squares (GLS) map of a cleaned scan.

    Solves ``A m = b`` with ``A = P^T N^-1 P`` and ``b = P^T N^-1 d`` with an iterative
    solver and the diagonal preconditioner ``M`` (see ``FUNZIONAMENTO.md``). The samples
    outside the map or flagged in ``scan.tod.flags`` are sent to a virtual pixel and
    never touch the map.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        Cleaned scan: ``scan.tod.signal`` is ``(n_samples, n_det)`` float64 without NaN,
        ``scan.tod.flags`` is ``(n_samples,)`` bool with ``True`` for a good sample.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid; the map has shape ``(ny, nx)``.
    inv_noise : :class:`~tolomeo.mapmaking.InverseNoise`
        Noise model of ``scan``, from :func:`~tolomeo.mapmaking.estimate_inverse_noise`:
        same detectors, in the same order, and same sampling frequency.
    initial_map : :class:`~numpy.ndarray` of float64, optional
        Starting point of the solver, flat (``iy * nx + ix``). None means the binned
        map: the mean of the used samples of every pixel, 0 where there is none.
        Shape ``(n_pixels,)``.
    solver : :class:`~tolomeo._typing.Solver`
        ``"cg"``, the preconditioned conjugate gradient (Fletcher-Reeves), or
        ``"minres"``, preconditioned MINRES, whose residual in the ``"m_inverse"`` norm
        decreases at every iteration. In the tests of ROMA (``README_solvers.md``) the
        CG gave maps closer to the GLS solution at the same tolerance.
        Defaults to ``"cg"``.
    residual_norm : :class:`~tolomeo._typing.ResidualNorm`
        Norm of the relative residual that stops the solver, with ``r = b - A m``
        (ROMA's ``itol`` 1, 2 and 3): ``"plain"`` is ``||r|| / ||b||``,
        ``"preconditioned"`` is ``||M^-1 r|| / ||M^-1 b||`` and ``"m_inverse"`` is
        ``sqrt(r . M^-1 r) / sqrt(b . M^-1 b)``. Defaults to ``"plain"``.
    tol : float
        Relative residual at which the solver stops. Defaults to ``1e-3``.
    maxiter : int
        Maximum number of iterations of the solver. Defaults to ``300``.
    min_hits_frac : float, optional
        Use only the samples that fall in the pixels with at least ``min_hits_frac`` times
        the hits of the most observed pixel: the others are flagged like the samples
        outside the map, and their pixels stay empty (hits 0). Between 0 (included) and 1
        (excluded). None means every pixel. Defaults to ``None``.
    error_sims : int, optional
        Number of simulations of the noise, at least 2, for the ``error`` of every pixel:
        each one costs as much as another solution of the map. Defaults to ``None``: no
        error map.
    error_from : {"spectra", "data"}
        Where the noise of the simulations comes from. ``"spectra"`` draws it from the
        spectra of ``inv_noise``, independent in every detector: the error does not have
        what is correlated between the detectors, like the residual atmosphere.
        ``"data"`` takes the data without their map and gives a random sign to every
        subscan, the same for all the detectors: the error also has the correlated noise.
        It needs many subscans in every pixel, and it is NaN where there are fewer than
        two. On a bright source it is too large: the signal changes inside a pixel, and
        what the map does not take is counted as noise. Defaults to ``"spectra"``.
    seed : int or None, optional
        Seed of the simulations. None draws a new one at every call. The one used is in
        ``noise_sims.seed`` of the result. Defaults to ``1``.
    workers : int or None, optional
        Threads of the pointing and the solver, with SciPy's convention:
        None is one thread, a positive number that many, ``-1`` all the cores, ``-2``
        all but one. Defaults to ``-1``.

    Returns
    -------
    :class:`~tolomeo.mapmaking.MapResult`
        ``image``, ``hits`` and ``weights`` with shape ``(ny, nx)``, the solver, its
        number of iterations, the final relative residual and whether it converged.
        ``image`` is NaN where ``hits == 0``. With ``error_sims``, also ``error``. A
        ``RuntimeWarning`` is issued if the solver did not converge.

    Raises
    ------
    ValueError
        If an option is out of range, if ``initial_map`` does not have one value per
        pixel, if ``inv_noise`` does not belong to ``scan`` or if no sample is used.
    """
    n_pixels = geometry.n_pixels

    # check the options first: a wrong one must fail now and not after the (slow)
    # pointing computation
    if solver not in ("cg", "minres"):
        raise ValueError(f"`solver` must be 'cg' or 'minres', got {solver!r}.")
    if residual_norm not in ("plain", "preconditioned", "m_inverse"):
        raise ValueError(
            "`residual_norm` must be 'plain', 'preconditioned' or 'm_inverse', "
            f"got {residual_norm!r}."
        )
    if min_hits_frac is not None and not 0.0 <= min_hits_frac < 1.0:
        raise ValueError(f"`min_hits_frac` must be in [0, 1), got {min_hits_frac}.")
    if error_sims is not None and error_sims < 2:
        raise ValueError(f"`error_sims` must be at least 2, got {error_sims}.")
    if error_from not in ("spectra", "data"):
        raise ValueError(
            f"`error_from` must be 'spectra' or 'data', got {error_from!r}."
        )
    if initial_map is not None and np.shape(initial_map) != (n_pixels,):
        raise ValueError(
            f"`initial_map` has shape {np.shape(initial_map)}, expected ({n_pixels},): "
            "one value per pixel of the map."
        )

    # the noise model must belong to this scan: one of another scan would give a wrong
    # map without any error
    inv_noise.check_scan(scan)

    # turn None / negative values into a number of threads, and reject 0: the same
    # number is used by the pointing and the solver
    workers = _resolve_workers(workers)

    # the time-ordered data, (n_samples, n_det)
    tod = scan.tod.signal
    n_samples, n_det = tod.shape

    logger.info(
        f"[POINTING] Projecting {n_samples} samples x {n_det} detectors on a "
        f"{geometry.nx}x{geometry.ny} "
        f"map ({geometry.projection}, pixel = {geometry.pixel_size:.2f} arcsec)"
    )

    # pointing: the pixel of every sample of every detector, and whether it falls inside
    # the map
    t0 = time.perf_counter()
    pixels, valid = _pointing_matrix(
        scan.pointing, scan.offsets, geometry, workers=workers
    )
    dt = time.perf_counter() - t0
    n_out = int((~valid).sum())

    logger.info(
        f"[POINTING] {n_out} of {valid.size} samples fall outside the map "
        f"({100 * n_out / valid.size:.1f}%), "
        f"done in {dt:.2f}s"
    )

    # a sample is used only if it is inside the map and not flagged in the TOD
    # (scan.tod.flags is (n_samples,): the [:, None] repeats it for every detector)
    valid &= scan.tod.flags[:, None]

    if not valid.any():
        raise ValueError(
            "No valid sample: all the samples fall outside the map or are flagged. "
            "Check geometry.center (radians) and the pixel size."
        )

    # hits per pixel: the samples that are used and fall in the pixel
    hits = _bin(pixels, valid, n_pixels).astype(np.int64)

    # pixels with too few hits: their samples are flagged too, and the pixels stay empty
    if min_hits_frac is not None:
        keep = hits >= min_hits_frac * hits.max()
        n_pix_drop = int(((hits > 0) & ~keep).sum())
        n_samp_drop = int(hits[~keep].sum())
        # pixels is 0 where valid is False, so keep[pixels] is always a valid index
        valid &= keep[pixels]
        hits[~keep] = 0
        logger.info(
            f"[POINTING] min_hits_frac = {min_hits_frac}: {n_samp_drop} samples in "
            f"{n_pix_drop} pixels with fewer than {min_hits_frac * hits.max():.0f} hits "
            "are not used"
        )

    # starting point of the solver: the binned map (mean of the used samples of every
    # pixel, 0 in the pixels without samples)
    if initial_map is None:
        total = _bin(pixels, valid, n_pixels, values=tod)
        initial_map = np.divide(total, hits, out=np.zeros(n_pixels), where=hits > 0)
        logger.info("[MAP] Starting the solver from the binned map")

    # the flagged samples are not dropped: they still go through the noise filter, so
    # that it sees a continuous time stream, but they point to one more unknown, the
    # virtual pixel (index n_pixels), which is thrown away at the end
    n_flagged = valid.size - np.count_nonzero(valid)
    logger.info(
        f"[MAPMAKER] {n_flagged} of {valid.size} samples are flagged "
        f"({100.0 * n_flagged / valid.size:.1f}%): "
        "they are assigned to a virtual pixel"
    )
    # np.where makes a copy (`pixels` is still needed for the weight map); the virtual
    # pixel is a scalar of the dtype of `pixels`, so that the copy keeps that dtype
    solver_pixels = np.where(valid, pixels, pixels.dtype.type(n_pixels))
    n_unknowns = n_pixels + 1

    logger.info(
        f"[MAPMAKER] Config: TOD size = {n_samples}, pixels = {n_pixels}, "
        f"detectors = {n_det}, workers = {workers}"
    )
    start_total = time.perf_counter()

    operator, b = _normal_equations(tod, solver_pixels, inv_noise, n_unknowns, workers)

    # the virtual pixel starts from 0
    x = np.zeros(n_unknowns)
    x[:n_pixels] = initial_map

    logger.info(
        f"[MAPMAKER] Launching {solver.upper()} solver "
        f"(tol = {tol:.1e}, maxiter = {maxiter})"
    )
    solve = _conjugate_gradient if solver == "cg" else _minimal_residual
    n_iter, residual = solve(b, x, operator, residual_norm, tol, maxiter)

    logger.info(
        f"[MAPMAKER] Map-making completed in {time.perf_counter() - start_total:.2f}s "
        f"(steps: {n_iter}, final residual: {residual:.3e})"
    )

    # the solver stopped before reaching tol: the map is not the GLS solution yet. At
    # maxiter more iterations help (the large scales are the last to converge); before
    # maxiter the solver stopped because the system is singular at double precision
    # (zero curvature in the CG, breakdown or condition number in MINRES)
    converged = bool(residual <= tol)
    if not converged:
        hint = (
            "Increase `maxiter`."
            if n_iter >= maxiter
            else "It stopped before `maxiter` for numerical reasons: see the log."
        )
        _warn(
            f"The solver {solver!r} did not converge: residual {residual:.2e} > tol "
            f"{tol:.1e} after {n_iter} iterations. {hint}",
            RuntimeWarning,
        )

    # weight map: for every pixel, the sum of the zero-lag weight of the detector of
    # each sample used in it (the diagonal of the preconditioner, without the virtual
    # pixel)
    weights = _bin(pixels, valid, n_pixels, weights=inv_noise.lag_zero)

    n_hit = int((hits > 0).sum())
    logger.info(
        f"[MAP] {n_hit} of {n_pixels} pixels have at least one hit "
        f"({100 * n_hit / n_pixels:.1f}%), max hits = {hits.max()}"
    )

    # the flat maps go back to 2-D, (ny, nx); the virtual pixel is dropped
    shape = (geometry.ny, geometry.nx)
    hits = hits.reshape(shape)
    image = np.where(hits > 0, x[:n_pixels].reshape(shape), np.nan)

    error, noise_sims = None, None
    if error_sims is not None:
        logger.info(f"[MAPMAKER] Error map from {error_sims} simulations of the noise")
        t0 = time.perf_counter()
        seed = _resolve_seed(seed)

        noise = None
        if error_from == "data":
            noise = scan.tod.signal - x[solver_pixels]

        del solver_pixels  # the operator keeps its own copy, by detector

        error, n_failed = _error_map(
            operator,
            inv_noise.sample_rate,
            error_sims,
            noise=noise,
            segments=scan.tod.segments,
            tol=tol,
            maxiter=maxiter,
            seed=seed,
        )
        error = np.where(hits > 0, error[:n_pixels].reshape(shape), np.nan)

        if error_from == "data":
            error = _unbias_error(
                error, pixels, valid, scan.tod.segments, inv_noise.lag_zero
            )

        noise_sims = NoiseSims(n_sims=error_sims, n_failed=n_failed, seed=seed)
        logger.info(f"[MAPMAKER] Error map done in {time.perf_counter() - t0:.2f}s")

    el = np.rad2deg(scan.pointing.el)
    mean_el = np.nanmean(el[valid.any(axis=1)])

    return MapResult(
        image=image,
        hits=hits,
        weights=weights.reshape(shape),
        error=error,
        geometry=geometry,
        unit=scan.tod.unit,
        temperature_type=scan.tod.temperature_type,
        frequency=scan.tod.frequency,
        gain=scan.tod.gain,
        solver=SolverInfo(
            name=solver, n_iter=n_iter, residual=residual, converged=converged
        ),
        noise_sims=noise_sims,
        fill_seeds=FillSeeds(patch=scan.tod.patch_seeds, source=inv_noise.seed),
        observation=Observation(
            source_name=scan.pointing.source_name,
            mjd=float(np.nanmin(scan.tod.time)),
            mean_elevation=float(mean_el),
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
