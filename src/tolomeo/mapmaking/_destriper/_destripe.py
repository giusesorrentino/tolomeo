import logging

import numpy as np
from numpy.typing import NDArray
from scipy.stats import median_abs_deviation

from ..._lib.messages import _warn
from ..._lib.parallel import _resolve_workers
from ..._lib.units import _ARCSEC_PER_RAD
from ..._signal.common_mode import decompose
from ..._typing import ResidualNorm
from ...coordinates._transforms import radec2xy, rot
from ...map import MapGeometry
from ...masks import RadiusMask
from ...scan import Scan
from .._binning import _bin
from .._noise import InverseNoise
from .._pointing import _pointing_matrix
from .._solver import _conjugate_gradient
from ._baselines import (
    Baselines,
    _baseline_starts,
    _expand,
    _linked_baselines,
    _sum_baselines,
    remove_baselines,
)
from ._operators import CommonModeOperator, DestripingOperator

logger = logging.getLogger(__name__)

# the fit of the plane of the map in destripe without a mask: the pixels farther than
# _PLANE_CLIP standard deviations from the plane are the source, and are left out; the
# fit is repeated until they do not change, _PLANE_MAXITER times at most
_PLANE_CLIP = 3.0
_PLANE_MAXITER = 100

__all__ = ["destripe"]


def _pointing_and_weights(
    scan: Scan,
    geometry: MapGeometry,
    inv_noise: InverseNoise | None,
    workers: int,
) -> tuple[NDArray[np.uintp], NDArray[np.bool_], NDArray[np.float64]]:
    """
    Pixel of every sample, whether it is used, and the weight of every detector: what
    :func:`destripe` and :func:`destriped_map` both need.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        The scan, with its pointing, its detector offsets and its flags.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.
    inv_noise : :class:`~tolomeo.mapmaking.InverseNoise` or None
        Noise model of ``scan``, whose ``lag_zero`` are the weights; None gives the
        same weight, 1, to every detector.
    workers : int
        Threads of the pointing, already resolved by ``_resolve_workers``.

    Returns
    -------
    pixels : :class:`~numpy.ndarray` of uintp
        Flat pixel of every sample (``_pointing_matrix``). Shape ``(n_samples, n_det)``.
    used : :class:`~numpy.ndarray` of bool
        True for the samples inside the map and not flagged in ``scan.tod.flags``.
        Shape ``(n_samples, n_det)``.
    weights : :class:`~numpy.ndarray` of float64
        :math:`C_n^{-1}` of every detector, up to a common factor. Shape ``(n_det,)``.

    Raises
    ------
    ValueError
        If ``inv_noise`` is not of the detectors of ``scan``.
    """
    pixels, valid = _pointing_matrix(
        coords=scan.pointing, offsets=scan.offsets, geometry=geometry, workers=workers
    )
    used = valid & scan.tod.flags[:, None]

    if inv_noise is None:
        weights = np.ones(scan.tod.n_det)
    else:
        inv_noise.check_scan(scan)
        weights = inv_noise.lag_zero

    return pixels, used, weights


def _weighted_map(
    signal: NDArray[np.float64],
    pixels: NDArray[np.uintp],
    used: NDArray[np.bool_],
    weights: NDArray[np.float64],
    geometry: MapGeometry,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Binned map of a TOD, with the weights of the detectors.

    Parameters
    ----------
    signal : :class:`~numpy.ndarray` of float64
        The TOD. Shape ``(n_samples, n_det)``.
    pixels, used, weights : :class:`~numpy.ndarray`
        From :func:`_pointing_and_weights`.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.

    Returns
    -------
    image : :class:`~numpy.ndarray` of float64
        The map, NaN in the pixels without samples. Shape ``(ny, nx)``.
    den : :class:`~numpy.ndarray` of float64
        Weight map, 0 in the pixels without samples. Shape ``(ny, nx)``.
    """
    num = _bin(pixels, used, geometry.n_pixels, values=signal, weights=weights)
    den = _bin(pixels, used, geometry.n_pixels, weights=weights)
    image = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

    shape = (geometry.ny, geometry.nx)
    return image.reshape(shape), den.reshape(shape)


def _plane_as_baselines(
    plane: NDArray[np.float64],
    scan: Scan,
    geometry: MapGeometry,
    starts: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""
    A plane of the map read along the pointing, as offsets and common mode.

    On the plane :math:`c_0 + \mathbf g \cdot \mathbf r` the detector :math:`j`, at
    :math:`\mathbf o_j` from the boresight :math:`\mathbf r_t`, reads

    .. math::

        \big[c_0 + \mathbf g \cdot (\mathbf r_t + \bar{\mathbf o})\big]
        + \mathbf g \cdot (\mathbf o_j - \bar{\mathbf o}),

    with :math:`\bar{\mathbf o}` the mean of :math:`\mathbf o_j` over the detectors.
    The first term is the same for all of them, a common mode; the second does not
    depend on the boresight, an offset. With ``frame="radec"`` :math:`\mathbf o_j`
    turns with the parallactic angle, which hardly changes in a subscan: the offset is
    the mean over the baseline.

    Parameters
    ----------
    plane : :class:`~numpy.ndarray` of float64
        The plane in every pixel, from :func:`_fit_plane`. Shape ``(ny, nx)``.
    scan : :class:`~tolomeo.scan.Scan`
        The scan, with its pointing and its detector offsets.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid of ``plane``.
    starts : :class:`~numpy.ndarray` of int64
        Boundaries of the baselines (:func:`_baseline_starts`). Shape
        ``(n_baselines + 1,)``.

    Returns
    -------
    amplitudes : :class:`~numpy.ndarray` of float64
        The offsets, with zero mean over the detectors. Shape ``(n_baselines, n_det)``.
    common_mode : :class:`~numpy.ndarray` of float64
        The common mode, 0 in the samples without pointing (NaN). Shape
        ``(n_samples,)``.
    """
    ny, nx = plane.shape
    pixel_size = geometry.pixel_size / _ARCSEC_PER_RAD  # arcsec -> radians
    slope_x = (plane[0, -1] - plane[0, 0]) / ((nx - 1) * pixel_size)
    slope_y = (plane[-1, 0] - plane[0, 0]) / ((ny - 1) * pixel_size)

    # boresight on the map, and the slopes along the offsets lon and lat, as the
    # positions of the detectors in _pointing_matrix
    coords = scan.pointing
    x, y = radec2xy(
        coords.ra, coords.dec, *geometry.center, projection=geometry.projection
    )
    if geometry.frame == "azel":
        x, y = rot(-x, y, -coords.par_angle)
        slope_lon = np.full_like(x, slope_x)
        slope_lat = np.full_like(x, slope_y)
    else:
        x = -x
        slope_lon, slope_lat = rot(slope_x, slope_y, -coords.par_angle)

    lon, lat = scan.offsets["lon"], scan.offsets["lat"]

    # the center of the map, x = y = 0, is where the plane has its mean
    common_mode = plane.mean() + slope_x * x + slope_y * y
    common_mode += slope_lon * lon.mean() + slope_lat * lat.mean()

    slopes = np.stack([slope_lon, slope_lat], axis=1)  # (n_samples, 2)
    known = np.isfinite(slopes)
    n_known = np.maximum(_sum_baselines(known.astype(np.float64), starts), 1.0)
    means = _sum_baselines(np.where(known, slopes, 0.0), starts) / n_known
    amplitudes = means @ np.stack([lon - lon.mean(), lat - lat.mean()])

    return amplitudes, np.where(np.isfinite(common_mode), common_mode, 0.0)


def _fit_plane(
    image: NDArray[np.float64],
    weights: NDArray[np.float64],
    background: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    r"""
    Plane :math:`c_0 + c_x x + c_y y` of a map, from the pixels without the source.

    The coefficients minimize :math:`\sum_p w_p (m_p - c_0 - c_x x_p - c_y y_p)^2`, with
    :math:`w_p` the weight map: the pixels of the edge, seen a few times, count less.

    Without ``background`` the source is found by its amplitude. The fit starts from all
    the pixels; those whose residual, times :math:`\sqrt{w_p}`, is farther than
    ``_PLANE_CLIP`` standard deviations from the median are left out, and the fit is
    repeated until they do not change. The standard deviation comes from the median
    absolute deviation, which the source hardly changes.

    Parameters
    ----------
    image : :class:`~numpy.ndarray` of float64
        The map, NaN in the pixels without samples. Shape ``(ny, nx)``.
    weights : :class:`~numpy.ndarray` of float64
        Weight map, 0 in the pixels without samples. Shape ``(ny, nx)``.
    background : :class:`~numpy.ndarray` of bool, optional
        True for the pixels without the source, the only ones used. Shape ``(ny, nx)``.
        Defaults to ``None``: found by their amplitude.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The plane in every pixel, also in those without samples. Shape ``(ny, nx)``.

    Raises
    ------
    ValueError
        If fewer than 3 pixels are left for the fit.
    """
    ny, nx = image.shape
    # from -1 to 1 over the map, so that the three columns have the same size
    y, x = np.meshgrid(np.linspace(-1, 1, ny), np.linspace(-1, 1, nx), indexing="ij")
    columns = np.stack([np.ones_like(image), x, y], axis=-1)  # (ny, nx, 3)
    root = np.sqrt(weights)

    seen = weights > 0
    used = seen if background is None else seen & background
    for _ in range(_PLANE_MAXITER):
        if used.sum() < 3:
            raise ValueError(
                f"Only {used.sum()} pixels to fit the plane of the map: it needs at "
                "least 3 outside the source. Use a smaller mask."
            )
        coefficients, *_ = np.linalg.lstsq(
            columns[used] * root[used, None], image[used] * root[used]
        )
        plane = columns @ coefficients
        if background is not None:
            break

        residual = np.where(seen, (image - plane) * root, np.nan)
        center = np.median(residual[used])
        sigma = median_abs_deviation(residual[used], scale="normal")
        # NaN is not <= : the pixels without samples stay out. A map without noise has
        # sigma = 0, and keeps the pixels on the plane
        kept = np.abs(residual - center) <= _PLANE_CLIP * sigma
        if np.array_equal(kept, used) or kept.sum() < 3:
            break
        used = kept

    return plane


def _mode_coefficients(
    scan: Scan,
    background: NDArray[np.bool_] | None,
    n_modes: int,
) -> NDArray[np.float64]:
    r"""
    How much every detector sees the strongest modes left in a destriped scan.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        The scan without the baselines of :func:`destripe` with one common mode.
    background : :class:`~numpy.ndarray` of bool, optional
        True for the samples off the source, as from the ``build`` of a mask: the source
        is in the detectors one after the other, and would be a mode. Shape
        ``(n_samples, n_det)``. None for all the samples.
    n_modes : int
        Number of modes to find.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        One column per mode, from the strongest. Shape ``(n_det, n_modes)``.
    """
    good = scan.tod.flags.copy()
    if background is not None:
        good &= background.all(axis=1)
    return decompose(scan.tod.signal[good], k=n_modes)[1].T


def _solve_baselines(
    scan: Scan,
    geometry: MapGeometry,
    inv_noise: InverseNoise | None,
    coefficients: NDArray[np.float64] | None,
    *,
    baseline_length: float | None = None,
    mask: RadiusMask | None = None,
    residual_norm: ResidualNorm = "plain",
    tol: float = 1e-6,
    maxiter: int = 300,
    workers: int | None = -1,
    log_level: int = logging.INFO,
) -> Baselines:
    """
    :func:`destripe` with the coefficients of the common modes already known.

    The simulations of the noise use it with the coefficients of the data.

    Parameters
    ----------
    coefficients : :class:`~numpy.ndarray` of float64 or None
        How much every detector sees every common mode; the first column is 1. None for a
        model without common mode. Shape ``(n_det, n_modes)``.

    The others are those of :func:`destripe`.

    Returns
    -------
    :class:`Baselines`
    """
    workers = _resolve_workers(workers)
    starts = _baseline_starts(scan.tod, baseline_length)
    pixels, in_map, weights = _pointing_and_weights(scan, geometry, inv_noise, workers)
    n_pixels = geometry.n_pixels

    # the solver works only on the offsets that the data determine
    linked = _linked_baselines(pixels, in_map, starts, n_pixels)
    used = in_map & _expand(linked, starts)

    if coefficients is not None:
        operator = CommonModeOperator(
            pixels, used, starts, weights, n_pixels, workers, coefficients
        )
    else:
        operator = DestripingOperator(pixels, used, starts, weights, n_pixels)

    # b = F^T C_n^-1 Z y: the data without their binned map, weighted, per baseline
    b = operator.right_hand_side(scan.tod.signal)

    x = np.zeros_like(b)

    n_iter, residual = _conjugate_gradient(
        b, x, operator, residual_norm, tol, maxiter, log_level
    )
    n_offsets = (len(starts) - 1) * scan.tod.n_det
    amplitudes = x[:n_offsets].reshape(len(starts) - 1, scan.tod.n_det)
    common = None

    # what is not determined is fixed here: it changes the map by a plane at most
    if coefficients is not None:
        common = x[n_offsets:].reshape(-1, coefficients.shape[1])

        # a plane of the sky is the same as offsets and a common mode: the background of
        # the map goes to 0
        cleaned = scan.tod.signal - _expand(amplitudes, starts)
        cleaned -= common @ coefficients.T
        image, den = _weighted_map(cleaned, pixels, used, weights, geometry)
        background = None
        if mask is not None:
            # a pixel is of the background if none of its samples is on the source
            on_source = used & ~mask.build(scan, geometry)
            background = _bin(pixels, on_source, n_pixels).reshape(image.shape) == 0
        plane = _fit_plane(image, den, background)
        plane_offsets, plane_common = _plane_as_baselines(plane, scan, geometry, starts)
        amplitudes += plane_offsets
        common[:, 0] += plane_common
        logger.log(
            log_level,
            "[DESTRIPER] Removed a plane: from one side of the map to the other it "
            f"changes by {plane[0, -1] - plane[0, 0]:.3g} along x and "
            f"{plane[-1, 0] - plane[0, 0]:.3g} along y ({scan.tod.unit})",
        )

    # the offsets left out of the solver: the mean of their samples goes to the level of
    # the map
    unlinked = (_sum_baselines(in_map, starts) > 0) & ~linked
    if unlinked.any():
        cleaned = scan.tod.signal - _expand(amplitudes, starts)
        if common is not None:
            cleaned -= common @ coefficients.T
        image, _ = _weighted_map(cleaned, pixels, used, weights, geometry)
        level = np.nanmedian(image)
        for k, j in zip(*np.nonzero(unlinked), strict=True):
            rows = slice(starts[k], starts[k + 1])
            amplitudes[k, j] += cleaned[rows, j][in_map[rows, j]].mean() - level
        logger.log(
            log_level,
            f"[DESTRIPER] {unlinked.sum()} of {unlinked.size} offsets have no pixel in "
            "common with the rest of the map: their samples get its median level",
        )

    if common is None:
        amplitudes -= amplitudes.mean()
    else:
        # an offset common to all the detectors of a baseline is a common mode too
        shared = amplitudes.mean(axis=1, keepdims=True)
        amplitudes -= shared
        common[:, 0] += _expand(shared, starts)[:, 0]

    return Baselines(
        amplitudes=amplitudes,
        starts=starts,
        n_iter=n_iter,
        residual=residual,
        converged=bool(residual <= tol),
        common_mode=common,
        coefficients=coefficients,
        baseline_length=baseline_length,
        mask=mask,
    )


def destripe(
    scan: Scan,
    geometry: MapGeometry,
    inv_noise: InverseNoise | None = None,
    *,
    common_mode: bool = True,
    n_modes: int = 1,
    baseline_length: float | None = None,
    mask: RadiusMask | None = None,
    residual_norm: ResidualNorm = "plain",
    tol: float = 1e-6,
    maxiter: int = 300,
    workers: int | None = -1,
    log_level: int = logging.INFO,
) -> Baselines:
    r"""
    Correlated noise of a scan, as the offsets of its baselines and a common mode: the
    solution of :math:`F^T C_n^{-1} Z F\,a = F^T C_n^{-1} Z\,y` with the conjugate
    gradient.

    The samples outside the map or flagged in ``scan.tod.flags`` are not used, as in
    :func:`~tolomeo.mapmaking.gls_map`.

    The data do not determine everything, and the map keeps what is left:

    * without the common mode its mean is arbitrary: the offsets are given zero mean
      after the solver;
    * with the common mode a gradient of the sky over the whole map is arbitrary too
      (see :class:`CommonModeOperator`), and what the solver leaves there is not a
      measurement. A plane, fitted on the pixels without the source, is moved from the
      map to the offsets and the common mode: every map of the scan without them has
      the background at 0. A real gradient of the sky as large as the field is lost;
    * without subscans in two crossed directions, a sky that changes only across the
      subscans is the same as an offset per subscan: stripes stay in the map;
    * a baseline with no pixel in common with the rest of the map, even through other
      baselines, has no level: a few at the edge, seen by one or two detectors
      (:func:`_linked_baselines`). The solver leaves them out, and then their samples
      get the median of the map as their mean, so that the raw level of the detector is
      neither in the map nor in the noise spectra. In the pixels that only they observe
      the mean along the baseline is not a measurement.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        Calibrated scan, not cleaned: a common mode or a slope removed before takes some
        sky with it, which the destriper can give back only if it is in its model.
        ``scan.tod.signal`` is ``(n_samples, n_det)`` float64 without NaN,
        ``scan.tod.flags`` is ``(n_samples,)`` bool with ``True`` for a good sample.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid of :math:`Z`, the resolution of the destriping.
    inv_noise : :class:`~tolomeo.mapmaking.InverseNoise`, optional
        Noise model of ``scan``: its ``lag_zero`` is :math:`C_n^{-1}`, up to a factor
        common to the detectors, which without the noise prior does not change the
        offsets. Defaults to ``None``: the same weight for every detector.
    common_mode : bool
        Whether the model has a common mode: one unknown per sample, the same for all
        the detectors, as the atmosphere. It assumes that the detectors have the same
        response to it, so the scan must be calibrated. Without it the noise that
        changes faster than the baselines stays in the map. Defaults to ``True``.
    n_modes : int
        Number of common modes. The first is the same for all the detectors; every other
        one has a coefficient per detector, for an atmosphere that changes over the
        array. The coefficients are found by this function: it runs with one mode, takes
        them from the TOD that is left (:func:`_mode_coefficients`), and runs again with
        all the modes. Defaults to ``1``.
    baseline_length : float, optional
        Length of a baseline, in seconds (see :func:`_baseline_starts`). Defaults to
        ``None``: one baseline per subscan.
    mask : :class:`~tolomeo.masks.RadiusMask`, optional
        Where the source is: the pixels inside its radius are not used to fit the plane.
        It is needed when the source fills a large part of the map. Not used without the
        common mode. Defaults to ``None``: the source is found by its amplitude.
    residual_norm : :class:`~tolomeo._typing.ResidualNorm`
        Norm of the relative residual that stops the solver, as in
        :func:`~tolomeo.mapmaking.gls_map`. Defaults to ``"plain"``.
    tol : float
        Relative residual at which the solver stops. Defaults to ``1e-6``.
    maxiter : int
        Maximum number of iterations of the solver. Defaults to ``300``.
    workers : int or None, optional
        Threads of the pointing and, with the common mode, of the solver, with the
        convention of :func:`~tolomeo.mapmaking.gls_map`. Defaults to ``-1``: all the
        cores.
    log_level : int
        Level of the messages: ``logging.DEBUG`` hides them, for a loop that has its own.
        Defaults to ``logging.INFO``.

    Returns
    -------
    :class:`Baselines`
        The offsets, their boundaries, the common modes with their coefficients and the
        convergence of the solver.

    Raises
    ------
    ValueError
        If ``inv_noise`` is not of the detectors of ``scan``, if ``baseline_length`` is
        not positive, if ``common_mode`` is True with a single detector, whose common
        mode would be its whole TOD, sky included, if ``n_modes`` is not between 1 and
        the number of detectors (excluded), or is more than 1 with ``common_mode`` False,
        or if ``mask`` leaves fewer than 3 pixels to fit the plane.

    Warns
    -----
    RuntimeWarning
        If the solver did not reach ``tol``. With more common modes, if the one that fits
        all of them did not: its offsets are the ones returned.
    """
    if common_mode and scan.tod.n_det == 1:
        raise ValueError(
            "The common mode needs more than one detector: with one it is the whole "
            "TOD. Use `common_mode=False`."
        )
    if not 1 <= n_modes < scan.tod.n_det:
        raise ValueError(
            f"`n_modes` must be at least 1 and less than the {scan.tod.n_det} "
            f"detectors, got {n_modes}."
        )
    if n_modes > 1 and not common_mode:
        raise ValueError("More than one common mode needs `common_mode=True`.")

    # the first mode is the same for all the detectors
    coefficients = np.ones((scan.tod.n_det, 1)) if common_mode else None

    baselines = _solve_baselines(
        scan,
        geometry,
        inv_noise,
        coefficients,
        baseline_length=baseline_length,
        mask=mask,
        residual_norm=residual_norm,
        tol=tol,
        maxiter=maxiter,
        workers=workers,
        log_level=log_level,
    )

    if n_modes > 1:
        cleaned = remove_baselines(scan, baselines)
        background = mask.build(scan, geometry) if mask is not None else None
        weights = _mode_coefficients(cleaned, background, n_modes - 1)
        coefficients = np.column_stack([coefficients, weights])

        baselines = _solve_baselines(
            scan,
            geometry,
            inv_noise,
            coefficients,
            baseline_length=baseline_length,
            mask=mask,
            residual_norm=residual_norm,
            tol=tol,
            maxiter=maxiter,
            workers=workers,
            log_level=log_level,
        )

    # the CG stopped before reaching tol: the offsets and the common modes are not the
    # solution yet. At maxiter more iterations help; before maxiter it stopped because the
    # system is singular at double precision (zero curvature)
    converged = bool(baselines.residual <= tol)
    if not converged:
        hint = (
            "Increase `maxiter`."
            if baselines.n_iter >= maxiter
            else "It stopped before `maxiter` for numerical reasons: see the log."
        )
        _warn(
            f"The destriper did not converge: residual {baselines.residual:.2e} > tol "
            f"{tol:.1e} after {baselines.n_iter} iterations. {hint}",
            RuntimeWarning,
        )

    return baselines
