r"""
Fit of a compact source directly on the TOD, without a map.

The map solves :math:`(P^T N^{-1} P)\,m = P^T N^{-1} d`, with one unknown per pixel. Here
the sky is a model with a few parameters :math:`\theta`, a planet seen by a beam with a core
and a halo, and the TOD is :math:`d = m(\theta) + n`. Around some parameters the model is
linear, with the derivatives :math:`J = \partial m / \partial\theta` in the place of the
pointing :math:`P`:

.. math::

    (J^T N^{-1} J)\,\delta\theta = J^T N^{-1}\,\big(d - m(\theta)\big),

and the step :math:`\delta\theta` is repeated until it is small (Gauss-Newton). There are no
pixels, so nothing lowers the peak, and the noise is correlated in time as in the map.

The noise is independent between the detectors, so both sides are sums over them: every
detector gives its own equations, and they also say how much its gain differs from the mean.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from .._lib.messages import _warn
from .._lib.parallel import _resolve_workers
from .._lib.units import _ARCSEC_PER_RAD, _FWHM2SIGMA
from .._signal.blocks import BlockLayout
from .._signal.noise_filter import InverseNoiseFilter
from .._typing import SolarSystemBody
from ..coordinates._transforms import radec2xy, rot, xy2latlon
from ..instrument import Bandpass
from ._gain import AntennaGain, Beam, Calibrator
from ._planetary import _add_planet, _brightness_error, planet_flux

# mapmaking imports calibration (the gain): here it and Scan are only annotations
if TYPE_CHECKING:
    from astropy.units import Quantity

    from ..mapmaking import InverseNoise
    from ..scan import Scan

__all__ = ["SourceFit", "fit_planet", "fit_source"]

# the parameters of the model, in this order: heights in K, angles in radians and the
# others in arcsec. The axes are those of the telescope, x along the azimuth and y along
# the elevation, from the position of the source in the scan
PARAMETERS = ("core", "halo", "x0", "y0", "fwhm_x", "fwhm_y", "phi", "fwhm_halo")

# the fit ends when every step is smaller than this fraction of the error
_TOL = 0.01

# a step that makes the chi2 larger is halved, at most this many times
_MAX_HALVINGS = 10


class SourceFit(BaseModel):
    """
    The fit of :func:`fit_source` or :func:`fit_planet`, beyond the gain and the beam.

    Attributes
    ----------
    params : :class:`~numpy.ndarray` of float64
        The fitted parameters, in the order of ``PARAMETERS``. Shape ``(8,)``.
    covariance : :class:`~numpy.ndarray` of float64
        Their covariance. Shape ``(8, 8)``.
    chi2_red : float
        Chi-squared over the number of samples: about 1 if the noise model and the shape
        of the beam are right.
    n_iter : int
        Steps done.
    converged : bool
        True if the last step was small enough.
    det_gain : :class:`~numpy.ndarray` of float64
        Gain of every detector over the one of the fit, with the same beam. Shape
        ``(n_det,)``.
    det_gain_error : :class:`~numpy.ndarray` of float64
        Its error from the noise. Shape ``(n_det,)``.
    """

    # numpy arrays are not pydantic types: they are only checked with isinstance
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    params: NDArray[np.float64]
    covariance: NDArray[np.float64]
    chi2_red: float
    n_iter: int
    converged: bool
    det_gain: NDArray[np.float64]
    det_gain_error: NDArray[np.float64]


def _brightest_sample(
    signal: NDArray[np.float64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    ok: NDArray[np.bool_],
) -> tuple[float, float]:
    """
    Where a detector was when it measured its highest sample.

    That is where the source is, if nothing in the TOD of the detector is brighter; a
    glitch can be, so :func:`fit_source` takes the median over the detectors.

    Parameters
    ----------
    signal : :class:`~numpy.ndarray` of float64
        TOD of the detector, in K. Shape ``(n_samples,)``.
    x, y : :class:`~numpy.ndarray` of float64
        Position of the detector at every sample, as in :func:`fit_source`. Shape
        ``(n_samples,)``.
    ok : :class:`~numpy.ndarray` of bool
        True for the samples to look at: not flagged and with a pointing. Shape
        ``(n_samples,)``.

    Returns
    -------
    x0, y0 : float
        In arcsec; both NaN if there is no highest sample: ``ok`` is False everywhere, or
        the signal is flat (a dead detector).
    """
    if not ok.any():
        return np.nan, np.nan
    if np.isclose(np.ptp(signal[ok]), 0):
        return np.nan, np.nan

    idx = np.argmax(np.where(ok, signal, -np.inf))

    return x[idx], y[idx]


def _filter_rows(
    rows: NDArray[np.float64], weights: NDArray[np.float64], nperseg: int
) -> NDArray[np.float64]:
    """
    ``N^-1`` of one detector applied to several time series at once.

    The filter of the map (``InverseNoiseFilter``, on overlapping blocks), with the same
    weights for every row and without binning the result.

    Parameters
    ----------
    rows : :class:`~numpy.ndarray` of float64
        Time series of the detector, for example its derivatives and its residual. Shape
        ``(n_rows, n_samples)``.
    weights : :class:`~numpy.ndarray` of float64
        Inverse spectrum of the detector, a column of ``InverseNoise.inv_noiseps``. Shape
        ``(nperseg // 2 + 1,)``.
    nperseg : int
        Samples of a block.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        Same shape as ``rows``.
    """
    n_rows, n_samples = rows.shape
    layout = BlockLayout(n_samples=n_samples, n_det=n_rows, nperseg=nperseg)
    noise_filter = InverseNoiseFilter(
        layout, np.broadcast_to(weights, (n_rows, weights.size))
    )

    filtered = np.empty_like(rows)
    for i in range(layout.n_blocks):
        window = layout.window(i)
        n_read = window.read_end - window.read_start
        n_core = window.core_end - window.core_start

        block = np.zeros((n_rows, layout.block_len))
        block[:, window.left_pad : window.left_pad + n_read] = rows[
            :, window.read_start : window.read_end
        ]
        block = noise_filter.filter_block(block)
        # only the core of the block is right: the rest is in the core of its neighbours
        filtered[:, window.core_start : window.core_end] = block[
            :, layout.context_len : layout.context_len + n_core
        ]
    return filtered


def _source_model(
    params: NDArray[np.float64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    diameter: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""
    What a detector sees of the source, and its derivatives.

    With :math:`u = \cos\varphi\,(x - x_0) + \sin\varphi\,(y - y_0)` and
    :math:`v = -\sin\varphi\,(x - x_0) + \cos\varphi\,(y - y_0)` the distances along the
    axes of the core, and :math:`r^2 = u^2 + v^2`,

    .. math::

        m = a_c\,\frac{\sigma_x\sigma_y}{s_x s_y}\,e^{-u^2/2s_x^2 - v^2/2s_y^2}
        + a_h\,\frac{\sigma_h^2}{s_h^2}\,e^{-r^2/2s_h^2}, \qquad
        s_i^2 = \sigma_i^2 + \frac{D^2}{16}.

    :math:`\sigma_i` is the width of the beam and :math:`D` the diameter of the disc of the
    planet, whose variance along an axis is :math:`D^2/16`: the disc makes the Gaussians
    wider and lower, and keeps their integral. That is not exact: with a beam of 12.8
    arcsec the largest error is 0.03% of the peak for Uranus (3.7 arcsec), 0.2% for a
    diameter of half the FWHM, 2% for one as large as it.

    Parameters
    ----------
    params : :class:`~numpy.ndarray` of float64
        In the order of ``PARAMETERS``: :math:`a_c` and :math:`a_h` (heights of the core
        and of the halo for a point source, in K), :math:`x_0` and :math:`y_0`, the FWHM of
        the core along its axes, :math:`\varphi` (radians) and the FWHM of the halo. Shape
        ``(8,)``.
    x, y : :class:`~numpy.ndarray` of float64
        Position of the detector at every sample, in arcsec from the nominal position of
        the source: x along the azimuth, y along the elevation. Shape ``(n_samples,)``.
    diameter : float
        :math:`D`, in arcsec; 0 for a point source.

    Returns
    -------
    model : :class:`~numpy.ndarray` of float64
        :math:`m`, in K. Shape ``(n_samples,)``.
    jacobian : :class:`~numpy.ndarray` of float64
        :math:`\partial m / \partial\theta_k`, one row per parameter; for the widths with
        respect to the FWHM, not to :math:`\sigma`. Shape ``(8, n_samples)``.
    """
    core_height, halo_height, x0, y0, fwhm_x, fwhm_y, phi, fwhm_halo = params

    # widths of the beam, and those of the beam widened by the disc of the planet
    sigma_x = _FWHM2SIGMA * fwhm_x
    sigma_y = _FWHM2SIGMA * fwhm_y
    sigma_h = _FWHM2SIGMA * fwhm_halo
    disc = diameter**2 / 16
    sx = np.sqrt(sigma_x**2 + disc)
    sy = np.sqrt(sigma_y**2 + disc)
    sh = np.sqrt(sigma_h**2 + disc)

    # distance from the source, then along the axes of the core: the axes are turned by
    # phi, so the points are turned by -phi
    dx, dy = x - x0, y - y0
    r2 = dx**2 + dy**2
    u, v = rot(dx, dy, -phi)

    # core and halo, for heights of 1 and for the real ones
    core_shape = np.exp(-(u**2) / (2 * sx**2) - v**2 / (2 * sy**2))
    core_shape *= sigma_x * sigma_y / (sx * sy)
    halo_shape = np.exp(-r2 / (2 * sh**2)) * sigma_h**2 / sh**2
    core = core_height * core_shape
    halo = halo_height * halo_shape

    # one row per parameter, in the order of PARAMETERS
    cos, sin = np.cos(phi), np.sin(phi)
    jacobian = np.array(
        [
            # heights
            core_shape,
            halo_shape,
            # x0 and y0
            core * (u * cos / sx**2 - v * sin / sy**2) + halo * dx / sh**2,
            core * (u * sin / sx**2 + v * cos / sy**2) + halo * dy / sh**2,
            # FWHM of the core, along x and along y
            _FWHM2SIGMA
            * core
            * (1 / sigma_x - sigma_x / sx**2 + u**2 * sigma_x / sx**4),
            _FWHM2SIGMA
            * core
            * (1 / sigma_y - sigma_y / sy**2 + v**2 * sigma_y / sy**4),
            # angle of the core
            core * u * v * (1 / sy**2 - 1 / sx**2),
            # FWHM of the halo
            _FWHM2SIGMA
            * halo
            * (2 / sigma_h - 2 * sigma_h / sh**2 + r2 * sigma_h / sh**4),
        ]
    )
    return core + halo, jacobian


def _detector_equations(
    residual: NDArray[np.float64],
    jacobian: NDArray[np.float64],
    weights: NDArray[np.float64],
    nperseg: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    r"""
    What one detector adds to the equations of the fit.

    Parameters
    ----------
    residual : :class:`~numpy.ndarray` of float64
        :math:`r = d - m(\theta)`. Shape ``(n_samples,)``.
    jacobian : :class:`~numpy.ndarray` of float64
        :math:`J`, one row per parameter. Shape ``(8, n_samples)``.
    weights : :class:`~numpy.ndarray` of float64
        Inverse spectrum of the detector. Shape ``(nperseg // 2 + 1,)``.
    nperseg : int
        Samples of a block of the noise filter.

    Returns
    -------
    matrix : :class:`~numpy.ndarray` of float64
        :math:`J^T N^{-1} J`, made symmetric. Shape ``(8, 8)``.
    vector : :class:`~numpy.ndarray` of float64
        :math:`J^T N^{-1} r`. Shape ``(8,)``.
    chi2 : float
        :math:`r^T N^{-1} r`.

    Notes
    -----
    The weights are the inverse of the one-sided PSD, so the three have to be multiplied by
    :math:`2/f_s` to be in units of the noise, as in the error map
    (``mapmaking/_gls/_error.py``). The step of the fit does not need it.
    """
    # the derivatives and the residual go through the same filter: rows 0-7 are N^-1 J and
    # the last one is N^-1 r
    filtered = _filter_rows(np.vstack((jacobian, residual)), weights, nperseg)

    matrix = jacobian @ filtered[:8].T
    matrix = (matrix + matrix.T) / 2
    vector = jacobian @ filtered[-1]
    chi2 = residual @ filtered[-1]
    return matrix, vector, chi2


def _gain_of_fit(
    params: NDArray[np.float64],
    covariance: NDArray[np.float64],
    source: Calibrator,
    mjd: float,
    mean_elevation: float,
) -> AntennaGain:
    r"""
    The antenna gain and the beam from the parameters of the fit.

    The gain is the peak of a point source over its flux density :math:`S`,

    .. math::

        G = \frac{a_c + a_h}{S}, \qquad
        \sigma_G = \frac{\sqrt{C_{00} + C_{11} + 2\,C_{01}}}{S},

    with :math:`C` the covariance: the two heights are not independent.

    Parameters
    ----------
    params : :class:`~numpy.ndarray` of float64
        In the order of ``PARAMETERS``. Shape ``(8,)``.
    covariance : :class:`~numpy.ndarray` of float64
        Their covariance. Shape ``(8, 8)``.
    source : :class:`~tolomeo.calibration.Calibrator`
        The source, with its ``flux``; its ``flux_error``, if there is one, gives the
        ``model_error``.
    mjd : float
        Time of the scan, MJD (UTC).
    mean_elevation : float
        In degrees.

    Returns
    -------
    :class:`~tolomeo.calibration.AntennaGain`

    Raises
    ------
    ValueError
        If the peak is not positive or the halo is negative by more than 3 sigma: the fit
        found no source, or the beam is not a core and a halo.
    """
    core, halo, _, _, fwhm_x, fwhm_y, phi, fwhm_halo = params
    peak = core + halo
    if peak <= 0 or halo < -3 * np.sqrt(covariance[1, 1]):
        raise ValueError(
            f"The fit found no source with a core and a halo: their heights are {core:.3g} "
            f"and {halo:.3g} K. Is the source in the scan, and is `fwhm` right?"
        )

    value = peak / source.flux
    model_error = None
    if source.flux_error is not None:
        model_error = float(value * source.flux_error / source.flux)

    # one ellipse, two descriptions: name the major axis
    if fwhm_y > fwhm_x:
        fwhm_x, fwhm_y, phi = fwhm_y, fwhm_x, phi + np.pi / 2
    beam = Beam(
        fwhm_major=float(fwhm_x),
        fwhm_minor=float(fwhm_y),
        angle=float((np.rad2deg(phi) + 90) % 180 - 90),
        # a beam without a halo can give a small negative one, from the noise
        halo_height=float(max(halo, 0.0) / peak),
        halo_fwhm=float(fwhm_halo),
    )
    return AntennaGain(
        value=float(value),
        stat_error=float(np.sqrt(covariance[:2, :2].sum()) / source.flux),
        model_error=model_error,
        mjd=mjd,
        mean_elevation=mean_elevation,
        beam=beam,
        source=source,
    )


def fit_source(
    scan: Scan,
    inv_noise: InverseNoise,
    flux: float,
    flux_error: float | None = None,
    diameter: float = 0.0,
    *,
    fwhm: float = 12.0,
    maxiter: int = 20,
    workers: int | None = -1,
) -> tuple[AntennaGain, SourceFit]:
    r"""
    Fit a compact source of known flux density on the TOD.

    The counterpart of :func:`~tolomeo.calibration.antenna_gain`, which fits the map. For a
    planet, whose flux density comes from its ephemeris, see :func:`fit_planet`.

    Every step computes, at the current parameters, the model, the derivatives and the
    equations of every detector (in parallel), adds them up and solves

    .. math::

        \Big(\sum_j H_j\Big)\,\delta\theta = \sum_j g_j, \qquad
        H_j = J_j^T N_j^{-1} J_j, \quad g_j = J_j^T N_j^{-1} r_j.

    If :math:`\chi^2` grows the step is halved. The fit ends when every parameter moves by
    less than ``_TOL`` of its error, from the covariance
    :math:`C = \tfrac{f_s}{2}\,(\sum_j H_j)^{-1}`.

    With :math:`a = (a_c, a_h)` and the first two rows and columns of the last equations, the
    gain of a detector over the mean, for the same beam, is

    .. math::

        k_j = 1 + \frac{a^T g_j}{a^T H_j\,a}, \qquad
        \sigma_{k_j} = \sqrt{\frac{f_s}{2}\,\frac{1}{a^T H_j\,a}}.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        Cleaned and calibrated scan, with the position of the source
        (:attr:`~tolomeo.scan.Scan.source`); for a planet, from
        :meth:`~tolomeo.scan.Scan.make_comoving`. Clean it with a mask on the source: what
        the cleaning takes away from it is not in the model.
    inv_noise : :class:`~tolomeo.mapmaking.InverseNoise`
        Noise model of ``scan``.
    flux : float
        Flux density of the source, in Jy. The fit does not change it.
    flux_error : float or None, optional
        Error of ``flux``, in Jy: it gives the ``model_error`` of the gain. Defaults to
        ``None``: not known.
    diameter : float
        Apparent diameter of the source, a uniform disc, in arcsec. Defaults to ``0.0``: a
        point source.
    fwhm : float
        Nominal FWHM of the beam, in arcsec: only the starting point of the fit. Defaults
        to ``12.0``.
    maxiter : int
        Maximum number of steps. Defaults to ``20``.
    workers : int or None, optional
        Threads over the detectors, with SciPy's convention. Defaults to ``-1``.

    Returns
    -------
    gain : AntennaGain
        The gain, with the beam, the source (its name is the one of the scan) and the
        errors, as from :func:`~tolomeo.calibration.antenna_gain`. Its ``fit`` is None: it
        belongs to a map.
    fit : SourceFit
        The parameters with their covariance, the quality of the fit, and the gain of every
        detector.

    Raises
    ------
    ValueError
        If ``inv_noise`` does not belong to ``scan``, if ``scan`` has no position of the
        source, if ``flux`` is not positive, or ``flux_error`` or ``diameter`` is negative.
        Also if the fit finds no source: a negative peak, or a negative halo.

    Warns
    -----
    RuntimeWarning
        If the fit did not converge in ``maxiter`` steps.

    Notes
    -----
    A flagged sample, or one without pointing, must not see the source: the model and the
    derivatives are 0 there. It stays in the TOD, because the filter needs a continuous
    time series.

    The positions are along the azimuth and the elevation because the beam is fixed there,
    while on the sky it turns with the parallactic angle.

    The errors are those of the noise alone. The model is the main beam: the lobes of the
    aberrations are in the TOD but not in it, and they can move the parameters, above all
    the angle, by much more than their errors.
    """
    inv_noise.check_scan(scan)
    workers = _resolve_workers(workers)
    fs = inv_noise.sample_rate
    mjd = float(np.nanmin(scan.tod.time))  # as in the maps

    # also checks the numbers, before the slow part
    source = Calibrator(
        name=scan.pointing.source_name,
        flux=flux,
        flux_error=flux_error,
        diameter=diameter,
    )

    # boresight on the plane tangent at the source: it does not depend on the detector,
    # nor on the parameters
    pointing = scan.pointing
    ra0, dec0 = scan.source
    x_bore, y_bore = radec2xy(pointing.ra, pointing.dec, ra0, dec0, projection="sin")

    def position(
        j: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        """Where detector ``j`` is, in arcsec, and the samples that can see the source."""
        lat, lon = xy2latlon(
            x_bore,
            y_bore,
            pointing.par_angle,
            scan.offsets["lon"][[j]],
            scan.offsets["lat"][[j]],
            "azel",  # the axes of the telescope, where the beam does not turn
        )
        # x grows with the azimuth, lon the other way
        x, y = -lon[0] * _ARCSEC_PER_RAD, lat[0] * _ARCSEC_PER_RAD
        return x, y, scan.tod.flags & np.isfinite(x)

    def brightest(j: int) -> tuple[float, float]:
        """Where detector ``j`` sees the source."""
        return _brightest_sample(scan.tod.signal[:, j], *position(j))

    # the starting point comes from the TOD: the median does not see the detectors whose
    # highest sample is a glitch
    with ThreadPoolExecutor(max_workers=workers) as executor:
        peaks = list(executor.map(brightest, range(scan.tod.n_det)))
    x0, y0 = np.nanmedian(peaks, axis=0)
    # heights of 0: the model is linear in them, so the first step finds them. The core is
    # not round, or the derivative with respect to its angle would be 0
    params = np.array([0, 0, x0, y0, 1.1 * fwhm, 0.9 * fwhm, 0, 3 * fwhm])

    def equations(params: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
        """The matrix, the vector and the chi2 of every detector, at ``params``."""

        def per_detector(
            j: int,
        ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
            """The equations of detector ``j``."""
            x, y, ok = position(j)
            model, jacobian = _source_model(params, x, y, diameter)

            # no source in the flagged samples, nor in those without pointing
            model[~ok] = 0.0
            jacobian[:, ~ok] = 0.0

            residual = scan.tod.signal[:, j] - model
            weights = inv_noise.inv_noiseps[:, j]
            return _detector_equations(residual, jacobian, weights, inv_noise.nperseg)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(per_detector, range(scan.tod.n_det)))
        matrices, vectors, chi2s = zip(*results, strict=True)
        return np.array(matrices), np.array(vectors), np.array(chi2s)

    matrices, vectors, chi2s = equations(params)
    n_iter, converged = 0, False
    for _ in range(maxiter):
        n_iter += 1
        # the step that solves H step = g, and the errors of the parameters
        H = matrices.sum(axis=0)
        g = vectors.sum(axis=0)
        inverse = np.linalg.pinv(H)
        step = inverse @ g
        errors = np.sqrt(fs / 2 * np.diag(inverse))

        # try it: if the chi2 grows it is too long, and half of it is tried
        for _ in range(_MAX_HALVINGS):
            new_params = params + step
            new_matrices, new_vectors, new_chi2s = equations(new_params)
            if new_chi2s.sum() <= chi2s.sum():
                break
            step = step / 2

        # the next step starts from here
        params = new_params
        matrices, vectors, chi2s = new_matrices, new_vectors, new_chi2s

        if np.all(np.abs(step) < _TOL * errors):
            converged = True
            break

    if not converged:
        _warn(
            f"The fit of the source did not converge in {maxiter} steps.",
            RuntimeWarning,
        )

    covariance = fs / 2 * np.linalg.pinv(matrices.sum(axis=0))
    chi2_red = 2 / fs * chi2s.sum() / scan.tod.signal.size

    # the gain of every detector over that one: only the heights change, so the equations
    # of the first two parameters are enough
    heights = params[:2]
    power = matrices[:, :2, :2] @ heights @ heights
    det_gain = 1 + vectors[:, :2] @ heights / power
    det_gain_error = np.sqrt(fs / 2 / power)

    mean_el = np.nanmean(np.rad2deg(scan.pointing.el[scan.tod.flags]))
    gain = _gain_of_fit(params, covariance, source, mjd, float(mean_el))

    fit = SourceFit(
        params=params,
        covariance=covariance,
        chi2_red=chi2_red,
        n_iter=n_iter,
        converged=converged,
        det_gain=det_gain,
        det_gain_error=det_gain_error,
    )
    return gain, fit


def fit_planet(
    scan: Scan,
    inv_noise: InverseNoise,
    body: SolarSystemBody,
    *,
    frequency: float | str | Quantity | Bandpass = 89.39,
    t_b: float | None = None,
    t_b_error: float | None = None,
    fwhm: float = 12.0,
    maxiter: int = 20,
    workers: int | None = -1,
) -> tuple[AntennaGain, SourceFit]:
    """
    Fit a planet on the TOD.

    The counterpart of :func:`~tolomeo.calibration.planet_gain`, which fits the map.
    :func:`~tolomeo.calibration.planet_flux` gives the flux density and the apparent
    diameter of the planet at the first sample of ``scan``, :func:`fit_source` fits the TOD
    with them. The error of the brightness temperature goes into the gain as its
    ``model_error``, with the formula of :func:`~tolomeo.calibration.planet_gain`.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        As in :func:`fit_source`, from :meth:`~tolomeo.scan.Scan.make_comoving`: the fit
        has one position for the whole scan, and the planet moves.
    inv_noise : :class:`~tolomeo.mapmaking.InverseNoise`
        Noise model of ``scan``.
    body : :class:`~tolomeo._typing.SolarSystemBody`
        The planet, as ``"uranus"``.
    frequency : float, str, :class:`~astropy.units.Quantity` or :class:`~tolomeo.instrument.Bandpass`, optional
        Frequency of the flux density. A number is in GHz; with a band the flux density is
        averaged over it. Defaults to ``89.39``, the centre of the band of MISTRAL.
    t_b : float or None, optional
        Brightness temperature, in K, as in :func:`~tolomeo.calibration.planet_gain`.
        Defaults to ``None``: the one of
        :func:`~tolomeo.calibration.brightness_temperature`.
    t_b_error : float or None, optional
        Error of the brightness temperature, in K. None: that of the model when ``t_b`` is
        None, otherwise not known. Defaults to ``None``.
    fwhm, maxiter, workers
        As in :func:`fit_source`.

    Returns
    -------
    gain : AntennaGain
        As from :func:`fit_source`, with ``model_error`` and ``frequency``, and in
        ``source`` the brightness temperature, its error, and the name of the planet when
        the scan has none.
    fit : SourceFit
        As from :func:`fit_source`.

    Raises
    ------
    ValueError
        As :func:`~tolomeo.calibration.planet_flux` and :func:`fit_source`, or if
        ``t_b_error`` is negative.

    Warns
    -----
    UserWarning
        If ``scan`` is not comoving with ``body``.
    RuntimeWarning
        If the fit did not converge in ``maxiter`` steps.
    """
    if scan._comoving != body.lower():
        _warn(
            f"The scan is not comoving with {body}: the planet moves during the scan and "
            "the fit has one position, so the gain can be underestimated. Use "
            f"`scan.make_comoving({body.lower()!r})`, or `comoving` in the `scan` section "
            "of the YAML file."
        )

    mjd = float(np.nanmin(scan.tod.time))  # as in the maps

    flux, diameter, t_b_used = planet_flux(body, mjd, frequency=frequency, t_b=t_b)
    gain, fit = fit_source(
        scan,
        inv_noise,
        flux,
        diameter=diameter,
        fwhm=fwhm,
        maxiter=maxiter,
        workers=workers,
    )

    if t_b_error is None and t_b is None:
        t_b_error = _brightness_error(body, frequency) * t_b_used

    return _add_planet(gain, body, mjd, frequency, t_b_used, t_b_error), fit
