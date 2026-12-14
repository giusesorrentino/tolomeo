from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.constants import c, h, k
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from scipy.special import j1

from .._lib.units import _ARCSEC_PER_RAD, _FWHM2SIGMA, _T_CMB, _is_temperature, _to_unit
from .._typing import EphemeridesType, SolarSystemBody
from ..coordinates._ephemeris import body_ephemeris

# map imports calibration (the gain): here the maps are only annotations
if TYPE_CHECKING:
    from ..map import BinnedMapResult, MapResult

__all__ = [
    "AntennaGain",
    "antenna_gain",
    "brightness_temperature",
    "planet_flux",
    "planet_gain",
]

# one jansky, in W m-2 Hz-1
_JANSKY = 1e-26


class _BrightnessModel(NamedTuple):
    """
    Model of the brightness temperature of a planet, as in :data:`_BRIGHTNESS`.

    ``T_B = t0 (nu / pivot)^alpha (r_ref / r_h)^beta``, with ``r_h`` the distance of the
    planet from the Sun: absolute (with the CMB that the planet blocks) and
    thermodynamic, between ``nu_min`` and ``nu_max``.

    Attributes
    ----------
    t0, sigma_t0 : float
        Temperature at ``pivot`` and at ``r_ref``, and its error, in K.
    pivot : float
        Frequency of ``t0``, in GHz: where ``t0`` and ``alpha`` are not correlated,
        so that the relative error at ``nu`` is
        ``sqrt((sigma_t0 / t0)^2 + ln(nu / pivot)^2 sigma_alpha^2)``.
    alpha, sigma_alpha : float
        Spectral index of the temperature, and its error.
    r_ref : float
        Distance from the Sun of ``t0``, in au.
    beta : float
        Index of the distance from the Sun: 1/2 for a body heated by the Sun, 0 for
        one whose emission comes from inside.
    nu_min, nu_max : float
        Frequencies, in GHz, between which the model holds. Defaults to 90 and 217:
        the bands of Planck HFI of the fit, extrapolated down to 90 GHz.
    """

    t0: float
    sigma_t0: float
    pivot: float
    alpha: float
    sigma_alpha: float
    r_ref: float
    beta: float
    nu_min: float = 90.0
    nu_max: float = 217.0


# brightness temperature of the bodies with a model (see _BrightnessModel).
# Mars, heated by the Sun: Ulich 1981 (AJ 86, 1619), a measure at about 90 GHz, with
# the 5% error of the models of Mars, and the spectral index of the fit of Planck
# below on its three bands (chi2 / dof = 0.17). Its temperature changes with the
# season, which this model does not hold: for an accurate value take the one of
# Lellouch & Amri (see brightness_temperature).
# The giant planets, whose emission comes from the deep atmosphere and does not depend
# on r_h: the temperatures of Planck HFI at 100, 143 and 217 GHz (Planck Collaboration
# LII 2017, A&A 607, A122, Table 4), turned band by band into absolute temperatures by
# adding the CMB that the planet blocks, B(T_abs) = B(T) + B(T_CMB), then fitted with a
# power law. The error of a band is the statistical and the systematic one of Planck
# in quadrature, as if independent between the bands: slightly optimistic. Where the
# power law does not pass through the bands within their errors the errors of the fit
# are scaled by sqrt(chi2 / dof), the scale factor of the Particle Data Group: 1.86 for
# Uranus, 1.46 for Neptune. Below 100 GHz the law is extrapolated.
# Venus, whose emission at mm wavelengths also comes from its atmosphere (beta = 0) and
# does not change with its phase: the absolute Rayleigh-Jeans temperatures of CLASS at
# 38.8, 93.7, 147.9 and 217.5 GHz (Dahal et al. 2021, PSJ; Dahal et al. 2023, PSJ 4,
# 154), calibrated on the Jupiter of WMAP9 (the first two) and of Planck LII (the
# others). They are turned band by band into thermodynamic temperatures,
# T = x / ln(1 + x / T_RJ) with x = h nu / k, and fitted with a power law
# (chi2 / dof = 1.60, errors scaled by 1.27). They hold for a disc of radius 6120 km,
# the one of _RADII_KM in coordinates._ephemeris. The bands share the calibration on
# Jupiter, so their errors are partly correlated: the errors of the fit are slightly
# optimistic.
_BRIGHTNESS: dict[str, _BrightnessModel] = {
    "venus": _BrightnessModel(
        t0=349.770,
        sigma_t0=1.106,
        pivot=103.650,
        alpha=-0.21675,
        sigma_alpha=0.00617,
        r_ref=0.723,
        beta=0.0,
        nu_min=38.8,
        nu_max=217.5,
    ),
    "mars": _BrightnessModel(
        t0=206.8,
        sigma_t0=10.34,
        pivot=90.0,
        alpha=0.04493,
        sigma_alpha=0.01037,
        r_ref=1.524,
        beta=0.5,
    ),
    # the giants: r_ref is their distance from the Sun during the HFI survey of
    # Planck (2009-2012), which changed by less than 2%; with beta = 0 it does not
    # matter, it only says where the value comes from
    # Jupiter, 30 to 50 arcsec across, is much wider than a beam of about 12 arcsec:
    # its peak depends on the model of its disc, so it is a poor calibrator for MISTRAL
    "jupiter": _BrightnessModel(
        t0=173.981,
        sigma_t0=0.532,
        pivot=135.12,
        alpha=0.01231,
        sigma_alpha=0.01003,
        r_ref=5.0,
        beta=0.0,
    ),
    "uranus": _BrightnessModel(
        t0=110.507,
        sigma_t0=0.667,
        pivot=140.17,
        alpha=-0.26870,
        sigma_alpha=0.01949,
        r_ref=20.1,
        beta=0.0,
    ),
    "neptune": _BrightnessModel(
        t0=105.016,
        sigma_t0=0.600,
        pivot=158.46,
        alpha=-0.24192,
        sigma_alpha=0.02036,
        r_ref=30.0,
        beta=0.0,
    ),
}

# limits of the fitted FWHM, relative to the expected one
_FWHM_RANGE = (0.4, 2.5)
# smallest FWHM of the halo of the beam over that of its core: closer, the two
# Gaussians are one
_HALO_RATIO_MIN = 1.5


class AntennaGain(BaseModel):
    """
    Gain of the antenna from the map of a source of known flux density.

    The gain is the peak temperature that a point source of 1 Jy gives in the map,
    :math:`G = T_A / S`: :meth:`tolomeo.map.MapResult.to` converts a map in
    temperature to ``Jy/beam`` with it.

    Attributes
    ----------
    gain : float
        The gain, in K/Jy.
    gain_error : float
        Statistical error of the gain, from the fit, in K/Jy.
    gain_model_error : float or None
        Error of the gain from the model of the flux density (the brightness
        temperature of a planet), in K/Jy. None if not known. Defaults to ``None``.
    frequency : float or None
        Frequency of the observation of the calibrator, in GHz, when known: the one
        given to :func:`antenna_gain` or :func:`planet_gain`. Defaults to ``None``.
    flux : float
        Flux density of the source, in Jy.
    diameter : float
        Apparent diameter of the source, in arcsec: 0 for a point source.
    t_b : float or None
        Brightness temperature of the planet behind ``flux``, in K, from
        :func:`planet_gain`. None when the flux density was given. Defaults to
        ``None``.
    dilution : float
        Peak of the source in the map over the peak of a point source of the same
        flux density: below 1 because the disc of the planet and the pixels spread
        the flux. For a uniform disc in a Gaussian beam without halo it is the
        inverse of the source size correction of Baars (1973), :math:`(1 - e^{-x})/x`
        with :math:`x = \\ln 2\\,(\\theta_p/\\theta_b)^2`, times the window of the
        pixels; with a halo it comes from the fitted model. It does not enter the
        gain, which the model already corrects.
    fwhm_major, fwhm_minor : float
        FWHM of the core of the beam along its major and minor axis, in arcsec,
        without the disc and the pixels.
    angle : float
        Angle of the major axis of the core from the x axis of the map towards the y
        axis, in degrees, between -90 and 90. Not determined for a round core.
    halo_height : float
        Height of the halo of the beam over its peak, between 0 and 1; 0 for a beam
        without halo. It is not the fraction of the power in the halo, which grows
        as the square of its width,
        :math:`\\eta\\sigma_h^2 / [(1 - \\eta)\\sigma_x\\sigma_y + \\eta\\sigma_h^2]`,
        with :math:`\\eta` the height and :math:`\\sigma` the standard deviations of
        the core and the halo.
    halo_fwhm : float
        FWHM of the halo, a round Gaussian with the centre of the core, in arcsec. Not
        determined when ``halo_height`` is 0.
    x0, y0 : float
        Position of the source from the centre of the map, along its x and y axes
        (its columns and rows), in arcsec.
    offset : float
        Constant level of the map around the source, in the units of the map.
    chi2_red : float
        Reduced chi-squared of the fit. It is meaningful for a
        :class:`~tolomeo.map.BinnedMapResult`; the weights of a
        :class:`~tolomeo.map.MapResult` are known up to a constant, which the errors
        of the fit take from it.
    n_pixels : int
        Number of pixels in the fit.
    source_name : str or None
        Name of the source. Defaults to ``None``.
    mjd : float or None
        Time of the map, MJD (UTC), when known: the ``mjd`` of the map, or the time
        given to :func:`planet_gain`. Defaults to ``None``.
    mean_elevation : float or None
        Mean elevation of the map, in degrees, when known: its ``mean_elevation``.
        Defaults to ``None``.
    """

    model_config = ConfigDict(frozen=True)

    gain: float
    gain_error: float
    gain_model_error: float | None = None
    frequency: float | None = None
    flux: float
    diameter: float
    t_b: float | None = None
    dilution: float
    fwhm_major: float
    fwhm_minor: float
    angle: float
    halo_height: float
    halo_fwhm: float
    x0: float
    y0: float
    offset: float
    chi2_red: float
    n_pixels: int
    source_name: str | None = None
    mjd: float | None = None
    mean_elevation: float | None = None

    def __str__(self) -> str:
        """Summary of the calibration, one line per fact."""
        lines = []
        if self.source_name is not None:
            when = [] if self.mjd is None else [f"MJD {self.mjd:.4f}"]
            if self.mean_elevation is not None:
                when.append(f"elevation {self.mean_elevation:.1f} deg")
            when = f" ({', '.join(when)})" if when else ""
            lines.append(f"Source: {self.source_name}{when}")
        gain = f"Gain: {self.gain:.4g} +/- {self.gain_error:.2g} (stat)"
        if self.gain_model_error is not None:
            gain += f" +/- {self.gain_model_error:.2g} (model)"
        lines.append(gain + " K/Jy")
        flux = f"Flux density: {self.flux:.4g} Jy"
        if self.t_b is not None:
            flux += f" (T_B {self.t_b:.2f} K)"
        lines.append(
            f'{flux}, diameter {self.diameter:.2f}", dilution {self.dilution:.3f}'
        )
        lines.append(
            f'Beam core: FWHM {self.fwhm_major:.2f}" x {self.fwhm_minor:.2f}", '
            f"major axis at {self.angle:.1f} deg from x"
        )
        lines.append(
            f"Halo: height {self.halo_height:.3g} of the peak, FWHM "
            f'{self.halo_fwhm:.1f}"'
        )
        lines.append(
            f'Position: ({self.x0:.2f}", {self.y0:.2f}") from the centre of the map'
        )
        lines.append(f"Fit: {self.n_pixels} pixels, reduced chi2 {self.chi2_red:.3g}")
        return "\n".join(lines)

    def info(self) -> None:
        """Print the summary of the calibration, the same text as ``str(result)``."""
        print(self)

    @property
    def beam_area(self) -> float:
        r"""
        Solid angle of the fitted beam, core and halo, in square arcsec.

        The integral of the beam, 1 at its peak:

        .. math::

            \Omega_B = 2\pi\left[(1 - \eta)\,\sigma_x\sigma_y + \eta\,\sigma_h^2\right],

        with :math:`\eta` the ``halo_height`` and :math:`\sigma = \mathrm{FWHM} /
        \sqrt{8 \ln 2}` the standard deviations of the core (``fwhm_major``,
        ``fwhm_minor``) and of the halo (``halo_fwhm``). Without a halo it is
        :math:`\pi\,\mathrm{FWHM}_\mathrm{maj}\mathrm{FWHM}_\mathrm{min} / (4\ln 2)`.
        """
        sx = self.fwhm_major * _FWHM2SIGMA
        sy = self.fwhm_minor * _FWHM2SIGMA
        sh = self.halo_fwhm * _FWHM2SIGMA

        return 2 * np.pi * ((1 - self.halo_height) * sx * sy + self.halo_height * sh**2)


def _planck(frequency: float, temperature: float) -> float:
    """Planck function, in W m-2 Hz-1 sr-1, at ``frequency`` in Hz and in K."""
    return 2 * h * frequency**3 / c**2 / np.expm1(h * frequency / (k * temperature))


def brightness_temperature(
    body: SolarSystemBody,
    sun_distance: float,
    frequency: float | str | u.Quantity = 90.0,
) -> float:
    r"""
    Brightness temperature of a planet.

    .. math::

        T_B = T_0 \left(\frac{\nu}{\nu_0}\right)^\alpha
        \left(\frac{r_\mathrm{ref}}{r_h}\right)^\beta,

    with :math:`r_h` the distance of the planet from the Sun and the parameters of the
    table :data:`_BRIGHTNESS` (see :class:`_BrightnessModel`). Mars is heated by the
    Sun: :math:`T_0 = 206.8` K at 90 GHz and :math:`r_\mathrm{ref} = 1.524` au, with
    :math:`\beta = 1/2` (Ulich 1981) and an error of about 5%; its spectral index,
    :math:`\alpha = 0.045`, comes from the fit of Planck below. The emission of
    Jupiter, Uranus and Neptune comes from their deep atmosphere, so
    :math:`\beta = 0`: their temperatures are those of Planck (Planck Collaboration
    LII 2017) at 100, 143 and 217 GHz, made absolute band by band and fitted with a
    power law. The models of Mars and of the giants hold between 90 and 217 GHz. At
    90 GHz Jupiter, Uranus and Neptune are 173.1, 124.5 and 120.4 K, with errors of
    0.5%, 1.0% and 1.3% (see :func:`_brightness_error`). The emission of Venus also
    comes from its atmosphere, :math:`\beta = 0`: its temperatures are those of CLASS
    (Dahal et al. 2021, 2023) at 38.8, 93.7, 147.9 and 217.5 GHz, made thermodynamic
    band by band and fitted with a power law that holds between 38.8 and 217.5 GHz,
    for a disc of radius 6120 km. At 90 GHz it is 360.6 K, with an error of 0.3%.
    They are absolute temperatures, with the CMB that the planet blocks: subtract it
    as :func:`planet_flux` does. Jupiter, 30 to 50 arcsec across, is a poor
    calibrator for a beam of about 12 arcsec, and so is Venus when it is large: it
    goes from about 10 to about 60 arcsec.

    Parameters
    ----------
    body : :class:`~tolomeo._typing.SolarSystemBody`
        The planet: ``"venus"``, ``"mars"``, ``"jupiter"``, ``"uranus"`` or
        ``"neptune"``.
    sun_distance : float
        Distance of the planet from the Sun, in au.
    frequency : float, str or :class:`~astropy.units.Quantity`, optional
        Frequency. A number is in GHz. Defaults to ``90``.

    Returns
    -------
    float
        Brightness temperature, in K.

    Raises
    ------
    ValueError
        If there is no model for ``body`` (Saturn, whose rings add to the disc; the
        bodies whose temperature changes with the phase), or if ``frequency`` is out
        of the range of its model.

    Notes
    -----
    For Mars the distance from the Sun is not enough. Planck observed it three times
    (Planck Collaboration LII 2017, Table 4, surveys 1, 2 and 5: 198.4, 186.7 and
    197.7 K at 100 GHz, each :math:`\pm 0.7` K). Brought to the same distance with
    :math:`T\,(r_h / r_\mathrm{ref})^{1/2}`, they still differ by about
    :math:`\pm 5` K, or 2.5%: the second and the third were taken with Mars at almost
    the same distance from the Sun (1.665 and 1.651 au), and differ by 11 K. The rest
    is seasonal (the Martian season, the hemisphere in view, the dust), which this
    model does not hold. Their mean at 1.524 au, about 200.5 K at 100 GHz, is also 3%
    below the 206.8 K of Ulich.

    For an accurate calibration on Mars, take the temperature for the date and the
    frequency of the observation from the model of Lellouch & Amri (2008),
    https://lira.obspm.fr/perso/emmanuel-lellouch/mars/tedate_v1.2_100pts.php, which
    holds the season and the geometry of the planet. Multiply it by
    :math:`\zeta_P = 0.980`, the factor that brings the model to the calibration of
    Planck between 100 and 353 GHz (Planck LII, Sect. 3.1), and pass it as ``t_b`` to
    :func:`planet_flux` or :func:`planet_gain`, with an error of about 2%. It must be
    the temperature averaged over the disc, not in a beam.
    """
    try:
        body_brightness = _BRIGHTNESS[body.lower()]
    except KeyError:
        raise ValueError(
            f"No model of the brightness temperature of {body!r} (only of "
            f"{', '.join(_BRIGHTNESS)}): pass `t_b`."
        ) from None

    frequency = _to_unit(frequency, u.GHz)
    if frequency < body_brightness.nu_min or frequency > body_brightness.nu_max:
        raise ValueError(
            f"The model of the brightness temperature of {body!r} holds between "
            f"{body_brightness.nu_min:g} and {body_brightness.nu_max:g} GHz, not at "
            f"{frequency:g} GHz: pass `t_b`."
        )

    t0 = body_brightness.t0
    r_ref = body_brightness.r_ref
    pivot = body_brightness.pivot
    alpha = body_brightness.alpha
    beta = body_brightness.beta
    return t0 * (r_ref / sun_distance) ** beta * (frequency / pivot) ** alpha


def _brightness_error(
    body: SolarSystemBody, frequency: float | str | u.Quantity
) -> float:
    r"""
    Relative error of :func:`brightness_temperature` at ``frequency``.

    At the pivot :math:`\nu_0` of the power law, :math:`T_0` and :math:`\alpha` are
    not correlated (see :class:`_BrightnessModel`), so

    .. math::

        \frac{\sigma_T}{T} = \sqrt{\left(\frac{\sigma_{T_0}}{T_0}\right)^2
        + \ln^2\!\left(\frac{\nu}{\nu_0}\right)\sigma_\alpha^2},

    the smallest at the pivot. ``body`` must have a model and ``frequency``, a number
    in GHz, must be in its range: :func:`brightness_temperature` checks both.
    """
    frequency = _to_unit(frequency, u.GHz)

    body_brightness = _BRIGHTNESS[body.lower()]
    t0 = body_brightness.t0
    sigma_t0 = body_brightness.sigma_t0
    pivot = body_brightness.pivot
    sigma_alpha = body_brightness.sigma_alpha

    log = np.log(frequency / pivot)
    return float(np.sqrt((sigma_t0 / t0) ** 2 + (log * sigma_alpha) ** 2))


def planet_flux(
    body: SolarSystemBody,
    mjd: float,
    *,
    frequency: float | str | u.Quantity = 90.0,
    t_b: float | None = None,
    location: EarthLocation | None = None,
    ephemeris: EphemeridesType = "builtin",
) -> tuple[float, float, float]:
    r"""
    Flux density, apparent diameter and brightness temperature of a planet.

    The planet is a uniform disc of apparent diameter :math:`\theta_p`, from
    :func:`~tolomeo.coordinates._ephemeris.body_ephemeris`, at the brightness temperature
    :math:`T_B`. It covers the CMB behind it, so the map, which measures the sky
    against its surroundings, sees

    .. math::

        S = \Omega_p \left[B_\nu(T_B) - B_\nu(T_\mathrm{CMB})\right], \qquad
        \Omega_p = \frac{\pi \theta_p^2}{4},

    with :math:`B_\nu` the Planck function: the CMB is about 1.1 K at 90 GHz, 0.5% of
    Mars and 1% of Uranus.

    Parameters
    ----------
    body : :class:`~tolomeo._typing.SolarSystemBody`
        The planet.
    mjd : float
        Time of the observation, MJD (UTC): the mean time of the samples of the map.
    frequency : float, str or :class:`~astropy.units.Quantity`, optional
        Frequency. A number is in GHz. Defaults to ``90``.
    t_b : float or None, optional
        Brightness temperature, in K: averaged over the disc (not in a beam), absolute
        (with nothing of the CMB subtracted) and thermodynamic (that of the Planck
        function, not of Rayleigh-Jeans). None: from :func:`brightness_temperature`;
        for Mars a value from the model of Lellouch & Amri is better (see the Notes of
        :func:`brightness_temperature`). Defaults to ``None``.
    location : :class:`~astropy.coordinates.EarthLocation`, optional
        Location of the observer. Defaults to the Sardinia Radio Telescope (SRT).
    ephemeris : :class:`~tolomeo._typing.EphemeridesType`, optional
        Solar System ephemeris. Defaults to ``"builtin"``.

    Returns
    -------
    flux : float
        Flux density, in Jy.
    diameter : float
        Apparent diameter, in arcsec.
    t_b : float
        Brightness temperature used, in K: ``t_b`` if given, otherwise that of
        :func:`brightness_temperature` at ``frequency`` and at the distance of the
        planet from the Sun.

    Raises
    ------
    ValueError
        If ``t_b`` is None and there is no model for ``body``.
    """
    nu = _to_unit(frequency, u.GHz) * 1e9  # in Hz
    track = body_ephemeris(body, mjd, location=location, ephemeris=ephemeris)
    if t_b is None:
        t_b = brightness_temperature(body, float(track.sun_distance), frequency)

    diameter = float(track.diameter)  # radians
    solid_angle = np.pi * diameter**2 / 4
    flux = solid_angle * (_planck(nu, t_b) - _planck(nu, _T_CMB)) / _JANSKY
    return float(flux), diameter * _ARCSEC_PER_RAD, float(t_b)


def _model_map(
    params: NDArray[np.float64],
    kx: NDArray[np.float64],
    ky: NDArray[np.float64],
    diameter: float,
    pixel: float,
) -> NDArray[np.float64]:
    r"""
    Map of a uniform disc seen by a beam with a core and a halo, in pixels.

    The map is :math:`c + A\,[D * b * \Pi](\mathbf x - \mathbf x_0)`: the disc
    :math:`D` (integral 1), the beam :math:`b` (1 at its peak), the pixel :math:`\Pi`,
    a square of side ``pixel`` (integral 1: a pixel is the mean of the samples spread
    over it). A point source gives a peak :math:`A` without pixels, so :math:`A` is
    the gain times the flux density. The beam is an elliptical Gaussian core under a
    round Gaussian halo with the same centre,

    .. math::

        b(\mathbf x) = (1 - \eta)\,e^{-x'^2/2\sigma_x^2 - y'^2/2\sigma_y^2}
        + \eta\,e^{-r^2/2\sigma_h^2},

    with :math:`x', y'` along the axes of the core, :math:`\eta` the height of the
    halo over the peak and :math:`\sigma_h = \rho\sqrt{\sigma_x\sigma_y}`, so that
    :math:`b(0) = 1` whatever :math:`\eta`. The convolutions are products in Fourier
    space, where the three are known:

    .. math::

        \tilde D = \frac{2 J_1(\pi\theta_p k)}{\pi\theta_p k}, \quad
        \tilde b = (1 - \eta)\,2\pi\sigma_x\sigma_y\,
        e^{-2\pi^2(\sigma_x^2 k_{x'}^2 + \sigma_y^2 k_{y'}^2)}
        + \eta\,2\pi\sigma_h^2\,e^{-2\pi^2\sigma_h^2 k^2}, \quad
        \tilde\Pi = \mathrm{sinc}(p k_x)\,\mathrm{sinc}(p k_y),

    with :math:`k_{x'}, k_{y'}` the frequencies turned by the angle of the core. The
    inverse FFT is a sum over the grid of frequencies, of step :math:`1/(np)`, so it is
    divided by :math:`p^2`.

    Parameters
    ----------
    params : :class:`~numpy.ndarray` of float
        ``(A, x0, y0, fwhm_x, fwhm_y, phi, offset, eta, rho)``: the amplitude; the
        position, in arcsec from the centre of the pixel ``[n // 2, n // 2]``; the
        FWHM of the core of the beam along its axes, in arcsec; the angle of its x axis
        from the x axis of the map, in radians; the constant level; the height of the
        halo over the peak of the beam; the FWHM of the halo over the geometric mean
        of those of the core.
    kx, ky : :class:`~numpy.ndarray` of float
        Frequencies of the grid, in cycles per arcsec, as from
        ``np.meshgrid(np.fft.fftfreq(n, pixel), ...)``. Shape ``(ny, nx)``.
    diameter : float
        Diameter of the disc, in arcsec; 0 for a point source.
    pixel : float
        Side of the pixels, in arcsec.

    Returns
    -------
    :class:`~numpy.ndarray` of float
        The map, shape ``(ny, nx)``.
    """
    amplitude, x0, y0, fwhm_x, fwhm_y, phi, offset, eta, rho = params

    fwhm_h = rho * np.sqrt(fwhm_x * fwhm_y)

    if diameter > 0:
        arg = np.pi * diameter * np.hypot(kx, ky)
        disc = np.ones_like(arg)
        nonzero = arg > 0
        disc[nonzero] = 2 * j1(arg[nonzero]) / arg[nonzero]  # 1 at k = 0
    else:
        disc = 1.0

    sx, sy, sh = fwhm_x * _FWHM2SIGMA, fwhm_y * _FWHM2SIGMA, fwhm_h * _FWHM2SIGMA
    kx_beam = kx * np.cos(phi) + ky * np.sin(phi)
    ky_beam = -kx * np.sin(phi) + ky * np.cos(phi)
    beam = (
        (1 - eta)
        * 2
        * np.pi
        * sx
        * sy
        * np.exp(-2 * np.pi**2 * (sx**2 * kx_beam**2 + sy**2 * ky_beam**2))
    )
    beam += (
        eta
        * 2
        * np.pi
        * sh**2
        * np.exp(-2 * np.pi**2 * sh**2 * (kx_beam**2 + ky_beam**2))
    )
    window = np.sinc(pixel * kx) * np.sinc(pixel * ky)
    shift = np.exp(-2j * np.pi * (kx * x0 + ky * y0))

    spectrum = amplitude * disc * beam * window * shift
    return np.fft.fftshift(np.fft.ifft2(spectrum).real) / pixel**2 + offset


def _find_peak(sky_map: MapResult | BinnedMapResult, fwhm: float) -> tuple[int, int]:
    r"""
    Pixel of the source: the maximum of the map smoothed with the beam.

    The map is smoothed with a Gaussian of FWHM ``fwhm`` by a normalized
    convolution, which skips the pixels without data (NaN):

    .. math::

        \bar d = \frac{K * (m\,d)}{K * m},

    with :math:`K` the Gaussian, :math:`d` the map with 0 where it is NaN and
    :math:`m` 1 where the map has data and 0 elsewhere. :math:`K * m` is the fraction
    of the Gaussian that falls on data: where it is below 1/2, at the ragged edges of
    the map, the smoothed map is not used, so that their noise cannot win over the
    source. The smoothing also dilutes a single hot pixel, by about
    :math:`2\pi\sigma^2` with :math:`\sigma` in pixels.

    Parameters
    ----------
    sky_map : :class:`~tolomeo.map.MapResult` or :class:`~tolomeo.map.BinnedMapResult`
        Map of the source.
    fwhm : float
        FWHM of the Gaussian, the expected one of the beam, in arcsec.

    Returns
    -------
    tuple of int
        ``(iy, ix)``: the row and the column of the maximum.

    Raises
    ------
    ValueError
        If no pixel has data under at least half of the Gaussian.
    """
    data = sky_map.image
    valid = np.isfinite(data)
    sigma = fwhm * _FWHM2SIGMA / sky_map.geometry.pixel_size

    num = gaussian_filter(np.where(valid, data, 0.0), sigma, mode="constant", cval=0.0)
    den = gaussian_filter(valid.astype(float), sigma, mode="constant", cval=0.0)
    ok = den > 0.5

    smooth = np.full(data.shape, np.nan)
    smooth[ok] = num[ok] / den[ok]

    if not np.any(np.isfinite(smooth)):
        raise ValueError(
            f"No pixel of the map has data under half of a beam of {fwhm:g} arcsec: "
            "there is no source to find."
        )

    if np.nanmax(smooth) <= np.nanmedian(smooth):
        raise ValueError("No source above the median of the map.")

    iy, ix = np.unravel_index(np.nanargmax(smooth), smooth.shape)
    return int(iy), int(ix)


def _cutout(
    sky_map: MapResult | BinnedMapResult, radius: float, center: tuple[int, int]
) -> tuple[NDArray, NDArray, NDArray, NDArray, tuple[float, float]]:
    """
    Square of the map around ``center``, with the noise and the frequencies of it.

    ``center`` is the pixel ``(iy, ix)`` of the source, from :func:`_find_peak`. The
    square has half side ``radius``, cut where it would leave the map, and
    ``center`` at its pixel ``[n // 2, n // 2]``, the origin of :func:`_model_map`.

    Returns ``data``, ``sigma`` (NaN where unknown), ``kx``, ``ky`` and the position of
    ``center`` (the centre of that pixel) in arcsec from the centre of the map.
    """
    pixel = sky_map.geometry.pixel_size
    ny, nx = sky_map.image.shape
    iy0, ix0 = center
    half = min(int(np.ceil(radius / pixel)), iy0, ix0, ny - iy0, nx - ix0)
    if half < 3:
        raise ValueError(
            f"The source, at pixel {center} (row, column) of a map of {ny} x {nx}, "
            "is too close to the edge of the map for a fit."
        )
    rows, cols = slice(iy0 - half, iy0 + half), slice(ix0 - half, ix0 + half)

    data = np.asarray(sky_map.image[rows, cols], dtype=np.float64)
    hits = sky_map.hits[rows, cols].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        # imported here, not at the top: see the imports of this module
        from ..map import BinnedMapResult

        if isinstance(sky_map, BinnedMapResult):
            # the noise of one sample: the median of the std of the pixels, which near a
            # bright source also holds the change of the signal across the pixel
            sigma = np.nanmedian(sky_map.std[rows, cols]) / np.sqrt(hits)
        elif sky_map.weights is not None:
            sigma = 1 / np.sqrt(sky_map.weights[rows, cols])
        else:
            sigma = 1 / np.sqrt(hits)
    sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nan)

    freqs = np.fft.fftfreq(2 * half, d=pixel)
    kx, ky = np.meshgrid(freqs, freqs)

    # MapGeometry puts the centre of pixel ix at (ix + 0.5 - nx / 2) * pixel from the
    # centre of the map, a corner between pixels when nx is even
    origin = ((ix0 + 0.5 - nx / 2) * pixel, (iy0 + 0.5 - ny / 2) * pixel)
    return data, sigma, kx, ky, origin


def antenna_gain(
    sky_map: MapResult | BinnedMapResult,
    flux: float,
    flux_error: float | None = None,
    diameter: float | str | u.Quantity = 0.0,
    *,
    fwhm: float | str | u.Quantity = 12.0,
    fit_radius: float | str | u.Quantity | None = None,
    frequency: float | str | u.Quantity | None = None,
) -> AntennaGain:
    r"""
    Gain of the antenna from the map of a source of known flux density.

    The map, calibrated in temperature (for a planet, made from
    :meth:`~tolomeo.tod.Scan.make_comoving`, best with the ``"azel"`` frame where the
    beam does not turn), is fitted within ``fit_radius`` of the source, which needs not
    be at the centre of the map: it is the maximum of the map smoothed with a Gaussian
    of FWHM ``fwhm`` (see :func:`_find_peak`), so it must be the brightest thing in the
    map on the scale of the beam. The fit is of the disc of the source seen by the beam,
    an elliptical Gaussian core under a round Gaussian halo, and averaged over the
    pixels, plus a constant level (see :func:`_model_map`). The amplitude :math:`A` of
    the fit is the peak of a point source of the same flux density, so the gain is
    :math:`G = A / S`: the disc, the halo and the pixels are in the model and need no
    correction. The free parameters are :math:`A`, the position, the two FWHM and the
    angle of the core, the height and the FWHM of the halo and the level; the noise of
    every pixel weights the fit.

    The halo is told from the level only if it falls within the square of the fit:
    its FWHM stays below the distance from the edge of the source to the edge of the
    square, :math:`R - D/2`, taking ``fwhm`` for the core, and above 1.5 times that
    of the core, closer to which the two Gaussians are one.

    Parameters
    ----------
    sky_map : :class:`~tolomeo.map.MapResult` or :class:`~tolomeo.map.BinnedMapResult`
        Map of the source, in a temperature; a :class:`~tolomeo.map.BinnedMapResult`
        has no unit and is taken to be in K.
    flux : float
        Flux density of the source, in Jy: :func:`planet_flux` for a planet, a
        measure of the same days for a variable source like 3C84.
    flux_error : float or None, optional
        Error of ``flux``, in Jy. Its relative value is that of the gain,
        :math:`\sigma_G = G\,\sigma_S / S`: the ``gain_model_error`` of the result.
        Defaults to ``None``: not known.
    diameter : float, str or :class:`~astropy.units.Quantity`, optional
        Apparent diameter of the source. A number is in arcsec. Defaults to ``0``: a
        point source.
    fwhm : float, str or :class:`~astropy.units.Quantity`, optional
        Expected FWHM of the core of the beam, the starting point of the fit; the
        fitted ones must stay between 0.4 and 2.5 times it. A number is in arcsec.
        Defaults to ``12``.
    fit_radius : float, str or :class:`~astropy.units.Quantity` or None, optional
        Half side of the square of the map in the fit, cut to the map. A number is in
        arcsec. None: ``diameter / 2 + 5 * fwhm``, which holds the source, its beam
        and a halo up to five times wider than ``fwhm``. Defaults to ``None``.
    frequency : float, str or :class:`~astropy.units.Quantity` or None, optional
        Frequency of the observation. A number is in GHz. It is only stored in the
        result, for the conversion of a map to a brightness temperature. Defaults to
        ``None``.

    Returns
    -------
    AntennaGain
        The gain in K/Jy, its error, the fitted beam (core and halo) and position,
        and the quality of the fit.

    Raises
    ------
    ValueError
        If the map is not in a temperature, if ``flux`` is not positive or
        ``flux_error`` is negative, if the map has no data, if the source is too close
        to the edge of the map, if the map has no source above its median, if the square
        of the fit has no room for a halo, if the fit fails, if a fitted FWHM of the
        core is at its limit, or if the fit finds a halo (its height above three times
        its error) with its FWHM at a limit.
    """
    unit = getattr(sky_map, "unit", None)
    if unit is not None and not _is_temperature(unit):
        raise ValueError(
            f"The map is in {unit!r}, not a temperature: convert the TOD with antenna_temperature first."
        )
    to_kelvin = 1.0 if unit is None else u.Unit(unit, format="fits").to(u.K)
    if flux <= 0:
        raise ValueError(f"`flux` must be positive, got {flux} Jy.")
    if flux_error is not None and flux_error < 0:
        raise ValueError(f"`flux_error` must not be negative, got {flux_error} Jy.")

    diameter = _to_unit(diameter, u.arcsec)
    fwhm = _to_unit(fwhm, u.arcsec)
    if fit_radius is None:
        radius = diameter / 2 + 5 * fwhm
    else:
        radius = _to_unit(fit_radius, u.arcsec)
    pixel = sky_map.geometry.pixel_size

    center = _find_peak(sky_map, fwhm)
    data, sigma, kx, ky, origin = _cutout(sky_map, radius, center)
    valid = np.isfinite(data) & np.isfinite(sigma)
    n_pixels = int(valid.sum())
    if n_pixels <= 9:
        raise ValueError(f"Only {n_pixels} valid pixels within {radius:g} arcsec.")

    level = float(np.median(data[valid]))
    peak = float(np.max(data[valid])) - level
    if peak <= 0:
        raise ValueError("No source above the median of the map.")

    def residuals(params: NDArray[np.float64]) -> NDArray[np.float64]:
        model = _model_map(params, kx, ky, diameter, pixel)
        return ((data - model) / sigma)[valid]

    rho_max = (data.shape[0] // 2 * pixel - diameter / 2) / fwhm
    if rho_max <= _HALO_RATIO_MIN:
        raise ValueError(
            f"The fit window leaves no room for a halo: it allows a halo FWHM of at "
            f"most {rho_max:.2g} times `fwhm`, below the minimum {_HALO_RATIO_MIN}. "
            "Use a larger `fit_radius` or a larger map."
        )

    rho_start = min(3, np.mean([_HALO_RATIO_MIN, rho_max]))

    low, high = _FWHM_RANGE[0] * fwhm, _FWHM_RANGE[1] * fwhm
    start = [peak, 0.0, 0.0, fwhm, fwhm, 0.0, level, 0.1, rho_start]
    lower = [0.0, -radius / 2, -radius / 2, low, low, -np.pi / 2, -np.inf]
    upper = [np.inf, radius / 2, radius / 2, high, high, np.pi / 2, np.inf]
    # the halo: its height over the peak and its FWHM over that of the core
    lower += [0.0, _HALO_RATIO_MIN]
    upper += [1.0, rho_max]
    fit = least_squares(residuals, start, bounds=(lower, upper), x_scale="jac")
    if not fit.success:
        raise ValueError(f"The fit failed: {fit.message}")

    amplitude, x0, y0, fwhm_x, fwhm_y, phi, offset, eta, rho = fit.x

    # the errors from the inverse of J^T J, scaled by the reduced chi2: right also
    # when the noise is known up to a constant. pinv: for a round beam the angle is
    # not determined
    chi2_red = float(np.sum(fit.fun**2) / (n_pixels - len(fit.x)))
    covariance = np.linalg.pinv(fit.jac.T @ fit.jac) * chi2_red
    errors = np.sqrt(np.diag(covariance))

    for value in (fwhm_x, fwhm_y):
        if np.isclose(value, low, rtol=1e-3) or np.isclose(value, high, rtol=1e-3):
            raise ValueError(
                f"A fitted FWHM is at its limit ({value:.3g} arcsec, the range is "
                f"{low:.3g} to {high:.3g}): is the source the brightest thing in the "
                "map, and is `fwhm` right?"
            )

    # a halo with rho at a limit is not measured: at the upper one it is as wide as
    # the window, a constant for the fit; at the lower one it only widens the core.
    # Without a halo (eta within 3 sigma of 0, eta is params[7]) rho does not change
    # the model, and wherever it stops is no error
    if eta > 3 * errors[7]:
        if np.isclose(rho, rho_max, rtol=1e-3):
            raise ValueError(
                f"The halo is as wide as the fit window allows ({rho:.3g} times the "
                "FWHM of the core): use a larger `fit_radius` or a larger map."
            )
        if np.isclose(rho, _HALO_RATIO_MIN, rtol=1e-3):
            raise ValueError(
                f"The halo is as narrow as allowed ({rho:.3g} times the FWHM of the "
                "core): the beam has no halo distinct from its core."
            )

    # peak of the source over A: the value of the model, with A = 1, at the source
    unit_source = [1.0, 0.0, 0.0, fwhm_x, fwhm_y, phi, 0.0, eta, rho]
    half = data.shape[0] // 2
    dilution = float(_model_map(unit_source, kx, ky, diameter, pixel)[half, half])

    # one ellipse, two descriptions: name the major axis
    if fwhm_y > fwhm_x:
        fwhm_x, fwhm_y, phi = fwhm_y, fwhm_x, phi + np.pi / 2
    angle = (np.rad2deg(phi) + 90) % 180 - 90

    gain = float(amplitude * to_kelvin / flux)
    gain_model_error = None if flux_error is None else gain * flux_error / flux

    return AntennaGain(
        gain=gain,
        gain_error=float(errors[0] * to_kelvin / flux),
        gain_model_error=gain_model_error,
        frequency=None if frequency is None else _to_unit(frequency, u.GHz),
        flux=float(flux),
        diameter=float(diameter),
        dilution=dilution,
        fwhm_major=float(fwhm_x),
        fwhm_minor=float(fwhm_y),
        angle=float(angle),
        halo_height=float(eta),
        halo_fwhm=float(rho * np.sqrt(fwhm_x * fwhm_y)),
        x0=float(x0 + origin[0]),
        y0=float(y0 + origin[1]),
        offset=float(offset),
        chi2_red=chi2_red,
        n_pixels=n_pixels,
        source_name=getattr(sky_map, "source_name", None),
        mjd=getattr(sky_map, "mjd", None),
        mean_elevation=getattr(sky_map, "mean_elevation", None),
    )


def planet_gain(
    sky_map: MapResult | BinnedMapResult,
    body: SolarSystemBody,
    mjd: float,
    *,
    frequency: float | str | u.Quantity = 90.0,
    t_b: float | None = None,
    t_b_error: float | None = None,
    location: EarthLocation | None = None,
    ephemeris: EphemeridesType = "builtin",
    fwhm: float | str | u.Quantity = 12.0,
    fit_radius: float | str | u.Quantity | None = None,
) -> AntennaGain:
    r"""
    Gain of the antenna from the map of a planet.

    :func:`planet_flux` gives the flux density, the apparent diameter and the brightness
    temperature of the planet at ``mjd``, :func:`antenna_gain` fits the map with the
    first two. The error :math:`\sigma_T` of the brightness temperature goes into the
    gain through the flux density, :math:`\sigma_G / G = \sigma_S / S`, as
    ``gain_model_error``:

    .. math::

        \frac{\sigma_G}{G} = \frac{\sigma_T}{T_B}\,
        \frac{x\,e^{x} / (e^{x} - 1)^2}{1 / (e^{x} - 1) - 1 / (e^{x_c} - 1)},
        \qquad x = \frac{h\nu}{k T_B}, \quad x_c = \frac{h\nu}{k T_\mathrm{CMB}},

    the derivative of :math:`S \propto B_\nu(T_B) - B_\nu(T_\mathrm{CMB})`. The second
    factor is 1 for Rayleigh-Jeans and no CMB; at 90 GHz it is 1.01 (Venus) to 1.03
    (Neptune).

    Parameters
    ----------
    sky_map : :class:`~tolomeo.map.MapResult` or :class:`~tolomeo.map.BinnedMapResult`
        Map of the planet, calibrated in temperature, where the planet is the
        brightest source: made from :meth:`~tolomeo.tod.Scan.make_comoving`, best in
        the ``"azel"`` frame.
    body : :class:`~tolomeo._typing.SolarSystemBody`
        The planet.
    mjd : float
        Time of the map, MJD (UTC): the mean time of its samples.
    frequency : float, str or :class:`~astropy.units.Quantity`, optional
        Frequency. A number is in GHz. Defaults to ``90``.
    t_b : float or None, optional
        Brightness temperature, in K: averaged over the disc (not in a beam), absolute
        (with nothing of the CMB subtracted) and thermodynamic (that of the Planck
        function, not of Rayleigh-Jeans). None: from :func:`brightness_temperature`;
        for Mars a value from the model of Lellouch & Amri is better (see the Notes of
        :func:`brightness_temperature`). Defaults to ``None``.
    t_b_error : float or None, optional
        Error of the brightness temperature, in K. None: that of the model of
        :func:`brightness_temperature` when ``t_b`` is None, otherwise not known.
        Defaults to ``None``.
    location : :class:`~astropy.coordinates.EarthLocation`, optional
        Location of the observer. Defaults to the Sardinia Radio Telescope (SRT).
    ephemeris : :class:`~tolomeo._typing.EphemeridesType`, optional
        Solar System ephemeris. Defaults to ``"builtin"``.
    fwhm, fit_radius : float, str or :class:`~astropy.units.Quantity`, optional
        As in :func:`antenna_gain`.

    Returns
    -------
    AntennaGain
        As from :func:`antenna_gain`, with ``gain_model_error``, the brightness
        temperature ``t_b``, the name of the planet when the map has none, and
        ``mjd``.

    Raises
    ------
    ValueError
        As :func:`planet_flux` and :func:`antenna_gain`.
    """
    flux, diameter, t_b_used = planet_flux(
        body, mjd, frequency=frequency, t_b=t_b, location=location, ephemeris=ephemeris
    )
    result = antenna_gain(
        sky_map, flux, diameter=diameter, fwhm=fwhm, fit_radius=fit_radius
    )

    if t_b_error is None and t_b is None:
        t_b_error = _brightness_error(body, frequency) * t_b_used

    if t_b_error is None:
        model_error = None
    else:
        nu = _to_unit(frequency, u.GHz) * 1e9
        x = h * nu / (k * t_b_used)
        xc = h * nu / (k * _T_CMB)
        num = x * np.exp(x) / np.expm1(x) ** 2
        den = 1 / np.expm1(x) - 1 / np.expm1(xc)
        model_error = t_b_error * result.gain * num / (t_b_used * den)

    return result.model_copy(
        update={
            "gain_model_error": model_error,
            "source_name": result.source_name or body,
            "mjd": float(mjd),
            "t_b": t_b_used,
            "frequency": _to_unit(frequency, u.GHz),
        }
    )
