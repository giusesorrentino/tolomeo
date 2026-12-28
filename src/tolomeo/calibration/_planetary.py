"""
Planets as calibrators: their brightness temperature, their flux density and the gain
from their map.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation
from scipy.constants import c, h, k

from .._lib.units import _ARCSEC_PER_RAD, _T_CMB, _to_unit
from .._typing import EphemeridesType, SolarSystemBody
from ..coordinates._ephemeris import body_ephemeris
from ..instrument import Bandpass
from ..instrument._bandpass import _as_frequency
from ._gain import AntennaGain, Calibrator, antenna_gain

# map imports calibration (the gain): here the maps are only annotations
if TYPE_CHECKING:
    from ..mapmaking import MapResult

__all__ = [
    "brightness_temperature",
    "planet_flux",
    "planet_gain",
]

# one jansky, in W m-2 Hz-1
_JANSKY = 1e-26

# fraction of the weight of a band that may lie out of the range of the model of a
# planet: planet_flux leaves that part out and averages over the rest. Leaving out a
# fraction f of the weight moves the average by about f times the relative
# difference of the flux density there, so by less than about 1e-3: far below the
# error of any model of a planet (1% for Uranus). The tails of the measured band of
# MISTRAL, 60 to 70 GHz, hold 3.7e-4 of its weight
_BAND_TOLERANCE = 1e-3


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
        Frequencies, in GHz, between which the model holds. Defaults to 70 and 217:
        the bands of Planck HFI of the fit (100 to 217 GHz), extrapolated down to 70
        GHz, below the band of MISTRAL (80 to 98 GHz at half power).
    """

    t0: float
    sigma_t0: float
    pivot: float
    alpha: float
    sigma_alpha: float
    r_ref: float
    beta: float
    nu_min: float = 70.0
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


def _planck(frequency: float, temperature: float) -> float:
    """Planck function, in W m-2 Hz-1 sr-1, at ``frequency`` in Hz and in K."""
    return 2 * h * frequency**3 / c**2 / np.expm1(h * frequency / (k * temperature))


def brightness_temperature(
    body: SolarSystemBody,
    sun_distance: float,
    frequency: float | str | u.Quantity | Bandpass = 89.39,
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
    power law. The models of Mars and of the giants hold between 70 and 217 GHz,
    extrapolated below 100 GHz. At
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
    frequency : float, str, :class:`~astropy.units.Quantity` or :class:`~tolomeo.instrument.Bandpass`, optional
        Frequency. A number is in GHz. A band gives the temperature at its
        :attr:`~tolomeo.instrument.Bandpass.center`. Defaults to ``89.39``, the centre
        of the band of MISTRAL.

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

    frequency = _as_frequency(frequency)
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
    frequency = _as_frequency(frequency)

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
    frequency: float | str | u.Quantity | Bandpass = 89.39,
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
    Mars and 1% of Uranus. Over a band (a :class:`~tolomeo.instrument.Bandpass` as
    ``frequency``) it is the average that the detector sees for a compact source,

    .. math::

        \langle S \rangle = \frac{\int \tau\, \nu^{q + 2}\, S(\nu)\, d\nu}
        {\int \tau\, \nu^{q + 2}\, d\nu},

    with :math:`\tau` the efficiency of the band and :math:`q` its
    ``throughput_exponent`` (see :meth:`~tolomeo.instrument.Bandpass.average`), and
    :math:`T_B` at each frequency.

    Parameters
    ----------
    body : :class:`~tolomeo._typing.SolarSystemBody`
        The planet.
    mjd : float
        Time of the observation, MJD (UTC): the mean time of the samples of the map.
    frequency : float, str, :class:`~astropy.units.Quantity` or :class:`~tolomeo.instrument.Bandpass`, optional
        Frequency. A number is in GHz. A band gives the flux density averaged over it
        for a compact source (see the formula above), with the brightness temperature
        of the model at each frequency of the band, or ``t_b`` at all of them. The
        part of the band out of the range of the model (``nu_min`` to ``nu_max`` of
        :data:`_BRIGHTNESS`), as the tails of a measured band, is left out if it holds
        at most ``_BAND_TOLERANCE`` of the weight of the band, and the average is over
        the rest; with ``t_b`` nothing is left out. Defaults to ``89.39``, the centre
        of the band of MISTRAL.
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
        :func:`brightness_temperature` at ``frequency`` (at the centre of a band) and
        at the distance of the planet from the Sun.

    Raises
    ------
    ValueError
        If ``t_b`` is None and there is no model for ``body``, if a single
        ``frequency`` is out of the range of its model, or if more than
        ``_BAND_TOLERANCE`` of the weight of a band is.
    """
    track = body_ephemeris(body, mjd, location=location, ephemeris=ephemeris)
    sun_distance = float(track.sun_distance)
    diameter = float(track.diameter)  # radians
    solid_angle = np.pi * diameter**2 / 4

    def spectrum(nu_ghz):
        """Flux density, in Jy, at the frequencies ``nu_ghz`` (GHz, an array)."""
        if t_b is None:
            t = np.array(
                [brightness_temperature(body, sun_distance, f) for f in nu_ghz]
            )
        else:
            t = t_b
        nu = nu_ghz * 1e9  # in Hz
        return solid_angle * (_planck(nu, t) - _planck(nu, _T_CMB)) / _JANSKY

    if isinstance(frequency, Bandpass):
        band = frequency
        model = _BRIGHTNESS.get(body.lower())
        if t_b is None and model is not None:
            low, high = model.nu_min, model.nu_max
            outside = band.average(lambda nu: (nu < low) | (nu > high))
            if outside > _BAND_TOLERANCE:
                raise ValueError(
                    f"The model of the brightness temperature of {body!r} holds "
                    f"between {low:g} and {high:g} GHz, but {outside:.1e} of the "
                    f"weight of the band is out of it (at most {_BAND_TOLERANCE:g} "
                    "can be left out): pass `t_b`."
                )
            if outside > 0:
                # the tails out of the model, of a negligible weight, are left out
                inside = (band.frequency >= low) & (band.frequency <= high)
                band = Bandpass(
                    frequency=band.frequency[inside],
                    efficiency=band.efficiency[inside],
                    throughput_exponent=band.throughput_exponent,
                )
        flux = band.average(spectrum)
    else:
        flux = spectrum(np.array([_to_unit(frequency, u.GHz)]))[0]

    if t_b is None:
        t_b = brightness_temperature(body, sun_distance, frequency)
    return float(flux), diameter * _ARCSEC_PER_RAD, float(t_b)


def _add_planet(
    gain: AntennaGain,
    body: SolarSystemBody,
    mjd: float,
    frequency: float | str | u.Quantity | Bandpass,
    t_b: float,
    t_b_error: float | None,
) -> AntennaGain:
    """
    ``gain`` with the model of the planet it was measured on.

    ``gain`` has in its ``source`` the flux density of the planet. This adds ``frequency``,
    ``mjd``, the ``model_error`` that comes from the error ``t_b_error`` of the brightness
    temperature ``t_b`` (see the formula in :func:`planet_gain`) and, in ``source``, the
    two temperatures and the name of the planet when there is none.
    """
    if t_b_error is None:
        model_error = None
    else:
        nu = _as_frequency(frequency) * 1e9
        x = h * nu / (k * t_b)
        xc = h * nu / (k * _T_CMB)
        num = x * np.exp(x) / np.expm1(x) ** 2
        den = 1 / np.expm1(x) - 1 / np.expm1(xc)
        model_error = float(t_b_error * gain.value * num / (t_b * den))

    # validated, unlike an update of model_copy: a negative t_b_error is refused
    source = Calibrator.model_validate(
        gain.source.model_dump()
        | {
            "name": gain.source.name or body,
            "t_b": t_b,
            "t_b_error": None if t_b_error is None else float(t_b_error),
        }
    )

    return gain.model_copy(
        update={
            "model_error": model_error,
            "frequency": frequency
            if isinstance(frequency, Bandpass)
            else _to_unit(frequency, u.GHz),
            "mjd": float(mjd),
            "source": source,
        }
    )


def planet_gain(
    sky_map: MapResult,
    body: SolarSystemBody,
    mjd: float,
    *,
    frequency: float | str | u.Quantity | Bandpass = 89.39,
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
    ``model_error``:

    .. math::

        \frac{\sigma_G}{G} = \frac{\sigma_T}{T_B}\,
        \frac{x\,e^{x} / (e^{x} - 1)^2}{1 / (e^{x} - 1) - 1 / (e^{x_c} - 1)},
        \qquad x = \frac{h\nu}{k T_B}, \quad x_c = \frac{h\nu}{k T_\mathrm{CMB}},

    the derivative of :math:`S \propto B_\nu(T_B) - B_\nu(T_\mathrm{CMB})`. The second
    factor is 1 for Rayleigh-Jeans and no CMB; at 90 GHz it is 1.01 (Venus) to 1.03
    (Neptune).

    Parameters
    ----------
    sky_map : :class:`~tolomeo.mapmaking.MapResult`
        Map of the planet, calibrated in temperature, where the planet is the
        brightest source: made from :meth:`~tolomeo.scan.Scan.make_comoving`, best in
        the ``"azel"`` frame.
    body : :class:`~tolomeo._typing.SolarSystemBody`
        The planet.
    mjd : float
        Time of the map, MJD (UTC): the mean time of its samples.
    frequency : float, str, :class:`~astropy.units.Quantity` or :class:`~tolomeo.instrument.Bandpass`, optional
        Frequency. A number is in GHz. With a band the flux density of
        :func:`planet_flux` is averaged over it, and the gain is the one of a source
        with the spectrum of the planet; the ``frequency`` of the gain, and that of
        the error of the model, is the :attr:`~tolomeo.instrument.Bandpass.center`.
        Defaults to ``89.39``, the centre of the band of MISTRAL.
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
        As from :func:`antenna_gain`, with ``model_error``, ``frequency`` and
        ``mjd``, and in ``source`` the brightness temperature ``t_b`` and its error
        ``t_b_error`` and the name of the planet when the map has none.

    Raises
    ------
    ValueError
        As :func:`planet_flux` and :func:`antenna_gain`, or if ``t_b_error`` is
        negative.
    """
    flux, diameter, t_b_used = planet_flux(
        body, mjd, frequency=frequency, t_b=t_b, location=location, ephemeris=ephemeris
    )
    result = antenna_gain(
        sky_map, flux, diameter=diameter, fwhm=fwhm, fit_radius=fit_radius
    )

    if t_b_error is None and t_b is None:
        t_b_error = _brightness_error(body, frequency) * t_b_used

    return _add_planet(result, body, mjd, frequency, t_b_used, t_b_error)
