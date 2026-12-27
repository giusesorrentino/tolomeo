"""
The antenna gain: its measurement on the map of a calibrator, and the gain stored on
the data by a conversion between K and Jy/beam.
"""

from __future__ import annotations

from math import exp, isclose, log, pi
from typing import TYPE_CHECKING, Any, Self

import astropy.units as u
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq, least_squares
from scipy.special import j1

from .._lib.messages import _warn
from .._lib.units import _FWHM2SIGMA, _is_temperature, _to_unit
from ..instrument import Bandpass
from ..instrument._bandpass import _as_frequency

# map imports calibration (the gain): here the maps are only annotations
if TYPE_CHECKING:
    from ..mapmaking import BinnedMapResult, MapResult

# limits of the fitted FWHM, relative to the expected one
_FWHM_RANGE = (0.4, 2.5)
# smallest FWHM of the halo of the beam over that of its core: closer, the two
# Gaussians are one
_HALO_RATIO_MIN = 1.5


class Beam(BaseModel):
    """
    Beam an antenna gain was measured with: an elliptical Gaussian core and a round
    Gaussian halo with the same centre.

    It is the beam fitted on the map of the calibrator by
    :func:`~tolomeo.calibration.antenna_gain`. Its solid angle is :attr:`area`, and its
    FWHM, halo included, is :attr:`effective_fwhm`.

    Attributes
    ----------
    fwhm_major : float
        FWHM of the core along its major axis, in arcsec, without the disc of the
        calibrator and the pixels. Positive.
    fwhm_minor : float
        FWHM of the core along its minor axis, in arcsec, as ``fwhm_major``. Positive.
    angle : float
        Angle of the major axis of the core from the x axis of the map towards the y
        axis, in degrees, between -90 (included) and 90 (excluded): the convention of
        the ``beam`` of :func:`~tolomeo.plotting.plot_map`. It is measured on the axes
        of the map of the calibrator. Not determined for a round core.
        Defaults to ``0``.
    halo_height : float
        Height of the halo over the peak of the beam, between 0 and 1; 0 for a beam
        without halo. Not the fraction of the power in the halo (see :attr:`area`).
        Defaults to ``0``.
    halo_fwhm : float
        FWHM of the halo, in arcsec. Not determined when ``halo_height`` is 0.
        Defaults to ``0``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    fwhm_major: float = Field(gt=0)  # in arcsec
    fwhm_minor: float = Field(gt=0)  # in arcsec
    angle: float = Field(default=0.0, ge=-90, lt=90)  # in deg
    halo_height: float = Field(default=0.0, ge=0, le=1)
    halo_fwhm: float = Field(default=0.0, ge=0)  # in arcsec

    @model_validator(mode="after")
    def _check_halo(self) -> Self:
        """
        Refuse a halo with a height but without a FWHM: it would take its height from
        the core and add nothing to :attr:`area`.
        """
        if self.halo_height > 0 and isclose(self.halo_fwhm, 0.0):
            raise ValueError(
                f"`halo_height` is {self.halo_height} but `halo_fwhm` is 0: a halo "
                "needs a FWHM."
            )
        return self

    @property
    def area(self) -> float:
        r"""
        Solid angle of the beam, core and halo, in square arcsec.

        The integral of the beam, 1 at its peak:

        .. math::

            \Omega_B = 2\pi\left[(1 - \eta)\,\sigma_x\sigma_y + \eta\,\sigma_h^2\right],

        with :math:`\eta` the ``halo_height`` and :math:`\sigma = \mathrm{FWHM} /
        \sqrt{8 \ln 2}` the standard deviations of the core (``fwhm_major``,
        ``fwhm_minor``) and of the halo (``halo_fwhm``). Without a halo it is
        :math:`\pi\,\mathrm{FWHM}_\mathrm{maj}\mathrm{FWHM}_\mathrm{min} / (4\ln 2)`.
        With the frequency, it converts a flux density per beam to a brightness
        temperature (see :func:`~tolomeo._lib.units._conversion_factor`).
        """
        sx = self.fwhm_major * _FWHM2SIGMA
        sy = self.fwhm_minor * _FWHM2SIGMA
        sh = self.halo_fwhm * _FWHM2SIGMA
        core = (1 - self.halo_height) * sx * sy
        halo = self.halo_height * sh**2
        return 2 * pi * (core + halo)

    @property
    def effective_fwhm(self) -> tuple[float, float]:
        r"""
        FWHM of the whole beam, core and halo, along the major and minor axis of the
        core, in arcsec.

        Along an axis of the core with FWHM :math:`F_c`, half of it is the distance
        :math:`r` from the centre at which the beam, 1 at its peak, is 1/2:

        .. math::

            (1 - \eta)\,2^{-4r^2/F_c^2} + \eta\,2^{-4r^2/F_h^2} = \frac{1}{2},

        with :math:`\eta` the ``halo_height`` and :math:`F_h` the ``halo_fwhm``. The
        halo is round, so the axes of the core are the axes of the beam. Without a
        halo (``halo_height`` 0, whatever ``halo_fwhm``) it is ``(fwhm_major,
        fwhm_minor)``; otherwise each value is between the FWHM of the core along
        that axis and the one of the halo.

        It is the size of the beam that one sees in a map, as the ``beam`` of
        :func:`~tolomeo.plotting.plot_map`. The contour at half maximum is not an
        ellipse, so the ellipse with these two axes is an approximation of it. It
        does not give the solid angle of the beam: with a halo, :attr:`area` is not
        :math:`\pi\,\mathrm{FWHM}_\mathrm{maj}\mathrm{FWHM}_\mathrm{min} / (4\ln 2)`
        of these FWHM.
        """
        fh = self.halo_fwhm
        if isclose(fh, 0.0):
            return self.fwhm_major, self.fwhm_minor

        def beam(r: float, fc: float) -> float:
            core = (1 - self.halo_height) * exp(-4 * log(2) * r**2 / fc**2)
            halo = self.halo_height * exp(-4 * log(2) * r**2 / fh**2)
            return core + halo

        def f(r: float, fc: float) -> float:
            return beam(r, fc) - 1 / 2

        result = []
        for fc in (self.fwhm_major, self.fwhm_minor):
            result.append(2 * brentq(f, 0, max(fc, fh), args=(fc,)))

        return result[0], result[1]


class Calibrator(BaseModel):
    """
    Source an antenna gain was measured on, and the model of its flux density.

    :func:`~tolomeo.calibration.antenna_gain` gives ``name`` (the ``source_name`` of
    the map), ``flux``, ``flux_error``, ``diameter`` and ``spectral_index``;
    :func:`~tolomeo.calibration.planet_gain` also ``t_b`` and ``t_b_error``. A gain
    read from a map (:func:`~tolomeo.io.read_map`) has the fields written in its
    ``"GAIN"`` extension.

    Attributes
    ----------
    name : str, optional
        Name of the source. Defaults to ``None``: not known.
    flux : float, optional
        Flux density of the source, in Jy, the one the gain is divided by: over a band
        its average (see :func:`~tolomeo.calibration.antenna_gain`). Positive.
        Defaults to ``None``: not known.
    flux_error : float, optional
        Error of ``flux``, in Jy. Defaults to ``None``: not known.
    diameter : float, optional
        Apparent diameter of the source, in arcsec: 0 for a point source. Defaults to
        ``None``: not known.
    t_b : float, optional
        Brightness temperature of the planet behind ``flux``, in K. Defaults to
        ``None``: not a planet, or not known.
    t_b_error : float, optional
        Error of ``t_b``, in K. Defaults to ``None``: not known.
    spectral_index : float, optional
        Spectral index of the flux density with which ``flux`` was averaged over the
        band, from the one at its center. Defaults to ``None``: none, a planet (whose
        spectrum comes from its model) or a flux density taken as the average over
        the band.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str | None = None
    flux: float | None = Field(default=None, gt=0)  # in Jy
    flux_error: float | None = Field(default=None, ge=0)  # in Jy
    diameter: float | None = Field(default=None, ge=0)  # in arcsec
    t_b: float | None = Field(default=None, gt=0)  # in K
    t_b_error: float | None = Field(default=None, ge=0)  # in K
    spectral_index: float | None = None


class CalibratorFit(BaseModel):
    """
    Fit of the map of the calibrator by :func:`~tolomeo.calibration.antenna_gain`,
    beyond the gain and the beam: the position of the source, the level around it and
    the quality of the fit.

    Attributes
    ----------
    x0, y0 : float
        Position of the source from the centre of the map, along its x and y axes
        (its columns and rows), in arcsec.
    offset : float
        Constant level of the map around the source, in the units of the map.
    dilution : float
        Peak of the source in the map over the peak of a point source of the same
        flux density: below 1 because the disc of the planet and the pixels spread
        the flux. For a uniform disc in a Gaussian beam without halo it is the
        inverse of the source size correction of Baars (1973), :math:`(1 - e^{-x})/x`
        with :math:`x = \\ln 2\\,(\\theta_p/\\theta_b)^2`, times the window of the
        pixels; with a halo it comes from the fitted model. It does not enter the
        gain, which the model already corrects.
    chi2_red : float
        Reduced chi-squared of the fit. It is meaningful for a
        :class:`~tolomeo.mapmaking.BinnedMapResult` and for a
        :class:`~tolomeo.mapmaking.MapResult` with an ``error``; the ``weights`` of a
        :class:`~tolomeo.mapmaking.MapResult` are known up to a constant, which the errors
        of the fit take from it. With an ``error`` they are only made larger, when it is
        above 1.
    n_pixels : int
        Number of pixels in the fit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    x0: float  # in arcsec
    y0: float  # in arcsec
    offset: float
    dilution: float
    chi2_red: float
    n_pixels: int


class AntennaGain(BaseModel):
    """
    Antenna gain: the conversion between an antenna temperature and ``Jy/beam``, and
    how it was measured.

    The gain is the peak temperature that a point source of 1 Jy gives in the map,
    :math:`G = T_A / S`. :func:`~tolomeo.calibration.antenna_gain` and
    :func:`~tolomeo.calibration.planet_gain` measure it on the map of a calibrator.
    The ``to`` methods of :class:`~tolomeo.scan.TimeOrderedData` and
    :class:`~tolomeo.mapmaking.MapResult` store it in their ``gain`` field (a gain given as
    a number has only ``value``), :func:`~tolomeo.io.write_map` writes it in the FITS
    header and :func:`~tolomeo.io.write_gain` in a YAML file.

    Attributes
    ----------
    value : float
        Antenna gain :math:`G = T_A / S`, in ``K/Jy``. Positive.
    stat_error : float, optional
        Statistical error of ``value`` (1 sigma), from the fit, in ``K/Jy``. Defaults
        to ``None``: not known.
    model_error : float, optional
        Error of ``value`` from the model of the calibrator (its brightness
        temperature or its flux density), in ``K/Jy``. It does not include the other
        systematic errors (beam, opacity, pointing). Defaults to ``None``: not known.
    frequency : float or :class:`~tolomeo.instrument.Bandpass`, optional
        Frequency at which the gain and its beam were measured, in GHz, or the band:
        the one given to :func:`~tolomeo.calibration.antenna_gain` or
        :func:`~tolomeo.calibration.planet_gain`. Over a band the gain is the one of
        the flux density averaged over it (see
        :meth:`~tolomeo.instrument.Bandpass.average`). It goes with the gain in its
        YAML file and in the ``"GAIN"`` extension of a map (``FREQ``, the center of a
        band); the ``to`` methods give it to data without a frequency. Defaults to
        ``None``: not known.
    mjd : float, optional
        Modified Julian date of the observation of the calibrator: the ``mjd`` of its
        map, or the time given to :func:`~tolomeo.calibration.planet_gain`. The gain
        of SRT at 90 GHz changes from one session to another, so it tells which
        session the gain belongs to. Defaults to ``None``: not known.
    mean_elevation : float, optional
        Mean elevation of the observation of the calibrator, in degrees, the
        ``mean_elevation`` (``MEANEL``) of its map: the gain changes with the
        elevation, so it tells how far it is from that of a map it is applied to. Not
        the elevation of the map that carries the gain, which is
        :attr:`MapResult.mean_elevation <tolomeo.mapmaking.MapResult.mean_elevation>`.
        Defaults to ``None``: not known.
    beam : Beam, optional
        The beam fitted on the map of the calibrator. With the frequency of the map,
        its solid angle (``beam.area``) converts a flux density per beam to a
        brightness temperature. It goes with the gain in its YAML file and in the FITS
        header of a map (see :func:`~tolomeo.io.write_map`). Defaults to ``None``:
        not known.
    source : Calibrator, optional
        The source the gain was measured on, and the model of its flux density.
        Defaults to ``None``: not known.
    fit : CalibratorFit, optional
        The fit of the map of the calibrator. It goes with the gain in its YAML file,
        not in the FITS header of a map. Defaults to ``None``: not known, as for a
        gain given as a number or read from the FITS header of a map.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float = Field(gt=0)  # in K/Jy
    stat_error: float | None = None  # in K/Jy
    model_error: float | None = None  # in K/Jy
    frequency: float | Bandpass | None = None  # in GHz
    mjd: float | None = None
    mean_elevation: float | None = None  # in deg
    beam: Beam | None = None
    source: Calibrator | None = None
    fit: CalibratorFit | None = None

    def __str__(self) -> str:
        """Summary of the gain, one line per fact; what is not known is left out."""
        lines = []
        source, fit = self.source, self.fit
        if source is not None and source.name is not None:
            when = [] if self.mjd is None else [f"MJD {self.mjd:.4f}"]
            if self.mean_elevation is not None:
                when.append(f"elevation {self.mean_elevation:.1f} deg")
            when = f" ({', '.join(when)})" if when else ""
            lines.append(f"Source: {source.name}{when}")
        gain = f"Gain: {self.value:.4g}"
        if self.stat_error is not None:
            gain += f" +/- {self.stat_error:.2g} (stat)"
        if self.model_error is not None:
            gain += f" +/- {self.model_error:.2g} (model)"
        lines.append(gain + " K/Jy")
        if source is not None and source.flux is not None:
            flux = f"Flux density: {source.flux:.4g}"
            if source.flux_error is not None:
                flux += f" +/- {source.flux_error:.2g}"
            flux += " Jy"
            if source.t_b is not None:
                flux += f" (T_B {source.t_b:.2f} K)"
            if source.diameter is not None:
                flux += f', diameter {source.diameter:.2f}"'
            if fit is not None:
                flux += f", dilution {fit.dilution:.3f}"
            lines.append(flux)
        if self.beam is not None:
            beam = self.beam
            lines.append(
                f'Beam core: FWHM {beam.fwhm_major:.2f}" x {beam.fwhm_minor:.2f}", '
                f"major axis at {beam.angle:.1f} deg from x"
            )
            lines.append(
                f"Halo: height {beam.halo_height:.3g} of the peak, FWHM "
                f'{beam.halo_fwhm:.1f}"'
            )
        if fit is not None:
            lines.append(
                f'Position: ({fit.x0:.2f}", {fit.y0:.2f}") from the centre of the map'
            )
            lines.append(f"Fit: {fit.n_pixels} pixels, reduced chi2 {fit.chi2_red:.3g}")
        return "\n".join(lines)

    def info(self) -> None:
        """Print the summary of the gain, the same text as ``str(gain)``."""
        print(self)


def _as_gain(gain: Any) -> AntennaGain | None:
    """
    The gain to store on the data, from the ``gain`` argument of a ``to`` method.

    Parameters
    ----------
    gain : float, str, Quantity, AntennaGain or None
        ``None`` gives ``None``, and an :class:`AntennaGain` is returned as it is:
        the one of :func:`~tolomeo.calibration.antenna_gain`, of a gain file or of
        other data. Anything else is read by :func:`_to_unit` in ``K/Jy``, without
        errors: a number is in ``K/Jy``, ``"28 mK/Jy"`` is converted.

    Returns
    -------
    AntennaGain or None
        The gain, or ``None`` if ``gain`` is ``None``.

    Raises
    ------
    TypeError
        If ``gain`` is none of the above.
    ValueError
        If the value is not positive, or if a string or a quantity is not in a unit
        of ``K/Jy``.
    """
    if gain is None:
        return None
    if isinstance(gain, AntennaGain):
        return gain

    return AntennaGain(value=_to_unit(gain, u.K / u.Jy))


def _resolve_gain(
    current: AntennaGain | None, gain: Any
) -> tuple[AntennaGain | None, AntennaGain | None]:
    """
    The gain of the data before a conversion, and the one to store after it.

    Parameters
    ----------
    current : AntennaGain or None
        Gain already stored on the data, by an earlier conversion.
    gain : Any
        The ``gain`` argument of the ``to`` method, read by :func:`_as_gain`.
        ``None`` keeps ``current``: a conversion that does not need a gain (``K`` to
        ``mK``, ``Jy/beam`` to ``mJy/beam``) does not change the calibration of the
        data, and the way back to ``K`` uses the gain the data were converted with.

    Returns
    -------
    before : AntennaGain or None
        The gain of the data: ``current``, or the new gain for data without one.
    after : AntennaGain or None
        The gain to store on the converted data: the new gain, or ``current`` if
        ``gain`` is None.

    Warns
    -----
    RuntimeWarning
        If the data already have a gain and ``gain`` has another value: a
        recalibration, as of a gain found wrong (from a wrong opacity, for example).
        The conversion goes back to :math:`T_A^*`, which does not depend on the gain,
        with ``before`` and on with ``after`` (see
        :func:`~tolomeo._lib.units._conversion_factor`), so the data need not be made
        again.
    """
    new = _as_gain(gain)
    after = current if new is None else new
    before = after if current is None else current

    if (current is not None and new is not None) and not isclose(
        new.value, current.value
    ):
        _warn(
            f"The data were converted with a gain of {current.value:.6g} K/Jy, not "
            f"{new.value:.6g} K/Jy: they go back to K with the first and on with the "
            "second, which they keep.",
            RuntimeWarning,
        )

    return before, after


def _resolve_frequency(
    current: float | Bandpass | None, gain: AntennaGain | None
) -> float | Bandpass | None:
    """
    Frequency of a conversion, and the one to store on the converted data.

    A gain is used at the frequency it was measured at, so the frequency of the data
    and that of their gain are the same: data without a frequency take the one of
    the gain, and a map in :math:`T_A^*` can be converted to a brightness
    temperature with the gain alone. A frequency and a band, or two bands, are
    compared by their centres (:func:`~tolomeo.instrument._bandpass._as_frequency`):
    two bands cannot be compared with ``==``, whose arrays would give an array.

    Parameters
    ----------
    current : float, :class:`~tolomeo.instrument.Bandpass` or None
        Frequency of the data, in GHz, or their band; None if not known.
    gain : AntennaGain or None
        The gain of the conversion, the ``after`` of :func:`_resolve_gain`.

    Returns
    -------
    float, :class:`~tolomeo.instrument.Bandpass` or None
        ``current`` if known, else the ``frequency`` of ``gain``, else None.

    Warns
    -----
    RuntimeWarning
        If both are known and their centres differ: the gain was measured in another
        band, and its value is not the one of the band of the data. The data keep
        their frequency.
    """
    other = None if gain is None else gain.frequency
    if current is None:
        return other
    if other is not None:
        current_ghz, other_ghz = _as_frequency(current), _as_frequency(other)
        if not isclose(current_ghz, other_ghz):
            _warn(
                f"The data are at {current_ghz:g} GHz, but the gain was measured at "
                f"{other_ghz:g} GHz: the gain of another band is used, and the data "
                "keep their frequency.",
                RuntimeWarning,
            )
    return current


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
    sky_map : :class:`~tolomeo.mapmaking.MapResult` or :class:`~tolomeo.mapmaking.BinnedMapResult`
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
    ``center`` (the centre of that pixel) in arcsec from the centre of the map. For a
    :class:`~tolomeo.mapmaking.MapResult` ``sigma`` is its ``error``, if there is one;
    else it comes from the ``weights``, or from the hits, up to a constant.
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
        from ..mapmaking import BinnedMapResult

        if isinstance(sky_map, BinnedMapResult):
            # the noise of one sample: the median of the std of the pixels, which near a
            # bright source also holds the change of the signal across the pixel
            sigma = np.nanmedian(sky_map.std[rows, cols]) / np.sqrt(hits)
        elif sky_map.error is not None:
            sigma = sky_map.error[rows, cols]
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
    frequency: float | str | u.Quantity | Bandpass | None = None,
    spectral_index: float | None = None,
) -> AntennaGain:
    r"""
    Gain of the antenna from the map of a source of known flux density.

    The map, calibrated in temperature (for a planet, made from
    :meth:`~tolomeo.scan.Scan.make_comoving`, best with the ``"azel"`` frame where the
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

    Over a band (``frequency`` a :class:`~tolomeo.instrument.Bandpass`) the map is the
    average over it of the signal of the source. With ``spectral_index``
    :math:`\alpha` the given ``flux`` is the one at the center :math:`\nu_c` of the
    band, and the gain is divided by its average,

    .. math::

        \langle S \rangle = S(\nu_c)\, C(\alpha), \qquad
        C(\alpha) = \left\langle \left(\frac{\nu}{\nu_c}\right)^\alpha
        \right\rangle,

    the color correction of a compact source
    (:meth:`~tolomeo.instrument.Bandpass.color_correction`); ``flux_error`` is scaled
    by the same :math:`C`. Without it ``flux`` is taken as the average over the band
    already.

    The halo is told from the level only if it falls within the square of the fit:
    its FWHM stays below the distance from the edge of the source to the edge of the
    square, :math:`R - D/2`, taking ``fwhm`` for the core, and above 1.5 times that
    of the core, closer to which the two Gaussians are one.

    Parameters
    ----------
    sky_map : :class:`~tolomeo.mapmaking.MapResult` or :class:`~tolomeo.mapmaking.BinnedMapResult`
        Map of the source, in a temperature; a :class:`~tolomeo.mapmaking.BinnedMapResult`
        has no unit and is taken to be in K.
    flux : float
        Flux density of the source, in Jy: :func:`planet_flux` for a planet, a
        measure of the same days for a variable source like 3C84.
    flux_error : float or None, optional
        Error of ``flux``, in Jy. Its relative value is that of the gain,
        :math:`\sigma_G = G\,\sigma_S / S`: the ``model_error`` of the result.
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
    frequency : float, str, :class:`~astropy.units.Quantity`, :class:`~tolomeo.instrument.Bandpass` or None, optional
        Frequency of the observation, or the band. A number is in GHz. It is stored in
        the result, a band as it is, for the conversion of a map to a brightness or a
        CMB temperature. Defaults to ``None``.
    spectral_index : float or None, optional
        Spectral index :math:`\alpha` of the flux density of the source, with a band
        only: ``flux`` is then the one at the center of the band, and the gain uses
        its average over it (see above). Defaults to ``None``: ``flux`` is the
        average over the band, or the flux density at the single ``frequency``.

    Returns
    -------
    AntennaGain
        The gain in K/Jy and its errors, the fitted beam (core and halo), the source
        (its name, the one of the map, its flux density and diameter), and the
        position of the source and the quality of the fit.

    Raises
    ------
    ValueError
        If the map is not in a temperature, if ``flux`` is not positive or
        ``flux_error`` is negative, if ``spectral_index`` is given without a band as
        ``frequency``, if the map has no data, if the source is too close
        to the edge of the map, if the map has no source above its median, if the square
        of the fit has no room for a halo, if the fit fails, if the fitted amplitude is
        0, if a fitted FWHM of the core is at its limit, or if the fit finds a halo (its
        height above three times its error) with its FWHM at a limit.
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

    if spectral_index is not None and not isinstance(frequency, Bandpass):
        raise ValueError(
            "`spectral_index` needs a band as `frequency`: at a single frequency the "
            "flux density is the one at that frequency, with nothing to average."
        )

    if spectral_index is not None:
        correction = frequency.color_correction(spectral_index)
        flux *= correction
        if flux_error is not None:
            flux_error *= correction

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
    # at its lower bound: no source, and no gain (it must be positive)
    if amplitude <= 0:
        raise ValueError(
            "The fitted amplitude is 0: the fit sees no source. Is the source in the "
            "map, and is `fwhm` right?"
        )

    # the errors from the inverse of J^T J, scaled by the reduced chi2: right also
    # when the noise is known up to a constant. pinv: for a round beam the angle is
    # not determined
    chi2_red = float(np.sum(fit.fun**2) / (n_pixels - len(fit.x)))
    scale = chi2_red
    if getattr(sky_map, "error", None) is not None:
        # the noise is known, not only up to a constant: a chi2 below 1 is no reason for
        # smaller errors (the rule of the scale factor of the Particle Data Group)
        scale = max(1.0, chi2_red)
    covariance = np.linalg.pinv(fit.jac.T @ fit.jac) * scale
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

    value = float(amplitude * to_kelvin / flux)
    model_error = None if flux_error is None else value * flux_error / flux

    beam = Beam(
        fwhm_major=float(fwhm_x),
        fwhm_minor=float(fwhm_y),
        angle=float(angle),
        halo_height=float(eta),
        halo_fwhm=float(rho * np.sqrt(fwhm_x * fwhm_y)),
    )
    source = Calibrator(
        name=getattr(sky_map, "source_name", None),
        flux=float(flux),
        flux_error=None if flux_error is None else float(flux_error),
        diameter=float(diameter),
        spectral_index=spectral_index,
    )
    quality = CalibratorFit(
        x0=float(x0 + origin[0]),
        y0=float(y0 + origin[1]),
        offset=float(offset),
        dilution=dilution,
        chi2_red=chi2_red,
        n_pixels=n_pixels,
    )

    if frequency is not None and not isinstance(frequency, Bandpass):
        frequency = _to_unit(frequency, u.GHz)

    return AntennaGain(
        value=value,
        stat_error=float(errors[0] * to_kelvin / flux),
        model_error=model_error,
        frequency=frequency,
        mjd=getattr(sky_map, "mjd", None),
        mean_elevation=getattr(sky_map, "mean_elevation", None),
        beam=beam,
        source=source,
        fit=quality,
    )
