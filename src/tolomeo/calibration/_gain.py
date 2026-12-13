"""The antenna gain stored on the data by a conversion between K and Jy/beam."""

from math import exp, isclose, log, pi
from typing import Any, Self

import astropy.units as u
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.optimize import brentq

from .._lib.units import _FWHM2SIGMA, _to_unit


class BeamInfo(BaseModel):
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
        calibrator and the pixels: the ``fwhm_major`` of
        :class:`~tolomeo.calibration.AntennaGain`. Positive.
    fwhm_minor : float
        FWHM of the core along its minor axis, in arcsec, as ``fwhm_major``: the
        ``fwhm_minor`` of :class:`~tolomeo.calibration.AntennaGain`. Positive.
    angle : float
        Angle of the major axis of the core from the x axis of the map towards the y
        axis, in degrees, between -90 (included) and 90 (excluded): the ``angle`` of
        :class:`~tolomeo.calibration.AntennaGain`, and the convention of the ``beam``
        of :func:`~tolomeo.plotting.plot_map`. It is measured on the axes of the map
        of the calibrator. Not determined for a round core.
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


class GainInfo(BaseModel):
    """
    Antenna gain of a conversion between an antenna temperature and ``Jy/beam``.

    The ``to`` methods of :class:`~tolomeo.tod.TimeOrderedData` and
    :class:`~tolomeo.map.MapResult` store it in their ``gain`` field, and
    :func:`~tolomeo.io.write_map` writes it in the FITS header.

    Attributes
    ----------
    value : float
        Antenna gain :math:`G = T_A / S`, in ``K/Jy``. Positive.
    stat_error : float, optional
        Statistical error of ``value`` (1 sigma), absolute, in ``K/Jy``: the
        ``gain_error`` of :class:`~tolomeo.calibration.AntennaGain`. Defaults to
        ``None``: not known.
    model_error : float, optional
        Error of ``value`` from the model of the calibrator (its brightness
        temperature or its flux density), absolute, in ``K/Jy``: the
        ``gain_model_error`` of :class:`~tolomeo.calibration.AntennaGain`. It does not
        include the other systematic errors (beam, opacity, pointing). Defaults to
        ``None``: not known.
    calibrator : str, optional
        Name of the source the gain was measured on. Defaults to ``None``: not known.
    mjd : float, optional
        Modified Julian date of the observation of the calibrator: the gain of SRT at
        90 GHz changes from one session to another, so it tells which session the
        gain belongs to. The ``mjd`` of :class:`~tolomeo.calibration.AntennaGain`.
        Defaults to ``None``: not known.
    mean_elevation : float, optional
        Mean elevation of the observation of the calibrator, in degrees: the gain
        changes with the elevation, so it tells how far it is from that of a map it
        is applied to. The ``mean_elevation`` of
        :class:`~tolomeo.calibration.AntennaGain`, the ``MEANEL`` of the map of the
        calibrator. Not the elevation of the map that carries the gain, which is
        :attr:`MapResult.mean_elevation <tolomeo.map.MapResult.mean_elevation>`.
        Defaults to ``None``: not known.
    frequency : float, optional
        Frequency at which the gain and its beam were measured, in GHz: the
        ``frequency`` of :class:`~tolomeo.calibration.AntennaGain`. It goes with the
        gain in its YAML file, but not in the FITS header of a map, which is at the
        frequency of the gain: the ``to`` methods give it to data without a
        frequency. Defaults to ``None``: not known.
    beam : BeamInfo, optional
        The beam the gain was measured with. With the frequency of the map, its solid
        angle (``beam.area``) converts a flux density per beam to a brightness
        temperature. It goes with the gain in its YAML file and in the FITS header of
        a map (see :func:`~tolomeo.io.write_map`). Defaults to ``None``: not known.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float = Field(gt=0)  # in K/Jy
    stat_error: float | None = None  # in K/Jy
    model_error: float | None = None  # in K/Jy
    calibrator: str | None = None
    mjd: float | None = None
    mean_elevation: float | None = None  # in deg
    frequency: float | None = None  # in GHz
    beam: BeamInfo | None = None


def _gain_info(gain: Any) -> GainInfo | None:
    """
    The gain to store on the data, from the ``gain`` argument of a ``to`` method.

    Parameters
    ----------
    gain : float, str, Quantity, GainInfo, AntennaGain or None
        ``None`` gives ``None``, and a :class:`GainInfo` is returned as it is. An
        object with a ``gain`` attribute, as
        :class:`~tolomeo.calibration.AntennaGain`, gives its value, its errors, the
        frequency, its beam, its calibrator and the time and elevation of its
        observation (``gain``, ``gain_error``, ``gain_model_error``, ``frequency``,
        ``fwhm_major``, ``fwhm_minor``, ``angle``, ``halo_height``, ``halo_fwhm``,
        ``source_name``, ``mjd`` and
        ``mean_elevation``). Anything else is read by :func:`_to_unit` in ``K/Jy``,
        without errors: a number is in ``K/Jy``, ``"28 mK/Jy"`` is converted.

    Returns
    -------
    GainInfo or None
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
    if isinstance(gain, GainInfo):
        return gain
    if hasattr(gain, "gain"):
        value = gain.gain
        stat_error = gain.gain_error
        model_error = gain.gain_model_error
        frequency = gain.frequency
        calibrator = gain.source_name
        mjd = gain.mjd
        mean_elevation = gain.mean_elevation

        beam = BeamInfo(
            fwhm_major=gain.fwhm_major,
            fwhm_minor=gain.fwhm_minor,
            angle=gain.angle,
            halo_height=gain.halo_height,
            halo_fwhm=gain.halo_fwhm,
        )

        return GainInfo(
            value=value,
            stat_error=stat_error,
            model_error=model_error,
            frequency=frequency,
            calibrator=calibrator,
            mjd=mjd,
            mean_elevation=mean_elevation,
            beam=beam,
        )

    return GainInfo(value=_to_unit(gain, u.K / u.Jy))


def _resolve_gain(
    current: GainInfo | None, gain: Any
) -> tuple[GainInfo | None, float | None]:
    """
    The gain of a conversion, and the one to store on the converted data.

    Parameters
    ----------
    current : GainInfo or None
        Gain already stored on the data, by an earlier conversion.
    gain : Any
        The ``gain`` argument of the ``to`` method, read by :func:`_gain_info`.
        ``None`` keeps ``current``: a conversion that does not need a gain (``K`` to
        ``mK``, ``Jy/beam`` to ``mJy/beam``) does not change the calibration of the
        data, and the way back to ``K`` uses the gain the data were converted with.

    Returns
    -------
    gain_info : GainInfo or None
        The gain to store on the converted data.
    value : float or None
        ``gain_info.value``, in ``K/Jy``, for :func:`_conversion_factor`; ``None`` if
        no gain is known.

    Raises
    ------
    ValueError
        If the data already have a gain and ``gain`` has another value: going back to
        ``K`` with another gain would give temperatures wrong by the ratio of the two.
    """
    gain_info = current if gain is None else _gain_info(gain)

    if (current is not None and gain_info is not None) and not isclose(
        gain_info.value, current.value
    ):
        raise ValueError(
            f"The data were converted with a gain of {current.value:.6g} K/Jy, not "
            f"{gain_info.value:.6g} K/Jy: convert them with the same gain. A map "
            "smoothed after the conversion still stores the gain at its original "
            "resolution: remove it with `model_copy(update={'gain': None})` first."
        )

    value = gain_info.value if gain_info is not None else None

    return gain_info, value


def _resolve_frequency(current: float | None, gain: GainInfo | None) -> float | None:
    """
    Frequency of a conversion, and the one to store on the converted data.

    A gain is used only at the frequency it was measured at, so the frequency of the
    data and that of their gain are the same: data without a frequency take the one
    of the gain, and a map in :math:`T_A^*` can be converted to a brightness
    temperature with the gain alone.

    Parameters
    ----------
    current : float or None
        Frequency of the data, in GHz; None if not known.
    gain : GainInfo or None
        The gain of the conversion, from :func:`_resolve_gain`.

    Returns
    -------
    float or None
        ``current`` if known, else the ``frequency`` of ``gain``, else None.

    Raises
    ------
    ValueError
        If both are known and differ: the gain was measured in another band.
    """
    other = None if gain is None else gain.frequency
    if current is None:
        return other
    if other is not None and not isclose(current, other):
        raise ValueError(
            f"The data are at {current:g} GHz, but the gain was measured at {other:g} "
            "GHz: use a gain of the same band."
        )
    return current
