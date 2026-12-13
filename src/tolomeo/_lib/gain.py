"""The antenna gain stored on the data by a conversion between K and Jy/beam."""

from math import isclose
from typing import Any

import astropy.units as u
from pydantic import BaseModel, ConfigDict, Field

from .units import _to_unit


class BeamInfo(BaseModel):
    """
    Beam an antenna gain was measured with: an elliptical Gaussian core and a round
    Gaussian halo with the same centre.

    It is the beam fitted on the map of the calibrator by
    :func:`~tolomeo.calibration.antenna_gain`, and its solid angle is the
    ``beam_area`` of :class:`GainInfo`.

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
        axis, in radians, between :math:`-\\pi/2` and :math:`\\pi/2`: the ``angle`` of
        :class:`~tolomeo.calibration.AntennaGain`, and the convention of the ``beam``
        of :func:`~tolomeo.plotting.plot_map`. Not determined for a round core.
        Defaults to ``0``.
    halo_height : float
        Height of the halo over the peak of the beam, between 0 and 1; 0 for a beam
        without halo. Not the fraction of the power in the halo (see
        :attr:`AntennaGain.beam_area <tolomeo.calibration.AntennaGain.beam_area>`).
        Defaults to ``0``.
    halo_fwhm : float
        FWHM of the halo, in arcsec. Not determined when ``halo_height`` is 0.
        Defaults to ``0``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    fwhm_major: float = Field(gt=0)  # in arcsec
    fwhm_minor: float = Field(gt=0)  # in arcsec
    angle: float = 0.0  # in rad
    halo_height: float = Field(default=0.0, ge=0, le=1)
    halo_fwhm: float = Field(default=0.0, ge=0)  # in arcsec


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
        Frequency at which the gain and ``beam_area`` were measured, in GHz: the
        ``frequency`` of :class:`~tolomeo.calibration.AntennaGain`. It goes with the
        gain in its YAML file, but not in the FITS header of a map, which is at the
        frequency of the gain: the ``to`` methods give it to data without a
        frequency. Defaults to ``None``: not known.
    beam_area : float, optional
        Solid angle of the beam the gain was measured with, core and halo, in square
        arcsec: the ``beam_area`` of :class:`~tolomeo.calibration.AntennaGain`. With
        the frequency of the map it converts a flux density per beam to a brightness
        temperature. Defaults to ``None``: not known.
    beam : BeamInfo, optional
        The beam the gain was measured with, whose solid angle is ``beam_area``. It
        goes with the gain in its YAML file, but not in the FITS header of a map: a
        map read by :func:`~tolomeo.io.read_map` has none. Defaults to ``None``: not
        known.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float = Field(gt=0)  # in K/Jy
    stat_error: float | None = None  # in K/Jy
    model_error: float | None = None  # in K/Jy
    calibrator: str | None = None
    mjd: float | None = None
    mean_elevation: float | None = None  # in deg
    frequency: float | None = None  # in GHz
    beam_area: float | None = None  # in arcsec2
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
        frequency, its beam and the solid angle of it, its calibrator and the time and
        elevation of its observation (``gain``, ``gain_error``, ``gain_model_error``,
        ``frequency``, ``fwhm_major``, ``fwhm_minor``, ``angle``, ``halo_height``,
        ``halo_fwhm``, ``beam_area``, ``source_name``, ``mjd`` and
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
        beam_area = gain.beam_area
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
            beam_area=beam_area,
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
