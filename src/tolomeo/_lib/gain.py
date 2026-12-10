"""The antenna gain stored on the data by a conversion between K and Jy/beam."""

from math import isclose
from typing import Any

import astropy.units as u
from pydantic import BaseModel, ConfigDict, Field

from .units import _to_unit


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
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float = Field(gt=0)
    stat_error: float | None = None
    model_error: float | None = None
    calibrator: str | None = None
    mjd: float | None = None
    mean_elevation: float | None = None


def _gain_info(gain: Any) -> GainInfo | None:
    """
    The gain to store on the data, from the ``gain`` argument of a ``to`` method.

    Parameters
    ----------
    gain : float, str, Quantity, GainInfo, AntennaGain or None
        ``None`` gives ``None``, and a :class:`GainInfo` is returned as it is. An
        object with a ``gain`` attribute, as
        :class:`~tolomeo.calibration.AntennaGain`, gives its value, its errors, its
        calibrator and the time and elevation of its observation (``gain``,
        ``gain_error``, ``gain_model_error``, ``source_name``, ``mjd`` and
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
        calibrator = gain.source_name
        mjd = gain.mjd
        mean_elevation = gain.mean_elevation

        return GainInfo(
            value=value,
            stat_error=stat_error,
            model_error=model_error,
            calibrator=calibrator,
            mjd=mjd,
            mean_elevation=mean_elevation,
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
