"""
Calibration of the TOD: from the units of the instrument to a temperature.

The responsivity of every detector comes from a calibration (for now the skydips,
:func:`skydip_responsivity`); :func:`antenna_temperature` divides the cleaned TOD by it. The gain
of the antenna, which turns a temperature into a flux density, comes from the map of a
planet (:func:`planet_gain`) or of a source of known flux density
(:func:`antenna_gain`); the conversions between a temperature and ``Jy/beam`` store it
on the data as a :class:`GainInfo`.
"""

from .._lib.gain import BeamInfo, GainInfo
from ._calibrate import antenna_temperature
from ._planetary import (
    AntennaGain,
    antenna_gain,
    brightness_temperature,
    planet_flux,
    planet_gain,
)
from ._skydip import skydip_responsivity

__all__ = [
    "AntennaGain",
    "BeamInfo",
    "GainInfo",
    "antenna_gain",
    "antenna_temperature",
    "brightness_temperature",
    "planet_flux",
    "planet_gain",
    "skydip_responsivity",
]
