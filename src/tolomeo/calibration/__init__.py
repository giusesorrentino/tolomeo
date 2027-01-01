"""
Calibration of the TOD: from the units of the instrument to a temperature.

The responsivity of every detector comes from a calibration (for now the skydips,
:func:`skydip_responsivity`); :func:`antenna_temperature` divides the cleaned TOD by it.
:func:`equalize_gains` removes the differences that are left between the detectors, for
the destriper. The gain of the antenna, which turns a temperature into a flux density,
comes from the map of a planet (:func:`planet_gain`) or of a source of known flux density
(:func:`antenna_gain`), or directly from the TOD, without a map
(:func:`fit_planet`, :func:`fit_source`); the conversions between a temperature and ``Jy/beam`` store it on
the data as an :class:`AntennaGain`.
"""

from ._calibrate import antenna_temperature, equalize_gains
from ._gain import AntennaGain, Beam, Calibrator, CalibratorFit, antenna_gain
from ._planetary import brightness_temperature, planet_flux, planet_gain
from ._skydip import Responsivity, Skydip, skydip_responsivity
from ._source_fit import SourceFit, fit_planet, fit_source

__all__ = [
    "AntennaGain",
    "Beam",
    "Calibrator",
    "CalibratorFit",
    "Responsivity",
    "Skydip",
    "SourceFit",
    "antenna_gain",
    "antenna_temperature",
    "brightness_temperature",
    "equalize_gains",
    "fit_planet",
    "fit_source",
    "planet_flux",
    "planet_gain",
    "skydip_responsivity",
]
