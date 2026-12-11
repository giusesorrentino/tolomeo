"""
Physical quantities given with or without a unit, in Python and in YAML files.

A parameter that has a physical dimension (a pixel size, a cutoff frequency, ...) keeps
one **implicit unit**, written in its docstring, and its name carries no unit. It accepts:

- a number: it is already in the implicit unit (``4`` for a pixel size means 4 arcsec);
- a string with a number and a unit (``"4 arcmin"``, the space is optional): it is read
  by :class:`~astropy.units.Quantity` and converted to the implicit unit; a string with
  the number alone (``"4"``) is in the implicit unit;
- an :class:`~astropy.units.Quantity` (``4 * u.arcmin``): converted the same way.

The fields of the pydantic models are annotated with the aliases below, so the conversion
happens when the model is built and the attribute is always a plain ``float`` in the
implicit unit. A function that is not a model calls :func:`_to_unit`.
"""

from __future__ import annotations

import math
import numbers
from typing import TYPE_CHECKING, Annotated, Any

import astropy.units as u
from pydantic import BeforeValidator
from scipy.constants import c, h, k

from .._typing import TemperatureType

# GainInfo imports this module: here it is only an annotation
if TYPE_CHECKING:
    from .gain import GainInfo

# conversion factors between the units used across the package, defined only here.
# Multiply by one to go to the unit on its left, divide to come back: the time of a
# TOD is a MJD, in days, so seconds = days * _SECONDS_PER_DAY
_SECONDS_PER_DAY = 86400.0
_ARCSEC_PER_DEG = 3600.0
_ARCMIN_PER_RAD = 180 * 60 / math.pi
_ARCSEC_PER_RAD = 180 * 3600 / math.pi

# temperature of the CMB, in K (Fixsen 2009, ApJ 707, 916)
_T_CMB = 2.72548


def _to_unit(value: Any, unit: u.UnitBase) -> float:
    """
    Value of a quantity in a given unit, as a float.

    Parameters
    ----------
    value : float, str or :class:`~astropy.units.Quantity`
        A number is returned as it is, because it is already in ``unit``. A string is
        read by :class:`~astropy.units.Quantity`: a number and a unit (``"4 arcmin"``,
        also ``"4arcmin"``) is converted to ``unit``; a number alone (``"4"``) is in
        ``unit``. A scalar quantity is converted to ``unit``.
    unit : :class:`~astropy.units.UnitBase`
        The implicit unit of the parameter, and the unit of the result.

    Returns
    -------
    float
        ``value`` expressed in ``unit``.

    Raises
    ------
    ValueError
        If the string does not start with a number, if the unit is unknown to
        astropy, if the quantity is not a scalar, or if its unit cannot be converted
        to ``unit`` (for example ``"3 Hz"`` for an angle).
    TypeError
        If ``value`` is not a number, a string or a quantity.
    """
    if isinstance(value, u.Quantity):
        quantity = value
    elif isinstance(value, str):
        try:
            quantity = u.Quantity(value)
        except TypeError:  # astropy: the string does not start with a number
            raise ValueError(
                f"{value!r} is not a number, nor a number with a unit (for example "
                f"'4 {unit}')."
            ) from None
        except ValueError as error:  # astropy: the unit does not parse
            raise ValueError(f"{value!r}: {error}") from None
        # a number alone is in the implicit unit
        if quantity.unit == u.dimensionless_unscaled:
            return float(quantity.value)
    elif isinstance(value, numbers.Real):
        return float(value)
    else:
        raise TypeError(
            f"expected a number, a string such as '4 {unit}' or an astropy Quantity, "
            f"got {type(value).__name__}."
        )

    if not quantity.isscalar:
        raise ValueError(f"expected a scalar quantity, got shape {quantity.shape}.")

    try:
        return float(quantity.to_value(unit))
    except u.UnitsError:
        raise ValueError(f"{value!r} cannot be converted to {unit}.") from None


def _is_temperature(unit: str | None) -> bool:
    """
    Whether ``unit``, a FITS unit string, is a temperature (``"K"``, ``"mK"``, ...).

    None and a string that astropy cannot read are not: for a TOD they mean not
    calibrated.
    """
    if unit is None:
        return False
    try:
        return u.Unit(unit, format="fits").physical_type == "temperature"
    except ValueError:
        return False


def _is_flux_per_beam(unit: str | None) -> bool:
    """
    Whether ``unit``, a FITS unit string, is a flux density per beam (``"Jy/beam"``,
    ``"mJy/beam"``, ``"Jy beam-1"``, ...).

    A flux density without the beam (``"Jy"``) is not, because a map in Jy/beam is
    converted to a temperature with the antenna gain and one in Jy is not. None and a
    string that astropy cannot read are not either, as in :func:`_is_temperature`.

    Parameters
    ----------
    unit : str or None
        A unit in the FITS syntax.

    Returns
    -------
    bool
        True if ``unit`` converts to ``Jy/beam``.
    """
    if unit is None:
        return False
    try:
        return u.Unit(unit, format="fits").is_equivalent(u.Jy / u.beam)
    except ValueError:
        return False


def _target_temperature_type(
    target: str | u.UnitBase,
    requested: TemperatureType | None,
    current: TemperatureType | None,
) -> TemperatureType | None:
    """
    Temperature scale of data converted to ``target``.

    The common part of the ``to`` methods, which store it in the converted data: it
    says which temperature a ``"K"`` is, since the unit alone does not.

    Parameters
    ----------
    target : str or :class:`~astropy.units.UnitBase`
        The new unit. A string is read as a FITS unit string.
    requested : {"antenna", "brightness", "cmb"} or None
        The scale asked for, the ``temperature_type`` of the ``to`` method. None:
        the scale the data already have.
    current : {"antenna", "brightness", "cmb"} or None
        The scale of the data before the conversion; None when they are not a
        temperature (a flux density per beam, the phase of the KIDs).

    Returns
    -------
    {"antenna", "brightness", "cmb"} or None
        None if ``target`` is not a temperature. Otherwise ``requested`` if given,
        else ``current``, else ``"antenna"``: data that were not a temperature
        (``Jy/beam``) come back to :math:`T_A^*`, the scale of the calibration on
        the skydips.

    Raises
    ------
    ValueError
        If ``requested`` is given and ``target`` is not a temperature.
    """
    if not _is_temperature(target):
        if requested is not None:
            raise ValueError(
                f"`temperature_type` {requested!r} is the scale of a temperature, but "
                f"the new unit is {str(target)!r}: leave it None, or convert to a "
                "temperature (as 'K')."
            )
        return None
    if requested is not None:
        return requested
    if current is not None:
        return current
    return "antenna"


def _per_beam_factor(
    temperature_type: TemperatureType,
    *,
    gain: GainInfo | None,
    frequency: float | None,
) -> float:
    r"""
    Flux density per beam of 1 K on the temperature scale ``temperature_type``.

    The conversions between two temperature scales, or between a temperature and a
    flux density per beam, go through ``Jy/beam``: from a scale to ``Jy/beam``
    multiply by this factor, from ``Jy/beam`` to a scale divide by it.

    * ``"antenna"``, :math:`T_A^*`: :math:`1/G`, with :math:`G = T_A^* / S` the
      antenna gain in ``K/Jy``.
    * ``"brightness"``, the Rayleigh-Jeans brightness temperature :math:`T_b` of a
      source that fills the beam:

      .. math::

          \frac{S}{T_b} = \frac{2 k \nu^2\,\Omega_B}{c^2},

      with :math:`\nu` the frequency and :math:`\Omega_B` the solid angle of the
      beam (``gain.beam_area``).
    * ``"cmb"``, the thermodynamic temperature of the CMB,
      :math:`\Delta T_\mathrm{CMB}`: the derivative of the Planck function at
      :math:`T_0` (``_T_CMB``) over the beam,

      .. math::

          \frac{S}{\Delta T_\mathrm{CMB}}
          = \frac{\partial B_\nu}{\partial T}\bigg|_{T_0}\Omega_B
          = \frac{2 k \nu^2\,\Omega_B}{c^2}\,\frac{x^2 e^x}{(e^x - 1)^2},
          \qquad x = \frac{h\nu}{k T_0},

      the brightness temperature times :math:`x^2 e^x / (e^x - 1)^2`, 0.815 at 90 GHz
      (Planck Collaboration IX 2014, eq. 8). It is monochromatic: over a wide band
      the conversion depends on the bandpass.

    Parameters
    ----------
    temperature_type : {"antenna", "brightness", "cmb"}
        The temperature scale.
    gain : GainInfo or None
        The antenna gain: its ``value`` for ``"antenna"``, its ``beam_area`` for
        ``"brightness"`` and ``"cmb"``.
    frequency : float or None
        Frequency of the data, in GHz, for ``"brightness"`` and ``"cmb"``.

    Returns
    -------
    float
        The factor, in ``Jy/beam`` per K.

    Raises
    ------
    ValueError
        If what the scale needs is missing: ``gain`` for ``"antenna"``; ``gain``
        with its ``beam_area``, and ``frequency``, for ``"brightness"`` and
        ``"cmb"``.
    """
    if temperature_type == "antenna":
        if gain is None:
            raise ValueError(
                "Converting between antenna temperature and flux density per beam "
                "requires the antenna `gain` (in K/Jy)."
            )
        return 1 / gain.value
    else:
        if gain is None or gain.beam_area is None:
            raise ValueError(
                f"Converting to or from the {temperature_type!r} temperature "
                "requires the solid angle of the beam: a `gain` with `beam_area`, as "
                "the one of antenna_gain or planet_gain."
            )
        if frequency is None:
            raise ValueError(
                f"Converting to or from the {temperature_type!r} temperature "
                "requires the frequency of the data (in GHz): the `frequency` of the "
                "data or of their `gain`."
            )
        frequency *= 1e9  # in Hz
        beam_area = gain.beam_area / _ARCSEC_PER_RAD**2  # in sr
        factor = 2 * k * frequency**2 * beam_area / c**2 / 1e-26

        if temperature_type == "brightness":
            return factor
        else:
            x = h * frequency / (k * _T_CMB)
            factor2 = x**2 * math.exp(x) / (math.exp(x) - 1) ** 2
            return factor * factor2


def _conversion_factor(
    unit: str | None,
    target: str | u.UnitBase,
    *,
    gain: GainInfo | None = None,
    temperature_type: TemperatureType | None = None,
    target_type: TemperatureType | None = None,
    frequency: float | None = None,
) -> tuple[float, str]:
    r"""
    Factor from ``unit`` to ``target``, and ``target`` as a FITS unit string.

    The common part of the ``to`` methods (:meth:`tolomeo.map.MapResult.to`,
    :meth:`tolomeo.tod.TimeOrderedData.to`), which multiply their data by the factor.
    A temperature is on a scale (``temperature_type``): :math:`T_A^*`, the brightness
    temperature or the temperature of the CMB.

    * Within one scale, between two flux densities per beam and between two angles,
      only the prefix changes (``K`` to ``mK``): the factor is the one of astropy,
      and ``gain`` is not used.
    * Between a temperature and a flux density per beam, or between two scales, the
      conversion goes through ``Jy/beam``:

      .. math::

          f = [u \to \mathrm{K}]\,\frac{F(s)}{F(s')}\,[\mathrm{K} \to u'],

      with :math:`u` and :math:`u'` the two units, :math:`s` and :math:`s'` their
      scales, :math:`F(s)` the flux density per beam of 1 K on the scale :math:`s`
      (:func:`_per_beam_factor`) and the brackets the factors of the prefixes
      alone. From a flux density per beam the first two factors are
      :math:`[u \to \mathrm{Jy/beam}]`, to one the last two are
      :math:`[\mathrm{Jy/beam} \to u']`.

    Parameters
    ----------
    unit : str or None
        Unit of the data, a FITS unit string; None if it is not known.
    target : str or :class:`~astropy.units.UnitBase`
        The new unit. A string is read as a FITS unit string.
    gain : GainInfo or None, optional
        The antenna gain, for :func:`_per_beam_factor`: required when the conversion
        goes through ``Jy/beam``. Defaults to ``None``.
    temperature_type : {"antenna", "brightness", "cmb"} or None, optional
        Scale of ``unit`` when it is a temperature. None is ``"antenna"``, the
        :math:`T_A^*` of the calibration on the skydips. Defaults to ``None``.
    target_type : {"antenna", "brightness", "cmb"} or None, optional
        Scale of ``target`` when it is a temperature. None is the scale of ``unit``.
        Defaults to ``None``.
    frequency : float or None, optional
        Frequency of the data, in GHz, for the brightness temperature. Defaults to
        ``None``.

    Returns
    -------
    factor : float
        The value in ``target`` of one ``unit``.
    target : str
        ``target`` in the FITS syntax (``"Jy beam-1"`` for ``"Jy/beam"``).

    Raises
    ------
    ValueError
        If ``unit`` is None, if a unit is not a FITS unit, if ``unit`` is an angle
        (the phase of the KIDs) and ``target`` is not, if the two units cannot be
        converted into each other, or if the conversion goes through ``Jy/beam``
        without what its scales need (see :func:`_per_beam_factor`).
    """
    if unit is None:
        raise ValueError("The unit is not known (None): it cannot be converted.")
    source = u.Unit(unit, format="fits")
    new = u.Unit(target, format="fits")

    # a phase is not a temperature: the responsivity of each detector converts it
    if source.is_equivalent(u.rad) and not new.is_equivalent(u.rad):
        raise ValueError(
            f"The unit is {unit!r}, the phase of the KIDs: "
            "tolomeo.calibration.antenna_temperature converts a TOD to a temperature."
        )

    # a temperature without a scale is T_A*, the scale of the calibration on the
    # skydips; a target without a scale keeps the one of the data
    temperature_type = temperature_type or "antenna"
    target_type = target_type or temperature_type

    # the scales enter only between a temperature and a flux density per beam, or
    # between two scales: "K" to "Jy" (without /beam) is still refused by astropy,
    # while "K" to "mK" and "Jy/beam" to "mJy/beam" only change the prefix
    per_beam = u.Jy / u.beam
    source_is_temperature = source.is_equivalent(u.K)
    new_is_temperature = new.is_equivalent(u.K)
    through_per_beam = (
        (source_is_temperature and new.is_equivalent(per_beam))
        or (source.is_equivalent(per_beam) and new_is_temperature)
        or (
            source_is_temperature
            and new_is_temperature
            and temperature_type != target_type
        )
    )
    if not through_per_beam:
        return float(source.to(new)), new.to_string("fits")

    # from the data to Jy/beam...
    if source_is_temperature:
        scale = _per_beam_factor(temperature_type, gain=gain, frequency=frequency)
        to_per_beam = source.to(u.K) * scale
    else:
        to_per_beam = source.to(per_beam)

    # ...and from Jy/beam to the target
    if new_is_temperature:
        scale = _per_beam_factor(target_type, gain=gain, frequency=frequency)
        from_per_beam = u.K.to(new) / scale
    else:
        from_per_beam = per_beam.to(new)

    return float(to_per_beam * from_per_beam), new.to_string("fits")


def _converter(unit: u.UnitBase) -> BeforeValidator:
    """Pydantic validator that runs :func:`_to_unit` before the type check of the field."""

    def convert(value: Any) -> float:
        return _to_unit(value, unit)

    return BeforeValidator(convert)


# One alias per implicit unit. The field keeps its own constraints, for example
# ``pixel_size: Arcsec = Field(default=3.0, gt=0)``, applied after the conversion.
Arcsec = Annotated[float, _converter(u.arcsec)]
Arcmin = Annotated[float, _converter(u.arcmin)]
Degrees = Annotated[float, _converter(u.deg)]
Radians = Annotated[float, _converter(u.rad)]
Hz = Annotated[float, _converter(u.Hz)]
Days = Annotated[float, _converter(u.day)]
Kelvin = Annotated[float, _converter(u.K)]
GHz = Annotated[float, _converter(u.GHz)]
Jansky = Annotated[float, _converter(u.Jy)]
