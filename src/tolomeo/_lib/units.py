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

import math
import numbers
from typing import Annotated, Any

import astropy.units as u
from pydantic import BeforeValidator

# conversion factors between the units used across the package, defined only here.
# Multiply by one to go to the unit on its left, divide to come back: the time of a
# TOD is a MJD, in days, so seconds = days * _SECONDS_PER_DAY
_SECONDS_PER_DAY = 86400.0
_ARCSEC_PER_DEG = 3600.0
_ARCMIN_PER_RAD = 180 * 60 / math.pi
_ARCSEC_PER_RAD = 180 * 3600 / math.pi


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


def _conversion_factor(
    unit: str | None,
    target: str | u.UnitBase,
    *,
    gain: Any = None,
) -> tuple[float, str]:
    r"""
    Factor from ``unit`` to ``target``, and ``target`` as a FITS unit string.

    The common part of the ``to`` methods (:meth:`tolomeo.map.MapResult.to`,
    :meth:`tolomeo.tod.TimeOrderedData.to`), which multiply their data by the factor.
    Between an antenna temperature and a flux density per beam (``"Jy/beam"``) the
    conversion uses the antenna gain :math:`G = T_A / S`, in ``K/Jy``; for the other
    units ``gain`` is not used.

    Parameters
    ----------
    unit : str or None
        Unit of the data, a FITS unit string; None if it is not known.
    target : str or :class:`~astropy.units.UnitBase`
        The new unit. A string is read as a FITS unit string.
    gain : float, str or :class:`~astropy.units.Quantity`, optional
        Antenna gain, :math:`T_A / S`, required when converting between a
        temperature and a flux density per beam. A number is in ``K/Jy``.
        Defaults to ``None``.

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
        (the phase of the KIDs) and ``target`` is not, if converting between a
        temperature and ``Jy/beam`` without a positive ``gain``, or if the two units
        cannot be converted into each other.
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

    # the antenna gain enters only when crossing between temperature and flux
    # density per beam: "K" to "Jy" (without /beam) is still refused, while
    # "Jy/beam" to "mJy/beam" does not need a gain
    equivalencies = []
    per_beam = u.Jy / u.beam
    if (source.is_equivalent(u.K) and new.is_equivalent(per_beam)) or (
        source.is_equivalent(per_beam) and new.is_equivalent(u.K)
    ):
        if gain is None:
            raise ValueError(
                "Converting between antenna temperature and flux density per beam "
                "requires the antenna `gain` (in K/Jy)."
            )
        gain_k_per_jy = _to_unit(gain, u.K / u.Jy)
        if gain_k_per_jy <= 0:
            raise ValueError(f"`gain` must be positive, got {gain_k_per_jy} K/Jy.")
        equivalencies = [
            (
                per_beam,
                u.K,
                lambda x: x * gain_k_per_jy,  # Jy/beam -> K: T_A = G * S
                lambda x: x / gain_k_per_jy,  # K -> Jy/beam: S = T_A / G
            )
        ]

    factor = source.to(new, equivalencies=equivalencies)
    return float(factor), new.to_string("fits")


def _converter(unit: u.UnitBase) -> BeforeValidator:
    """Pydantic validator that runs :func:`_to_unit` before the type check of the field."""

    def convert(value: Any) -> float:
        return _to_unit(value, unit)

    return BeforeValidator(convert)


# One alias per implicit unit. The field keeps its own constraints, for example
# ``pixel_size: _Arcsec = Field(default=3.0, gt=0)``, applied after the conversion.
Arcsec = Annotated[float, _converter(u.arcsec)]
Arcmin = Annotated[float, _converter(u.arcmin)]
Degrees = Annotated[float, _converter(u.deg)]
Radians = Annotated[float, _converter(u.rad)]
Hz = Annotated[float, _converter(u.Hz)]
Days = Annotated[float, _converter(u.day)]
Kelvin = Annotated[float, _converter(u.K)]
GHz = Annotated[float, _converter(u.GHz)]
Jansky = Annotated[float, _converter(u.Jy)]
