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

import numbers
from typing import TYPE_CHECKING, Annotated, Any, Literal, get_args

import astropy.units as u
import numpy as np
from pydantic import BeforeValidator
from scipy.constants import c, h, k

from .._typing import TemperatureType

# calibration._gain and instrument import this module: here AntennaGain and Bandpass
# are only annotations, and a number is told apart from a band with numbers.Real
if TYPE_CHECKING:
    from ..calibration._gain import AntennaGain
    from ..instrument import Bandpass

# conversion factors between the units used across the package, defined only here.
# Multiply by one to go to the unit on its left, divide to come back: the time of a
# TOD is a MJD, in days, so seconds = days * _SECONDS_PER_DAY
_SECONDS_PER_DAY = 86400.0
_ARCSEC_PER_DEG = 3600.0
_ARCMIN_PER_RAD = 180 * 60 / np.pi
_ARCSEC_PER_RAD = 180 * 3600 / np.pi

# the sigma of a Gaussian in units of its FWHM: sigma = FWHM / sqrt(8 ln 2)
_FWHM2SIGMA = 1 / np.sqrt(8 * np.log(2))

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
    requested : str or None
        The scale asked for, the ``temperature_type`` of the ``to`` method:
        ``"antenna"``, ``"brightness"`` or ``"cmb"``, in any case. None: the scale
        the data already have.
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
        If ``requested`` is not a known scale, or if it is given and ``target`` is
        not a temperature.
    """
    # the scale in any case ("CMB" is "cmb"), and only one of the known ones
    if requested is not None:
        scales = get_args(TemperatureType)
        if requested.lower() not in scales:
            raise ValueError(
                f"Unknown `temperature_type` {requested!r}: it is one of "
                f"{', '.join(map(repr, scales))}, in any case."
            )
        requested = requested.lower()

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


# the flux densities over an area, with the unit of each: what _per_beam_factor
# multiplies to give Jy/beam
_FLUX_UNITS = (
    ("beam", u.Jy / u.beam),
    ("sr", u.Jy / u.sr),
    ("pixel", u.Jy / u.pix),
)


def _per_beam_factor(
    kind: TemperatureType | Literal["beam", "sr", "pixel"],
    *,
    gain: AntennaGain | None,
    frequency: float | Bandpass | None,
    pixel_area: float | None = None,
) -> float:
    r"""
    Flux density per beam of one unit of the data of ``kind``.

    The conversions between two kinds of data (two temperature scales, a temperature
    and a flux density, two flux densities over different areas) go through
    ``Jy/beam``: from a kind to ``Jy/beam`` multiply by this factor, from ``Jy/beam``
    to a kind divide by it. One unit is 1 K for a temperature scale, 1 Jy over its
    area for a flux density.

    * ``"antenna"``, :math:`T_A^*`: :math:`1/G`, with :math:`G = T_A^* / S` the
      antenna gain in ``K/Jy``.
    * ``"brightness"``, the Rayleigh-Jeans brightness temperature :math:`T_b` of a
      source that fills the beam:

      .. math::

          \frac{S}{T_b} = \frac{2 k \nu^2\,\Omega_B}{c^2},

      with :math:`\nu` the frequency and :math:`\Omega_B` the solid angle of the
      beam (``gain.beam.area``).
    * ``"cmb"``, the thermodynamic temperature of the CMB,
      :math:`\Delta T_\mathrm{CMB}`: the derivative of the Planck function at
      :math:`T_0` (``_T_CMB``) over the beam,

      .. math::

          \frac{S}{\Delta T_\mathrm{CMB}}
          = \frac{\partial B_\nu}{\partial T}\bigg|_{T_0}\Omega_B
          = \frac{2 k \nu^2\,\Omega_B}{c^2}\,\frac{x^2 e^x}{(e^x - 1)^2},
          \qquad x = \frac{h\nu}{k T_0},

      the brightness temperature times :math:`x^2 e^x / (e^x - 1)^2`, 0.815 at 90 GHz
      (Planck Collaboration IX 2014, eq. 8).

    Over a band (``frequency`` a :class:`~tolomeo.instrument.Bandpass`) the factor of
    ``"brightness"`` and ``"cmb"``, written :math:`\Omega_B\, s(\nu)` above, is its
    average for a compact source, with the beam of diffraction
    :math:`\Omega_B(\nu) = \Omega_B\,(\nu_c / \nu)^2` and :math:`\Omega_B` that of
    the gain at the centre :math:`\nu_c`:

    .. math::

        \frac{\int \tau\, \nu^{q + 2}\, \Omega_B(\nu)\, s(\nu)\, d\nu}
        {\int \tau\, \nu^{q + 2}\, d\nu},
        \qquad s = \frac{2 k \nu^2}{c^2} \ \text{or} \
        \frac{\partial B_\nu}{\partial T}\bigg|_{T_0}

    (see :meth:`~tolomeo.instrument.Bandpass.average`). The map, calibrated with a
    gain averaged over the band, is the average over the band of the flux density per
    beam :math:`I_\nu \Omega_B(\nu)`, and for a source that fills the beam this
    weight on it is :math:`\tau \nu^q` on :math:`I_\nu`. With
    :math:`q = -2` the factor of ``"brightness"`` is the one at :math:`\nu_c`.
    * ``"beam"``, a flux density per beam (``Jy/beam``): 1.
    * ``"sr"``, a surface brightness :math:`I_\nu` (``Jy/sr``):
      :math:`S = I_\nu\,\Omega_B`, so :math:`\Omega_B` in sr.
    * ``"pixel"``, a flux density per pixel (``Jy/pixel``):
      :math:`S = S_\mathrm{pix}\,\Omega_B / \Omega_\mathrm{pix}`, with
      :math:`\Omega_\mathrm{pix}` the area of a pixel: the sum of a map in
      ``Jy/pixel`` over a source is its flux density.

    Parameters
    ----------
    kind : {"antenna", "brightness", "cmb", "beam", "sr", "pixel"}
        A temperature scale, or the area of a flux density.
    gain : AntennaGain or None
        The antenna gain: its ``value`` for ``"antenna"``, the area of its ``beam``
        for every kind but ``"antenna"`` and ``"beam"``.
    frequency : float, :class:`~tolomeo.instrument.Bandpass` or None
        Frequency of the data, in GHz, or their band, for ``"brightness"`` and
        ``"cmb"``.
    pixel_area : float or None, optional
        Area of a pixel of the map, in square arcsec, for ``"pixel"``. Defaults to
        ``None``.

    Returns
    -------
    float
        The factor, in ``Jy/beam`` per K, per ``Jy/sr`` or per ``Jy/pixel``.

    Raises
    ------
    ValueError
        If what ``kind`` needs is missing: ``gain`` for ``"antenna"``; ``gain``
        with its ``beam`` for the others but ``"beam"``; ``frequency`` for
        ``"brightness"`` and ``"cmb"``; ``pixel_area`` for ``"pixel"``.
    """
    if kind == "beam":
        return 1.0
    if kind == "antenna":
        if gain is None:
            raise ValueError(
                "Converting between antenna temperature and flux density per beam "
                "requires the antenna `gain` (in K/Jy)."
            )
        return 1 / gain.value

    # every other kind needs the solid angle of the beam
    if gain is None or gain.beam is None:
        raise ValueError(
            f"Converting to or from {kind!r} requires the solid angle of the beam: a "
            "`gain` with a `beam`, as the one of antenna_gain or planet_gain."
        )
    beam_area = gain.beam.area / _ARCSEC_PER_RAD**2  # in sr

    if kind == "sr":
        return beam_area
    if kind == "pixel":
        if pixel_area is None:
            raise ValueError(
                "Converting to or from Jy/pixel requires the area of the pixels: only "
                "a map has pixels."
            )
        return gain.beam.area / pixel_area  # both in square arcsec

    # the brightness and the CMB temperature: the radiation of the source
    if frequency is None:
        raise ValueError(
            f"Converting to or from the {kind!r} temperature requires the frequency "
            "of the data (in GHz): the `frequency` of the data or of their `gain`."
        )

    if isinstance(frequency, numbers.Real):
        nu = frequency * 1e9  # in Hz
        brightness = 2 * k * nu**2 * beam_area / c**2 / 1e-26  # in Jy per K
        if kind == "brightness":
            return brightness
        x = h * nu / (k * _T_CMB)
        return brightness * x**2 * np.exp(x) / np.expm1(x) ** 2

    # a band: the same factor at every frequency of the band, then its average
    nu_c = frequency.center

    def factor(nu_ghz):
        nu = nu_ghz * 1e9  # in Hz
        omega = beam_area * (nu_c / nu_ghz) ** 2  # beam of diffraction
        result = 2 * k * nu**2 * omega / c**2 / 1e-26
        if kind == "cmb":
            x = h * nu / (k * _T_CMB)
            result = result * x**2 * np.exp(x) / np.expm1(x) ** 2
        return result

    return frequency.average(factor)


def _unit_kind(
    unit: u.UnitBase, temperature_type: TemperatureType | None
) -> tuple[str, u.UnitBase] | None:
    """
    Kind of the data in ``unit``, and the unit that :func:`_per_beam_factor` takes.

    Parameters
    ----------
    unit : :class:`~astropy.units.UnitBase`
        Unit of the data.
    temperature_type : {"antenna", "brightness", "cmb"} or None
        Scale of the data when ``unit`` is a temperature; None is ``"antenna"``.

    Returns
    -------
    tuple of (str, :class:`~astropy.units.UnitBase`) or None
        ``(scale, K)`` for a temperature; ``("beam", Jy/beam)``, ``("sr", Jy/sr)``
        or ``("pixel", Jy/pix)`` for a flux density over one of those areas, with
        any prefix (``MJy/sr``) or angular unit (``Jy/arcsec2`` is a ``"sr"``);
        None for any other unit, as an angle or a flux density without an area.
    """
    if unit.is_equivalent(u.K):
        return temperature_type or "antenna", u.K
    for kind, base in _FLUX_UNITS:
        if unit.is_equivalent(base):
            return kind, base
    return None


def _conversion_factor(
    unit: str | None,
    target: str | u.UnitBase,
    *,
    gain: AntennaGain | None = None,
    target_gain: AntennaGain | None = None,
    temperature_type: TemperatureType | None = None,
    target_type: TemperatureType | None = None,
    frequency: float | Bandpass | None = None,
    pixel_area: float | None = None,
) -> tuple[float, str]:
    r"""
    Factor from ``unit`` to ``target``, and ``target`` as a FITS unit string.

    The common part of the ``to`` methods (:meth:`tolomeo.mapmaking.MapResult.to`,
    :meth:`tolomeo.scan.TimeOrderedData.to`), which multiply their data by the factor.
    Each unit is of a kind (:func:`_unit_kind`): a temperature on a scale
    (``temperature_type``: :math:`T_A^*`, the brightness temperature, the
    temperature of the CMB), or a flux density per beam, per steradian or per
    pixel.

    * Within one kind only the prefix changes (``K`` to ``mK`` on one scale,
      ``Jy/beam`` to ``mJy/beam``), as for the units of no kind (``rad`` to
      ``mrad``): the factor is the one of astropy, and ``gain`` is not used.
    * Between two kinds the conversion goes through ``Jy/beam``:

      .. math::

          f = [u \to b]\,\frac{F(\kappa)}{F(\kappa')}\,[b' \to u'],

      with :math:`u` and :math:`u'` the two units, :math:`\kappa` and
      :math:`\kappa'` their kinds, :math:`b` and :math:`b'` the units of those
      kinds (``K``, ``Jy/beam``, ``Jy/sr``, ``Jy/pix``), the brackets the factors
      of the prefixes alone and :math:`F(\kappa)` the flux density per beam of one
      :math:`b` (:func:`_per_beam_factor`).
    * With a ``target_gain`` other than ``gain``, a recalibration, the conversion goes
      through ``K`` on the :math:`T_A^*` scale, which does not depend on the gain:
      from ``unit`` to ``K`` with ``gain``, from ``K`` to ``target`` with
      ``target_gain``. For a flux density per beam it is :math:`D' = D\,G/G'`, with
      :math:`G` and :math:`G'` the two gains; data in ``K`` do not depend on
      ``gain``.

    Parameters
    ----------
    unit : str or None
        Unit of the data, a FITS unit string; None if it is not known.
    target : str or :class:`~astropy.units.UnitBase`
        The new unit. A string is read as a FITS unit string.
    gain : AntennaGain or None, optional
        The antenna gain of the data, the one they were converted with, for
        :func:`_per_beam_factor`: required when the conversion goes through
        ``Jy/beam``. Defaults to ``None``.
    target_gain : AntennaGain or None, optional
        The antenna gain of the target, when the data change gain. Defaults to
        ``None``: ``gain``.
    temperature_type : {"antenna", "brightness", "cmb"} or None, optional
        Scale of ``unit`` when it is a temperature. None is ``"antenna"``, the
        :math:`T_A^*` of the calibration on the skydips. Defaults to ``None``.
    target_type : {"antenna", "brightness", "cmb"} or None, optional
        Scale of ``target`` when it is a temperature. None is the scale of ``unit``.
        Defaults to ``None``.
    frequency : float, :class:`~tolomeo.instrument.Bandpass` or None, optional
        Frequency of the data, in GHz, or their band, for the brightness and the CMB
        temperature (see :func:`_per_beam_factor`). Defaults to ``None``.
    pixel_area : float or None, optional
        Area of a pixel, in square arcsec, for ``Jy/pixel``: only a map has it.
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
        (the phase of the KIDs) and ``target`` is not, if the two units cannot be
        converted into each other (as ``K`` and ``Jy`` without an area), or if the
        conversion goes through ``Jy/beam`` without what its kinds need (see
        :func:`_per_beam_factor`).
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

    # within one kind only the prefix changes; astropy converts the units of no kind
    # and refuses what does not convert ("K" to "Jy", without an area)
    source_kind = _unit_kind(source, temperature_type)
    new_kind = _unit_kind(new, target_type)

    # a recalibration: through T_A*, which does not depend on the gain, with the gain
    # of the data from them and the new one to the target
    recalibration = target_gain is not None and target_gain != gain
    if recalibration and source_kind is not None and new_kind is not None:
        to_kelvin, _ = _conversion_factor(
            unit,
            "K",
            gain=gain,
            temperature_type=temperature_type,
            target_type="antenna",
            frequency=frequency,
            pixel_area=pixel_area,
        )
        from_kelvin, new_unit = _conversion_factor(
            "K",
            target,
            gain=target_gain,
            temperature_type="antenna",
            target_type=target_type,
            frequency=frequency,
            pixel_area=pixel_area,
        )
        return to_kelvin * from_kelvin, new_unit
    if source_kind is None or new_kind is None or source_kind == new_kind:
        return float(source.to(new)), new.to_string("fits")

    def per_beam(kind: str) -> float:
        return _per_beam_factor(
            kind, gain=gain, frequency=frequency, pixel_area=pixel_area
        )

    # between two kinds, through Jy/beam: from the data to Jy/beam...
    kind, base = source_kind
    to_per_beam = source.to(base) * per_beam(kind)
    # ...and from Jy/beam to the target
    kind, base = new_kind
    from_per_beam = base.to(new) / per_beam(kind)

    return float(to_per_beam * from_per_beam), new.to_string("fits")


def _converter(unit: u.UnitBase) -> BeforeValidator:
    """
    Pydantic validator that runs :func:`_to_unit` before the type check of the field.

    A value of the wrong type (a mapping, a list) raises ``ValueError`` here, not the
    ``TypeError`` of :func:`_to_unit`: pydantic turns only the first into a
    validation error, with the name of the field, and in a union it then tries the
    other types.
    """

    def convert(value: Any) -> float:
        try:
            return _to_unit(value, unit)
        except TypeError as error:
            raise ValueError(str(error)) from None

    return BeforeValidator(convert)


# One alias per implicit unit. The field keeps its own constraints, for example
# ``pixel_size: Arcsec = Field(default=3.0, gt=0)``, applied after the conversion.
Arcsec = Annotated[float, _converter(u.arcsec)]
Arcmin = Annotated[float, _converter(u.arcmin)]
Degrees = Annotated[float, _converter(u.deg)]
Radians = Annotated[float, _converter(u.rad)]
Meters = Annotated[float, _converter(u.m)]
Hz = Annotated[float, _converter(u.Hz)]
Days = Annotated[float, _converter(u.day)]
Kelvin = Annotated[float, _converter(u.K)]
GHz = Annotated[float, _converter(u.GHz)]
Jansky = Annotated[float, _converter(u.Jy)]
