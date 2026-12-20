import astropy.units as u
import numpy as np
import pytest
from pydantic import BaseModel, ValidationError
from scipy.constants import c, h, k

from tests.common import round_beam
from tolomeo._lib.units import (
    _ARCSEC_PER_RAD,
    _T_CMB,
    Arcmin,
    Arcsec,
    Days,
    Degrees,
    Hz,
    Kelvin,
    _conversion_factor,
    _is_flux_per_beam,
    _is_temperature,
    _per_beam_factor,
    _target_temperature_type,
    _to_unit,
)
from tolomeo.calibration import AntennaGain
from tolomeo.instrument import Bandpass


class _Model(BaseModel):
    """Model with one field per implicit unit, to test the pydantic aliases."""

    pixel: Arcsec = 3.0
    radius: Arcmin = 1.0
    angle: Degrees = 0.0
    fc: Hz = 1.0
    spacing: Days = 1.0
    temperature: Kelvin = 1.0


# -----------------------------------------------------------------------------
# _to_unit
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value", [4, 4.0, np.float64(4.0)], ids=["int", "float", "numpy"]
)
def test_to_unit_number_is_already_in_unit(value):
    # Check that a plain number is returned as it is, in the implicit unit.
    assert _to_unit(value, u.arcsec) == 4.0


@pytest.mark.parametrize(
    "value, expected",
    [
        ("4", 4.0),
        ("4 arcsec", 4.0),
        ("1 arcmin", 60.0),
        ("0.5 deg", 1800.0),
        ("  2   arcmin ", 120.0),
        ("2arcmin", 120.0),
        ("1e-3 deg", 3.6),
    ],
)
def test_to_unit_string(value, expected):
    # Check that a string with a number and a unit is converted to the implicit unit,
    # also without a space between them.
    assert np.isclose(_to_unit(value, u.arcsec), expected)


def test_to_unit_quantity():
    # Check that an astropy Quantity is converted to the implicit unit.
    assert np.isclose(_to_unit(50 * u.mHz, u.Hz), 0.05)


@pytest.mark.parametrize("value", ["abc", "", "four arcsec"])
def test_to_unit_not_a_number_raises(value):
    # astropy raises a TypeError here: it must leave as a ValueError, which pydantic
    # turns into a ValidationError.
    with pytest.raises(ValueError, match=r"is not a number"):
        _to_unit(value, u.arcsec)


def test_to_unit_unknown_unit_raises():
    with pytest.raises(ValueError, match=r"'4 parsnip'"):
        _to_unit("4 parsnip", u.arcsec)


@pytest.mark.parametrize("value", ["3 Hz", 3 * u.Hz, "4 %", 4 * u.one])
def test_to_unit_incompatible_unit_raises(value):
    # A unit that is not that of the result, also a dimensionless one: only a number
    # without a unit takes the implicit unit.
    with pytest.raises(ValueError, match=r"cannot be converted"):
        _to_unit(value, u.arcsec)


def test_to_unit_array_quantity_raises():
    with pytest.raises(ValueError, match=r"scalar"):
        _to_unit([1, 2] * u.arcsec, u.arcsec)


@pytest.mark.parametrize("value", [None, [1, 2], {"a": 1}])
def test_to_unit_wrong_type_raises(value):
    with pytest.raises(TypeError, match=r"expected a number"):
        _to_unit(value, u.arcsec)


# -----------------------------------------------------------------------------
# pydantic aliases
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field, value, expected",
    [
        ("pixel", "0.1 arcmin", 6.0),
        ("radius", "120 arcsec", 2.0),
        ("angle", "1 hourangle", 15.0),
        ("fc", "50 mHz", 0.05),
        ("spacing", "43200 s", 0.5),
        ("temperature", 267, 267.0),
    ],
)
def test_aliases_convert_when_the_model_is_built(field, value, expected):
    # Check that every alias converts its value to the implicit unit, as a float.
    model = _Model(**{field: value})

    assert isinstance(getattr(model, field), float)
    assert np.isclose(getattr(model, field), expected)


def test_aliases_wrong_unit_raises():
    with pytest.raises(ValidationError):
        _Model(fc="3 arcsec")


# -----------------------------------------------------------------------------
# _is_temperature
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("K", True),
        ("mK", True),
        ("uK", True),
        ("rad", False),
        ("Jy beam-1", False),
        (None, False),
        ("arbitrary", False),
    ],
)
def test_is_temperature(unit, expected):
    assert _is_temperature(unit) is expected


# -----------------------------------------------------------------------------
# _conversion_factor
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("unit", "target", "factor", "fits"),
    [
        ("K", "mK", 1000.0, "mK"),
        ("mK", u.K, 1e-3, "K"),
        ("rad", "mrad", 1000.0, "mrad"),  # a phase can change its angular unit
        ("K", "Jy/beam", 2.0, "Jy beam-1"),  # S = T_A / G, with G = 0.5 K/Jy
        ("Jy/beam", "K", 0.5, "K"),
        ("Jy/beam", "mJy/beam", 1000.0, "mJy beam-1"),
    ],
)
def test_conversion_factor(unit, target, factor, fits):
    result = _conversion_factor(unit, target, gain=AntennaGain(value=0.5))

    assert result[0] == pytest.approx(factor, rel=1e-3)
    assert result[1] == fits


@pytest.mark.parametrize(
    ("unit", "target", "kwargs", "match"),
    [
        (None, "mK", {}, "not known"),
        ("K", "blah", {}, "did not parse"),
        ("K", "s", {}, "not convertible"),
        ("K", "Jy", {}, "not convertible"),  # a flux density is per beam
        ("rad", "K", {}, "antenna_temperature"),
        ("K", "Jy/beam", {"gain": None}, "requires the antenna `gain`"),
        # a brightness temperature without the frequency, or as Jy (without /beam)
        ("K", "Jy/beam", {"temperature_type": "brightness"}, "frequency of the data"),
        ("K", "Jy", {"temperature_type": "brightness"}, "not convertible"),
    ],
)
def test_conversion_factor_invalid_raises(unit, target, kwargs, match):
    # A gain that is not positive is refused by AntennaGain, before any conversion.
    arguments = {"gain": AntennaGain(value=0.5, beam=round_beam(379.0))} | kwargs
    with pytest.raises(ValueError, match=match):
        _conversion_factor(unit, target, **arguments)


# -----------------------------------------------------------------------------
# _is_flux_per_beam
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("unit", ["Jy/beam", "mJy/beam", "uJy/beam", "Jy beam-1"])
def test_is_flux_per_beam(unit):
    assert _is_flux_per_beam(unit)


@pytest.mark.parametrize("unit", ["Jy", "K", "mK", "rad", None, "blah"])
def test_is_not_flux_per_beam(unit):
    # A flux density without the beam is not one; None and a string astropy cannot
    # read are not either.
    assert not _is_flux_per_beam(unit)


# -----------------------------------------------------------------------------
# _target_temperature_type
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target, requested, current, expected",
    [
        # not a temperature: no scale, whatever the data had
        ("Jy/beam", None, "antenna", None),
        ("mJy/beam", None, "brightness", None),
        ("rad", None, None, None),
        # a temperature: the scale asked for, else the one of the data, else T_A*
        ("K", "brightness", "antenna", "brightness"),
        ("mK", "cmb", None, "cmb"),
        ("mK", None, "brightness", "brightness"),
        ("K", None, None, "antenna"),
        (u.K, None, None, "antenna"),
    ],
)
def test_target_temperature_type(target, requested, current, expected):
    assert _target_temperature_type(target, requested, current) == expected


@pytest.mark.parametrize("requested", ["CMB", "Brightness", "ANTENNA"])
def test_target_temperature_type_in_any_case(requested):
    assert _target_temperature_type("K", requested, None) == requested.lower()


@pytest.mark.parametrize("target", ["K", "Jy/beam"])
def test_target_temperature_type_unknown_raises(target):
    # A typo stops the conversion, instead of giving a map with an unknown scale. The
    # misspelling is on purpose: the pragma keeps codespell from correcting it.
    typo = "brigthness"  # codespell:ignore brigthness
    with pytest.raises(ValueError, match=f"Unknown `temperature_type` '{typo}'"):
        _target_temperature_type(target, typo, "antenna")


@pytest.mark.parametrize("target", ["Jy/beam", "rad"])
def test_target_temperature_type_of_a_unit_that_is_not_a_temperature_raises(target):
    with pytest.raises(ValueError, match=r"scale of a temperature, but the new unit"):
        _target_temperature_type(target, "brightness", "antenna")


# -----------------------------------------------------------------------------
# _per_beam_factor
# -----------------------------------------------------------------------------

# the gain of Uranus on 15 December 2024: 60.3 mK/Jy, with a beam of 379 arcsec2
GAIN_15DEC = AntennaGain(value=0.0603, beam=round_beam(379.0))


def test_per_beam_factor_antenna_is_the_inverse_of_the_gain():
    # 1 K of T_A* is 1 / G Jy/beam.
    factor = _per_beam_factor("antenna", gain=GAIN_15DEC, frequency=None)

    assert factor == pytest.approx(1 / 0.0603, rel=1e-12)
    assert factor == pytest.approx(16.58, abs=0.01)


def test_per_beam_factor_brightness_as_astropy():
    # 2 k nu^2 Omega_B / c^2, against the brightness_temperature equivalency of
    # astropy, written independently, between K and Jy/beam.
    equivalency = u.brightness_temperature(90 * u.GHz, beam_area=379 * u.arcsec**2)
    expected = (1 * u.K).to_value(u.Jy / u.beam, equivalencies=equivalency)

    factor = _per_beam_factor("brightness", gain=GAIN_15DEC, frequency=90.0)

    assert factor == pytest.approx(expected, rel=1e-9)
    assert factor == pytest.approx(2.217, abs=0.001)


def test_per_beam_factor_brightness_scales_as_nu2_and_the_beam():
    # Twice the frequency gives four times the flux density, twice the beam twice.
    base = _per_beam_factor("brightness", gain=GAIN_15DEC, frequency=90.0)
    wider = AntennaGain(value=0.0603, beam=round_beam(2 * 379.0))

    assert _per_beam_factor(
        "brightness", gain=GAIN_15DEC, frequency=180.0
    ) == pytest.approx(4 * base, rel=1e-12)
    assert _per_beam_factor("brightness", gain=wider, frequency=90.0) == pytest.approx(
        2 * base, rel=1e-12
    )


def test_per_beam_factor_antenna_and_brightness_of_15_december():
    # The two together: a map of 15 December in T_A* is 7.48 times larger in T_b.
    antenna = _per_beam_factor("antenna", gain=GAIN_15DEC, frequency=90.0)
    brightness = _per_beam_factor("brightness", gain=GAIN_15DEC, frequency=90.0)

    assert antenna / brightness == pytest.approx(7.48, abs=0.01)


@pytest.mark.parametrize(
    "temperature_type, gain, frequency, match",
    [
        ("antenna", None, 90.0, r"requires the antenna `gain`"),
        ("brightness", None, 90.0, r"solid angle of the beam"),
        ("brightness", AntennaGain(value=0.0603), 90.0, r"solid angle of the beam"),
        ("brightness", GAIN_15DEC, None, r"frequency of the data"),
    ],
)
def test_per_beam_factor_missing_raises(temperature_type, gain, frequency, match):
    with pytest.raises(ValueError, match=match):
        _per_beam_factor(temperature_type, gain=gain, frequency=frequency)


def test_per_beam_factor_cmb_as_astropy():
    # dB/dT at T_CMB over the beam, against the thermodynamic_temperature
    # equivalency of astropy, written independently, with the same T_CMB.
    equivalency = u.thermodynamic_temperature(90 * u.GHz, T_cmb=_T_CMB * u.K)
    per_sr = (1 * u.K).to_value(u.Jy / u.sr, equivalencies=equivalency)
    expected = per_sr * (379 * u.arcsec**2).to_value(u.sr)

    factor = _per_beam_factor("cmb", gain=GAIN_15DEC, frequency=90.0)

    assert factor == pytest.approx(expected, rel=1e-9)
    assert factor == pytest.approx(1.806, abs=0.001)


@pytest.mark.parametrize(
    "gain, frequency, match",
    [
        (None, 90.0, r"solid angle of the beam"),
        (AntennaGain(value=0.0603), 90.0, r"solid angle of the beam"),
        (GAIN_15DEC, None, r"frequency of the data"),
    ],
)
def test_per_beam_factor_cmb_missing_raises(gain, frequency, match):
    with pytest.raises(ValueError, match=match):
        _per_beam_factor("cmb", gain=gain, frequency=frequency)


# -----------------------------------------------------------------------------
# _conversion_factor between temperature scales
# -----------------------------------------------------------------------------


# a Gaussian band like the one of MISTRAL, and one so narrow that it is 89.39 GHz
_BAND_FREQUENCY = np.linspace(72.0, 108.0, 181)
_BAND_EFFICIENCY = np.exp(-0.5 * ((_BAND_FREQUENCY - 89.4) / 6.0) ** 2)
_BAND = Bandpass(frequency=_BAND_FREQUENCY, efficiency=_BAND_EFFICIENCY)
_NARROW = Bandpass(
    frequency=np.array([89.38, 89.39, 89.40]), efficiency=np.array([0.0, 1.0, 0.0])
)


@pytest.mark.parametrize("kind", ["brightness", "cmb"])
def test_per_beam_factor_narrow_band_is_a_single_frequency(kind):
    band = _per_beam_factor(kind, gain=GAIN_15DEC, frequency=_NARROW)
    single = _per_beam_factor(kind, gain=GAIN_15DEC, frequency=89.39)

    assert band == pytest.approx(single, rel=1e-12)


def test_per_beam_factor_brightness_over_a_band_is_the_one_at_the_center():
    # With A Omega = lambda^2 and a beam of diffraction, Omega_B(nu) nu^2 is constant:
    # the factor of the brightness temperature does not depend on the band.
    band = _per_beam_factor("brightness", gain=GAIN_15DEC, frequency=_BAND)
    center = _per_beam_factor("brightness", gain=GAIN_15DEC, frequency=_BAND.center)

    assert band == pytest.approx(center, rel=1e-12)


def test_per_beam_factor_cmb_over_a_band():
    # The average of the docstring, written out: weights the efficiency (q + 2 = 0),
    # the beam of diffraction and dB/dT at T_CMB at each frequency.
    nu_c = _BAND.center
    nu = _BAND_FREQUENCY * 1e9
    x = h * nu / (k * _T_CMB)
    beam = 379.0 / _ARCSEC_PER_RAD**2 * (nu_c / _BAND_FREQUENCY) ** 2  # in sr
    per_kelvin = 2 * k * nu**2 / c**2 * x**2 * np.exp(x) / np.expm1(x) ** 2 / 1e-26
    expected = np.trapezoid(
        _BAND_EFFICIENCY * beam * per_kelvin, _BAND_FREQUENCY
    ) / np.trapezoid(_BAND_EFFICIENCY, _BAND_FREQUENCY)

    factor = _per_beam_factor("cmb", gain=GAIN_15DEC, frequency=_BAND)

    assert factor == pytest.approx(expected, rel=1e-9)
    # not the one at the center: the CMB is not flat in Rayleigh-Jeans temperature
    center = _per_beam_factor("cmb", gain=GAIN_15DEC, frequency=nu_c)
    assert factor != pytest.approx(center, rel=1e-5)


def test_conversion_factor_over_a_band():
    # From T_A* to the CMB temperature through Jy/beam, with the factors of the band.
    antenna = _per_beam_factor("antenna", gain=GAIN_15DEC, frequency=_BAND)
    cmb = _per_beam_factor("cmb", gain=GAIN_15DEC, frequency=_BAND)

    factor, _ = _conversion_factor(
        "K",
        "K",
        gain=GAIN_15DEC,
        frequency=_BAND,
        temperature_type="antenna",
        target_type="cmb",
    )

    assert factor == pytest.approx(antenna / cmb, rel=1e-12)


def _between(unit, target, **kwargs):
    """_conversion_factor with the gain of 15 December, at 90 GHz."""
    return _conversion_factor(unit, target, gain=GAIN_15DEC, frequency=90.0, **kwargs)


def test_conversion_factor_antenna_to_brightness():
    # Through Jy/beam: 1 mK of T_A* is 1e-3 * 16.58 Jy/beam, which is
    # 1e-3 * 16.58 / 2.217 K of brightness temperature.
    antenna = _per_beam_factor("antenna", gain=GAIN_15DEC, frequency=90.0)
    brightness = _per_beam_factor("brightness", gain=GAIN_15DEC, frequency=90.0)

    factor, fits = _between("mK", "K", target_type="brightness")

    assert factor == pytest.approx(1e-3 * antenna / brightness, rel=1e-12)
    assert factor == pytest.approx(7.48e-3, abs=1e-5)
    assert fits == "K"


def test_conversion_factor_without_scale_is_antenna():
    # A temperature without a scale is T_A*: the same factor as above.
    explicit, _ = _between(
        "K", "K", temperature_type="antenna", target_type="brightness"
    )
    implicit, _ = _between("K", "K", target_type="brightness")

    assert implicit == explicit


def test_conversion_factor_brightness_and_flux_per_beam():
    # 1 K of brightness temperature is 2.217 Jy/beam, and back.
    brightness = _per_beam_factor("brightness", gain=GAIN_15DEC, frequency=90.0)

    to_flux, fits = _between("K", "mJy/beam", temperature_type="brightness")
    back, _ = _between("Jy/beam", "K", target_type="brightness")

    assert to_flux == pytest.approx(1000 * brightness, rel=1e-12)
    assert fits == "mJy beam-1"
    assert back == pytest.approx(1 / brightness, rel=1e-12)


def test_conversion_factor_there_and_back_is_one():
    there, _ = _between("K", "uK", target_type="brightness")
    back, _ = _between("uK", "K", temperature_type="brightness", target_type="antenna")

    assert there * back == pytest.approx(1.0, rel=1e-12)


def test_conversion_factor_within_a_scale_needs_no_gain():
    # Within one scale only the prefix changes: neither the gain nor the frequency.
    factor, fits = _conversion_factor("K", "mK", temperature_type="brightness")

    assert factor == pytest.approx(1000.0)
    assert fits == "mK"


def test_conversion_factor_brightness_to_cmb():
    # At 90 GHz, Delta T_CMB = T_RJ (e^x - 1)^2 / (x^2 e^x) = 1.228 T_RJ, with
    # x = h nu / k T_CMB = 1.585: the beam and the gain cancel.
    x = 1.5848
    expected = np.expm1(x) ** 2 / (x**2 * np.exp(x))

    factor, _ = _between("K", "uK", temperature_type="brightness", target_type="cmb")

    assert factor == pytest.approx(1e6 * expected, rel=1e-4)
    assert factor == pytest.approx(1.228e6, rel=1e-3)


def test_conversion_factor_cmb_and_back():
    there, _ = _between("mK", "K", temperature_type="antenna", target_type="cmb")
    back, _ = _between("K", "mK", temperature_type="cmb", target_type="antenna")

    assert there * back == pytest.approx(1.0, rel=1e-12)


# -----------------------------------------------------------------------------
# flux densities over an area: Jy/beam, Jy/sr, Jy/pixel
# -----------------------------------------------------------------------------

# the solid angle of the beam of 15 December, in sr, and a pixel of 4 arcsec
OMEGA_15DEC = 379.0 / _ARCSEC_PER_RAD**2
PIXEL_AREA = 16.0  # square arcsec


@pytest.mark.parametrize(
    "kind, expected",
    [("beam", 1.0), ("sr", OMEGA_15DEC), ("pixel", 379.0 / PIXEL_AREA)],
)
def test_per_beam_factor_of_a_flux_density(kind, expected):
    # S = 1 Jy/beam, S = I Omega_B, S = S_pix Omega_B / Omega_pix.
    factor = _per_beam_factor(
        kind, gain=GAIN_15DEC, frequency=None, pixel_area=PIXEL_AREA
    )

    assert factor == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "kind, gain, pixel_area, match",
    [
        ("sr", None, None, r"solid angle of the beam"),
        ("pixel", AntennaGain(value=0.0603), PIXEL_AREA, r"solid angle of the beam"),
        ("pixel", GAIN_15DEC, None, r"area of the pixels"),
    ],
)
def test_per_beam_factor_of_a_flux_density_missing_raises(
    kind, gain, pixel_area, match
):
    with pytest.raises(ValueError, match=match):
        _per_beam_factor(kind, gain=gain, frequency=None, pixel_area=pixel_area)


def test_conversion_factor_beam_to_sr_and_pixel():
    # 1 Jy/beam is 1 / Omega_B Jy/sr, 112.3 MJy/sr, and Omega_pix / Omega_B
    # Jy/pixel, 0.0422 with pixels of 4 arcsec.
    to_sr, fits = _between("Jy/beam", "MJy/sr", pixel_area=PIXEL_AREA)
    to_pixel, fits_pixel = _between("Jy/beam", "Jy/pixel", pixel_area=PIXEL_AREA)

    assert to_sr == pytest.approx(1e-6 / OMEGA_15DEC, rel=1e-12)
    assert to_sr == pytest.approx(112.3, abs=0.1)
    assert fits == "MJy sr-1"
    assert to_pixel == pytest.approx(PIXEL_AREA / 379.0, rel=1e-12)
    assert to_pixel == pytest.approx(0.0422, abs=1e-4)
    assert fits_pixel == "Jy pix-1"


def test_conversion_factor_brightness_to_sr_as_astropy():
    # I = 2 k nu^2 T_b / c^2: the beam cancels, as in the brightness_temperature
    # equivalency of astropy without a beam.
    equivalency = u.brightness_temperature(90 * u.GHz)
    expected = (1 * u.K).to_value(u.Jy / u.sr, equivalencies=equivalency)

    factor, _ = _between("K", "Jy/sr", temperature_type="brightness")

    assert factor == pytest.approx(expected, rel=1e-9)


def test_conversion_factor_cmb_to_sr_as_astropy():
    equivalency = u.thermodynamic_temperature(90 * u.GHz, T_cmb=_T_CMB * u.K)
    expected = (1 * u.uK).to_value(u.MJy / u.sr, equivalencies=equivalency)

    factor, _ = _between("uK", "MJy/sr", temperature_type="cmb")

    assert factor == pytest.approx(expected, rel=1e-9)


def test_conversion_factor_within_an_area_needs_no_gain():
    # Jy/sr to Jy/arcsec2 is the same kind: only the units change.
    factor, fits = _conversion_factor("Jy/sr", "Jy/arcsec2")

    assert factor == pytest.approx(1 / _ARCSEC_PER_RAD**2, rel=1e-12)
    assert fits == "Jy arcsec-2"


@pytest.mark.parametrize(
    "unit, target, expected",
    [
        ("Jy/beam", "K", 0.5),  # back to K with the gain of the data alone
        ("K", "Jy/beam", 4.0),  # data in K do not depend on their gain
        ("Jy/beam", "mJy/beam", 2000.0),  # D G / G'
        ("K", "mK", 1000.0),
    ],
)
def test_conversion_factor_recalibration(unit, target, expected):
    # Through K on the scale of the skydips: from the data with the gain of 0.5 K/Jy,
    # to the target with the new one of 0.25 K/Jy.
    factor, _ = _conversion_factor(
        unit,
        target,
        gain=AntennaGain(value=0.5),
        target_gain=AntennaGain(value=0.25),
    )

    assert factor == pytest.approx(expected, rel=1e-12)


def test_conversion_factor_same_target_gain_is_no_recalibration():
    # The same gain as target: as without it, Jy/beam to mJy/beam is a prefix.
    gain = AntennaGain(value=0.5)

    factor, _ = _conversion_factor("Jy/beam", "mJy/beam", gain=gain, target_gain=gain)

    assert factor == pytest.approx(1000.0, rel=1e-12)


def test_conversion_factor_pixel_without_pixel_area_raises():
    with pytest.raises(ValueError, match=r"only a map has pixels"):
        _between("K", "Jy/pixel")
