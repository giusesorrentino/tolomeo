import astropy.units as u
import pytest
from pydantic import ValidationError

from tolomeo._lib.gain import GainInfo, _gain_info, _resolve_frequency, _resolve_gain
from tolomeo.calibration import AntennaGain


def _antenna_gain(**kwargs):
    """An AntennaGain with made-up fit results, with the given fields replaced."""
    fields = {
        "gain": 0.028,
        "gain_error": 3.5e-4,
        "gain_model_error": 1.4e-3,
        "flux": 60.0,
        "diameter": 8.2,
        "dilution": 0.92,
        "fwhm_major": 12.5,
        "fwhm_minor": 11.8,
        "angle": 0.0,
        "halo_height": 0.05,
        "halo_fwhm": 40.0,
        "x0": 0.0,
        "y0": 0.0,
        "offset": 0.0,
        "chi2_red": 1.0,
        "n_pixels": 400,
        "source_name": "MARS",
    }
    return AntennaGain(**(fields | kwargs))


# -----------------------------------------------------------------------------
# GainInfo
# -----------------------------------------------------------------------------


def test_gain_info_is_public_in_calibration():
    # Defined in _lib, which imports nothing of the package (no circular imports),
    # and exported by tolomeo.calibration.
    import tolomeo.calibration

    assert tolomeo.calibration.GainInfo is GainInfo
    assert "GainInfo" in tolomeo.calibration.__all__


def test_gain_info_defaults():
    info = GainInfo(value=0.028)

    assert info.stat_error is None
    assert info.model_error is None
    assert info.calibrator is None


@pytest.mark.parametrize("value", [0.0, -0.5])
def test_gain_info_non_positive_raises(value):
    with pytest.raises(ValidationError, match="greater than 0"):
        GainInfo(value=value)


def test_gain_info_is_frozen():
    with pytest.raises(ValidationError):
        GainInfo(value=0.028).value = 0.03


def test_gain_info_unknown_field_raises():
    # extra="forbid": a misspelled field is an error, not ignored.
    with pytest.raises(ValidationError):
        GainInfo(value=0.028, stat_err=1e-4)


# -----------------------------------------------------------------------------
# _gain_info
# -----------------------------------------------------------------------------


def test_gain_info_of_none_is_none():
    assert _gain_info(None) is None


@pytest.mark.parametrize(
    "gain",
    [0.028, "0.028", "28 mK/Jy", 28 * u.mK / u.Jy, "0.028 K/Jy"],
    ids=["float", "str", "str-mK", "quantity", "str-K"],
)
def test_gain_info_of_a_value(gain):
    # A number is in K/Jy, a string or a quantity with a unit is converted to K/Jy;
    # there are no errors and no calibrator.
    info = _gain_info(gain)

    assert info.value == pytest.approx(0.028, rel=1e-12)
    assert info.stat_error is None
    assert info.model_error is None
    assert info.calibrator is None


def test_gain_info_of_an_int():
    assert _gain_info(1).value == 1.0


def test_gain_info_of_an_antenna_gain():
    # The value, the errors and the calibrator come from the fields of AntennaGain:
    # a renamed field shows up here.
    antenna = _antenna_gain()
    info = _gain_info(antenna)

    assert info == GainInfo(
        value=0.028,
        stat_error=3.5e-4,
        model_error=1.4e-3,
        calibrator="MARS",
        beam_area=antenna.beam_area,
    )


def test_gain_info_of_an_antenna_gain_without_model_and_source():
    info = _gain_info(_antenna_gain(gain_model_error=None, source_name=None))

    assert info.model_error is None
    assert info.calibrator is None


def test_gain_info_keeps_a_zero_error():
    # An error of 0 is a value, not a missing one.
    assert _gain_info(_antenna_gain(gain_error=0.0)).stat_error == 0.0


def test_gain_info_of_a_gain_info_is_the_same():
    info = GainInfo(value=0.028, calibrator="URANUS")

    assert _gain_info(info) is info


@pytest.mark.parametrize("gain", [0.0, -1, "-0.5 K/Jy"])
def test_gain_info_non_positive_value_raises(gain):
    with pytest.raises(ValueError, match="greater than 0"):
        _gain_info(gain)


@pytest.mark.parametrize("gain", ["3 Hz", "0.028 Jy/K", "abc"])
def test_gain_info_not_a_gain_raises(gain):
    with pytest.raises(ValueError):
        _gain_info(gain)


def test_gain_info_wrong_type_raises():
    with pytest.raises(TypeError):
        _gain_info([0.028])


# -----------------------------------------------------------------------------
# _resolve_gain
# -----------------------------------------------------------------------------


def test_resolve_gain_without_any_gain():
    assert _resolve_gain(None, None) == (None, None)


def test_resolve_gain_keeps_the_stored_gain():
    # A conversion without a gain keeps the gain of the data, and uses its value.
    current = GainInfo(value=0.5, calibrator="MARS")

    gain_info, value = _resolve_gain(current, None)

    assert gain_info is current
    assert value == 0.5


def test_resolve_gain_new_gain():
    gain_info, value = _resolve_gain(None, _antenna_gain())

    assert gain_info == _gain_info(_antenna_gain())
    assert value == 0.028


def test_resolve_gain_same_value_is_accepted():
    # The same gain in another unit is the same gain.
    gain_info, value = _resolve_gain(GainInfo(value=0.5), "500 mK/Jy")

    assert gain_info.value == pytest.approx(0.5, rel=1e-12)
    assert value == pytest.approx(0.5, rel=1e-12)


def test_resolve_gain_another_value_raises():
    with pytest.raises(
        ValueError, match=r"converted with a gain of 0\.5 K/Jy, not 0\.6"
    ):
        _resolve_gain(GainInfo(value=0.5), 0.6)


def test_gain_info_of_an_antenna_gain_with_mjd():
    # The date of the calibrator goes with the gain.
    assert _gain_info(_antenna_gain(mjd=60765.9201)).mjd == 60765.9201


def test_gain_info_of_an_antenna_gain_with_mean_elevation():
    # The elevation of the calibrator goes with the gain.
    info = _gain_info(_antenna_gain(mean_elevation=35.0))

    assert info.mean_elevation == 35.0


def test_gain_info_of_an_antenna_gain_with_frequency():
    # The frequency of the calibrator goes with the gain, and so does the solid angle
    # of its beam, a number that a map read from a FITS file can still use.
    antenna = _antenna_gain(frequency=150.0)
    info = _gain_info(antenna)

    assert info.frequency == 150.0
    assert info.beam_area == antenna.beam_area
    assert isinstance(info.beam_area, float)


# -----------------------------------------------------------------------------
# _resolve_frequency
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "current, gain, expected",
    [
        (None, None, None),
        (90.0, None, 90.0),  # data without a gain keep their frequency
        (None, GainInfo(value=0.03), None),  # a gain without a frequency
        (None, GainInfo(value=0.03, frequency=90.0), 90.0),  # that of the gain
        (90.0, GainInfo(value=0.03, frequency=90.0), 90.0),
    ],
)
def test_resolve_frequency(current, gain, expected):
    assert _resolve_frequency(current, gain) == expected


def test_resolve_frequency_of_another_band_raises():
    # A gain of another band would give a wrong flux density.
    with pytest.raises(ValueError, match=r"150 GHz, but the gain was measured at 90"):
        _resolve_frequency(150.0, GainInfo(value=0.03, frequency=90.0))
