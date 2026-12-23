import numpy as np
import pytest

from tests.common import MJD_START, SAMPLE_RATE, round_beam
from tolomeo.calibration import AntennaGain
from tolomeo.scan import TimeOrderedData


def _tod(n_samples=10, n_det=2):
    """A TOD whose signal is the sample index, in two subscans of equal length."""
    signal = np.repeat(np.arange(n_samples, dtype=float)[:, None], n_det, axis=1)
    return TimeOrderedData(
        signal=signal,
        time=MJD_START + np.arange(n_samples) / SAMPLE_RATE / 86400,
        flags=np.ones(n_samples, dtype=bool),
        segments=np.array([0, n_samples // 2, n_samples], dtype=np.int64),
    )


def test_tod_default_unit_is_rad():
    # The raw TOD of MISTRAL is the phase of the KIDs.
    assert _tod().unit == "rad"


# -----------------------------------------------------------------------------
# sample_rate
# -----------------------------------------------------------------------------


def test_sample_rate():
    # Check that the sampling frequency comes from the time step, in Hz. A MJD of
    # ~60000 days in float64 resolves about 1 microsecond, so the rate computed from
    # steps of 4 ms is exact only to ~1e-3.
    assert np.isclose(_tod().sample_rate, SAMPLE_RATE, rtol=1e-3)


def test_sample_rate_ignores_gaps():
    # Check that the median time step is not moved by one gap between subscans.
    tod = _tod(20)
    tod.time[10:] += 5.0 / 86400

    assert np.isclose(tod.sample_rate, SAMPLE_RATE, rtol=1e-3)


# -----------------------------------------------------------------------------
# select
# -----------------------------------------------------------------------------


def test_select_keeps_the_masked_samples():
    tod = _tod()
    mask = np.zeros(10, dtype=bool)
    mask[[1, 2, 7]] = True

    selected = tod.select(mask)

    np.testing.assert_array_equal(selected.signal[:, 0], [1.0, 2.0, 7.0])
    assert selected.time.shape == (3,)
    assert selected.flags.shape == (3,)


def test_select_moves_the_segments():
    # Check that the subscan boundaries follow the kept samples: two samples of the
    # first subscan and one of the second.
    tod = _tod()
    mask = np.zeros(10, dtype=bool)
    mask[[1, 2, 7]] = True

    selected = tod.select(mask)

    np.testing.assert_array_equal(selected.segments, [0, 2, 3])


def test_select_keeps_passband_and_unit():
    tod = _tod().model_copy(update={"passband": (1.0, 30.0), "unit": "K"})

    selected = tod.select(np.ones(10, dtype=bool))

    assert selected.passband == (1.0, 30.0)
    assert selected.unit == "K"


def test_select_non_boolean_mask_raises():
    with pytest.raises(TypeError):
        _tod().select(np.ones(10, dtype=int))


def test_select_wrong_shape_raises():
    with pytest.raises(ValueError):
        _tod().select(np.ones(9, dtype=bool))


# -----------------------------------------------------------------------------
# to
# -----------------------------------------------------------------------------


def _tod_in(unit):
    return _tod().model_copy(update={"unit": unit})


def test_tod_to_mk():
    # Check that only the signal is multiplied, the other arrays are shared, and the
    # original TOD does not change.
    tod = _tod_in("K")

    converted = tod.to("mK")

    np.testing.assert_allclose(converted.signal, 1000 * tod.signal)
    assert converted.unit == "mK"
    assert converted.time is tod.time
    assert converted.flags is tod.flags
    assert tod.unit == "K"
    np.testing.assert_array_equal(tod.signal, _tod().signal)


def test_tod_to_jy_per_beam():
    # S = T_A / G: with a gain of 0.5 K/Jy, 1 K is 2 Jy/beam.
    converted = _tod_in("K").to("Jy/beam", gain=0.5)

    np.testing.assert_allclose(converted.signal, 2 * _tod().signal, rtol=1e-12)
    assert converted.unit == "Jy beam-1"


@pytest.mark.parametrize(
    ("unit", "target", "match"),
    [
        (None, "mK", "not known"),
        ("K", "blah", "did not parse"),
        ("K", "s", "not convertible"),
        ("rad", "K", "antenna_temperature"),
    ],
)
def test_tod_to_invalid_raises(unit, target, match):
    with pytest.raises(ValueError, match=match):
        _tod_in(unit).to(target)


def test_tod_to_mrad():
    # A phase can still change its angular unit.
    np.testing.assert_allclose(_tod().to("mrad").signal, 1000 * _tod().signal)


@pytest.mark.parametrize("gain", [0.0, "-0.5 K/Jy"])
def test_tod_to_non_positive_gain_raises(gain):
    with pytest.raises(ValueError, match="greater than 0"):
        _tod_in("K").to("mJy/beam", gain=gain)


def test_tod_to_stores_the_gain():
    # The gain of the conversion is stored; a conversion that does not need a gain
    # keeps it, and a TOD never converted with a gain has none.
    converted = _tod_in("K").to("Jy/beam", gain="500 mK/Jy")

    assert converted.gain == AntennaGain(value=0.5)
    assert converted.to("mJy/beam").gain == converted.gain
    assert _tod_in("K").to("mK").gain is None
    assert _tod().gain is None


def test_tod_to_back_to_kelvin_with_the_stored_gain():
    # Going back to K without a gain uses the gain of the first conversion.
    tod = _tod_in("K")

    back = tod.to("mJy/beam", gain=0.5).to("K")

    np.testing.assert_allclose(back.signal, tod.signal, rtol=1e-12)
    assert back.unit == "K"


def test_tod_to_another_gain_recalibrates():
    # The same gain is accepted without a warning. Another one warns, and the TOD
    # goes back to K with the gain it was converted with: the temperatures do not
    # change, and the new gain is stored for the next conversion.
    tod = _tod_in("K")
    converted = tod.to("Jy/beam", gain=0.5)
    converted.to("K", gain="500 mK/Jy")

    with pytest.warns(RuntimeWarning, match="converted with a gain of 0.5 K/Jy"):
        back = converted.to("K", gain=0.6)

    np.testing.assert_allclose(back.signal, tod.signal, rtol=1e-12)
    assert back.gain == AntennaGain(value=0.6)


def test_tod_to_another_gain_in_jy_per_beam():
    # A gain found wrong, corrected on data in Jy/beam: D G / G'.
    converted = _tod_in("K").to("Jy/beam", gain=0.5)

    with pytest.warns(RuntimeWarning, match="converted with a gain of 0.5 K/Jy"):
        corrected = converted.to("Jy/beam", gain=0.25)

    np.testing.assert_allclose(corrected.signal, 2 * converted.signal, rtol=1e-12)
    assert corrected.gain.value == 0.25


# -----------------------------------------------------------------------------
# to: the temperature scale
# -----------------------------------------------------------------------------

# the gain of Uranus on 15 December 2024: 60.3 mK/Jy, with a beam of 379 arcsec2
GAIN_15DEC = AntennaGain(value=0.0603, beam=round_beam(379.0))


def _tod_in_antenna(frequency=90.0):
    """A TOD in K on the scale of the skydips, at ``frequency`` GHz."""
    return _tod().model_copy(
        update={"unit": "K", "temperature_type": "antenna", "frequency": frequency}
    )


def test_tod_to_brightness_temperature():
    # T_b = T_A* (1 / G) / (2 k nu^2 Omega_B / c^2): 7.48 times T_A* on 15 December.
    tod = _tod_in_antenna()

    converted = tod.to("K", gain=GAIN_15DEC, temperature_type="brightness")

    np.testing.assert_allclose(converted.signal, 7.4806 * tod.signal, rtol=1e-4)
    assert converted.unit == "K"
    assert converted.temperature_type == "brightness"
    assert converted.gain == GAIN_15DEC
    assert converted.frequency == 90.0


def test_tod_to_brightness_and_back():
    # Back to T_A* with the gain stored by the first conversion.
    tod = _tod_in_antenna()

    back = tod.to("mK", gain=GAIN_15DEC, temperature_type="brightness").to(
        "K", temperature_type="antenna"
    )

    np.testing.assert_allclose(back.signal, tod.signal, rtol=1e-12)
    assert back.temperature_type == "antenna"


def test_tod_to_keeps_or_drops_the_scale():
    # A prefix keeps the scale, a flux density per beam has none, and coming back
    # from it gives T_A*.
    tod = _tod_in_antenna().to("K", gain=GAIN_15DEC, temperature_type="brightness")

    assert tod.to("mK").temperature_type == "brightness"
    flux = tod.to("mJy/beam")
    assert flux.temperature_type is None
    assert flux.to("K").temperature_type == "antenna"


def test_tod_to_scale_of_a_flux_density_raises():
    with pytest.raises(ValueError, match=r"scale of a temperature"):
        _tod_in_antenna().to("mJy/beam", gain=GAIN_15DEC, temperature_type="brightness")


def test_tod_to_brightness_with_the_frequency_of_the_gain():
    # A TOD without a frequency takes the one of the gain, and keeps it.
    tod = _tod_in_antenna(frequency=None)
    gain = GAIN_15DEC.model_copy(update={"frequency": 90.0})

    converted = tod.to("K", gain=gain, temperature_type="brightness")

    np.testing.assert_allclose(converted.signal, 7.4806 * tod.signal, rtol=1e-4)
    assert converted.frequency == 90.0


def test_tod_to_with_a_gain_of_another_band_warns():
    # The gain of another band is used, and the TOD keeps its frequency.
    gain = GAIN_15DEC.model_copy(update={"frequency": 90.0})

    with pytest.warns(RuntimeWarning, match=r"gain of another band"):
        converted = _tod_in_antenna(frequency=150.0).to("mJy/beam", gain=gain)

    assert converted.frequency == 150.0


def test_tod_to_cmb_in_upper_case():
    # "CMB" is "cmb": the same signal, and the scale of the copy in lower case.
    tod = _tod_in_antenna()

    upper = tod.to("mK", gain=GAIN_15DEC, temperature_type="CMB")
    lower = tod.to("mK", gain=GAIN_15DEC, temperature_type="cmb")

    np.testing.assert_array_equal(upper.signal, lower.signal)
    assert upper.temperature_type == "cmb"


def test_tod_to_jy_per_pixel_raises():
    # A TOD has no pixels.
    with pytest.raises(ValueError, match=r"only a map has pixels"):
        _tod_in_antenna().to("Jy/pixel", gain=GAIN_15DEC)


def test_tod_to_brightness_without_frequency_raises():
    with pytest.raises(ValueError, match=r"frequency of the data"):
        _tod_in_antenna(frequency=None).to(
            "K", gain=GAIN_15DEC, temperature_type="brightness"
        )
