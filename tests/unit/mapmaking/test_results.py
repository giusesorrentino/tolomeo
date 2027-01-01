import numpy as np
import pytest
from pydantic import ValidationError

from tests.common import DEC0, RA0, round_beam
from tolomeo._lib.units import _ARCSEC_PER_RAD
from tolomeo.calibration import AntennaGain
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import MapResult, Observation, SolverInfo

GEOMETRY = MapGeometry(nx=4, ny=3, pixel_size=10.0, center=(RA0, DEC0))
SHAPE = (3, 4)  # (ny, nx)


def _map_result(**kwargs):
    """A valid MapResult, with the given fields replaced."""
    fields = {
        "image": np.zeros(SHAPE),
        "hits": np.ones(SHAPE, dtype=np.int64),
        "geometry": GEOMETRY,
        "solver": SolverInfo(name="cg", n_iter=3, residual=1e-4),
        "weights": np.ones(SHAPE),
    }
    return MapResult(**(fields | kwargs))


# -----------------------------------------------------------------------------
# MapResult
# -----------------------------------------------------------------------------


def test_map_result_defaults():
    result = _map_result(weights=None)

    assert result.weights is None
    assert result.error is None
    assert result.noise_sims is None
    assert result.solver.converged
    assert result.unit is None
    assert result.observation == Observation()


@pytest.mark.parametrize("name", ["image", "hits", "weights", "error"])
def test_map_result_wrong_shape_raises(name):
    # Check that the maps must have the shape (ny, nx) of the geometry, not (nx, ny).
    wrong = np.zeros(SHAPE[::-1], dtype=np.int64 if name == "hits" else float)

    with pytest.raises(ValueError, match=rf"`{name}` must have shape"):
        _map_result(**{name: wrong})


def test_map_result_without_solver_raises():
    # The solver has no default: a map must say which solver made it.
    with pytest.raises(ValidationError, match=r"solver"):
        MapResult(
            image=np.zeros(SHAPE),
            hits=np.ones(SHAPE, dtype=np.int64),
            geometry=GEOMETRY,
        )


@pytest.mark.parametrize("name", ["CG", "gc"])
def test_solver_info_invalid_name_raises(name):
    with pytest.raises(ValidationError, match=r"name"):
        SolverInfo(name=name, n_iter=3, residual=1e-4)


@pytest.mark.parametrize("name", ["n_iter", "mjd", "error_sims"])
def test_map_result_refuses_the_fields_of_its_parts(name):
    # Ignored without a word, a map would lose the value: they belong to the solver, the
    # observation and the simulations.
    with pytest.raises(ValidationError, match=name):
        _map_result(**{name: 3})


def test_map_result_is_frozen():
    with pytest.raises(ValidationError):
        _map_result().unit = "K"


# -----------------------------------------------------------------------------
# MapResult.to
# -----------------------------------------------------------------------------


def test_map_result_to_mk():
    # Check that the image is multiplied by the factor and the weights, an inverse
    # variance, divided by its square; the original map does not change.
    result = _map_result(
        image=np.full(SHAPE, 2.0), weights=np.full(SHAPE, 4.0), unit="K"
    )

    converted = result.to("mK")

    np.testing.assert_allclose(converted.image, 2000.0)
    np.testing.assert_allclose(converted.weights, 4e-6)
    assert converted.unit == "mK"
    np.testing.assert_array_equal(converted.hits, result.hits)
    np.testing.assert_allclose(result.image, 2.0)
    np.testing.assert_allclose(result.weights, 4.0)
    assert result.unit == "K"


def test_map_result_to_round_trip():
    image = np.arange(12.0).reshape(SHAPE)
    result = _map_result(image=image, unit="K")

    back = result.to("uK").to("K")

    np.testing.assert_allclose(back.image, image)
    np.testing.assert_allclose(back.weights, result.weights)
    assert back.unit == "K"


def test_map_result_to_converts_the_error():
    # The error is in the units of the image: K to mJy/beam with 0.05 K/Jy is 2e4.
    result = _map_result(error=np.full(SHAPE, 3e-3), unit="K")

    converted = result.to("mJy/beam", gain=0.05)

    np.testing.assert_allclose(converted.error, 60.0, rtol=1e-12)
    np.testing.assert_allclose(result.error, 3e-3)
    assert _map_result(unit="K").to("mK").error is None


def test_map_result_to_without_weights():
    assert _map_result(weights=None, unit="K").to("mK").weights is None


@pytest.mark.parametrize("gain", [0.5, "0.5 K/Jy", "500 mK/Jy"])
def test_map_result_to_jy_per_beam(gain):
    # Check S = T_A / G: with a gain of 0.5 K/Jy, 1 K is 2 Jy/beam, and the weights
    # scale as the inverse square of the factor.
    result = _map_result(image=np.ones(SHAPE), unit="K")

    converted = result.to("Jy/beam", gain=gain)

    np.testing.assert_allclose(converted.image, 2.0, rtol=1e-12)
    np.testing.assert_allclose(converted.weights, result.weights / 4, rtol=1e-12)
    assert converted.unit == "Jy beam-1"


def test_map_result_to_brightness_temperature():
    # T_b = 7.48 T_A* with the gain of 15 December at 90 GHz; the weights, an inverse
    # variance, scale as the inverse square, and the scale goes with the copy.
    gain = AntennaGain(value=0.0603, beam=round_beam(379.0))
    result = _map_result(
        image=np.ones(SHAPE), unit="K", temperature_type="antenna", frequency=90.0
    )

    converted = result.to("K", gain=gain, temperature_type="brightness")

    np.testing.assert_allclose(converted.image, 7.4806, rtol=1e-4)
    np.testing.assert_allclose(converted.weights, result.weights / 7.4806**2, rtol=1e-4)
    assert converted.temperature_type == "brightness"
    assert converted.to("mJy/beam").temperature_type is None


def test_map_result_to_keeps_or_drops_the_scale():
    # A prefix keeps the scale, a flux density per beam has none, and coming back from it
    # gives T_A*, with the values of the start.
    gain = AntennaGain(value=0.0603, beam=round_beam(379.0))
    antenna = _map_result(
        image=np.ones(SHAPE), unit="K", temperature_type="antenna", frequency=90.0
    )

    brightness = antenna.to("K", gain=gain, temperature_type="brightness")
    flux = brightness.to("mJy/beam")
    back = flux.to("K")

    assert brightness.to("mK").temperature_type == "brightness"
    assert flux.temperature_type is None
    assert back.temperature_type == "antenna"
    np.testing.assert_allclose(back.image, 1.0, rtol=1e-12)


def test_map_result_to_brightness_with_the_frequency_of_the_gain():
    # A map made before FREQ existed takes the frequency of the gain, and keeps it:
    # the map written after the conversion has FREQ.
    gain = AntennaGain(value=0.0603, frequency=90.0, beam=round_beam(379.0))
    result = _map_result(image=np.ones(SHAPE), unit="K")

    converted = result.to("K", gain=gain, temperature_type="brightness")

    np.testing.assert_allclose(converted.image, 7.4806, rtol=1e-4)
    assert converted.frequency == 90.0


def test_map_result_to_jy_per_pixel_sums_to_the_flux_density():
    # A point source of 3 Jy in a Gaussian beam of sigma 6 arcsec, on pixels of 2
    # arcsec: in Jy/pixel the map sums to 3 Jy; in MJy/sr it is S / Omega_B.
    sigma, pixel, flux = 6.0, 2.0, 3.0
    geometry = MapGeometry(nx=64, ny=64, pixel_size=pixel, center=(RA0, DEC0))
    y, x = (np.mgrid[:64, :64] - 31.5) * pixel
    image = flux * np.exp(-(x**2 + y**2) / (2 * sigma**2))
    gain = AntennaGain(value=0.03, beam=round_beam(2 * np.pi * sigma**2))
    result = MapResult(
        image=image,
        hits=np.ones((64, 64), dtype=np.int64),
        geometry=geometry,
        solver=SolverInfo(name="cg", n_iter=1, residual=0.0),
        unit="Jy/beam",
        gain=gain,
    )

    per_pixel = result.to("Jy/pixel")
    per_sr = result.to("MJy/sr")

    assert per_pixel.image.sum() == pytest.approx(flux, rel=1e-6)
    assert per_pixel.unit == "Jy pix-1"
    beam_sr = 2 * np.pi * sigma**2 / _ARCSEC_PER_RAD**2
    np.testing.assert_allclose(per_sr.image, image / beam_sr / 1e6, rtol=1e-9)


def test_map_result_to_brightness_without_frequency_raises():
    gain = AntennaGain(value=0.0603, beam=round_beam(379.0))
    with pytest.raises(ValueError, match=r"frequency of the data"):
        _map_result(unit="K").to("K", gain=gain, temperature_type="brightness")


def test_map_result_to_jy_per_beam_without_gain_raises():
    with pytest.raises(ValueError, match="requires the antenna `gain`"):
        _map_result(unit="K").to("Jy/beam")


def test_map_result_from_jy_per_beam():
    # Check that the conversion works in the other direction too.
    result = _map_result(image=np.ones(SHAPE), unit="mJy/beam")

    back = result.to("mK", gain=0.5).to("mJy/beam", gain=0.5)

    np.testing.assert_allclose(back.image, 1.0)
    assert back.unit == "mJy beam-1"


@pytest.mark.parametrize(
    ("unit", "target", "match"),
    [
        (None, "mK", "not known"),
        ("K", "blah", "did not parse"),
        ("K", "Jy", "not convertible"),  # a flux density of a map is per beam
        ("K", "s", "not convertible"),
        ("rad", "K", "antenna_temperature"),  # a map of a TOD that was not calibrated
    ],
)
def test_map_result_to_invalid_raises(unit, target, match):
    with pytest.raises(ValueError, match=match):
        _map_result(unit=unit).to(target)


@pytest.mark.parametrize("gain", [0.0, "-0.5 K/Jy"])
def test_map_result_to_non_positive_gain_raises(gain):
    with pytest.raises(ValueError, match="greater than 0"):
        _map_result(unit="K").to("mJy/beam", gain=gain)


def test_map_result_gain_field_is_an_antenna_gain():
    # The field holds an AntennaGain, not the argument of to().
    assert _map_result().gain is None
    with pytest.raises(ValidationError):
        _map_result(gain=0.5)


def test_map_result_to_stores_the_gain():
    # The gain of the conversion is stored, and a conversion without a gain keeps it.
    converted = _map_result(unit="K").to("Jy/beam", gain=0.5)

    assert converted.gain == AntennaGain(value=0.5)
    assert converted.to("mJy/beam").gain == converted.gain


def test_map_result_to_back_to_kelvin_with_the_stored_gain():
    result = _map_result(image=np.ones(SHAPE), unit="K")

    back = result.to("mJy/beam", gain=0.5).to("K")

    np.testing.assert_allclose(back.image, 1.0, rtol=1e-12)
    np.testing.assert_allclose(back.weights, result.weights, rtol=1e-12)


def test_map_result_to_another_gain_recalibrates():
    # A gain found wrong, corrected without making the map again: back to K with the
    # gain of the map, on with the new one. The weights follow the image.
    result = _map_result(image=np.ones(SHAPE), unit="K")
    converted = result.to("Jy/beam", gain=0.5)

    with pytest.warns(RuntimeWarning, match="converted with a gain of 0.5 K/Jy"):
        corrected = converted.to("Jy/beam", gain=0.25)
    with pytest.warns(RuntimeWarning, match="converted with a gain of 0.5 K/Jy"):
        back = converted.to("K", gain=0.6)

    np.testing.assert_allclose(corrected.image, 4.0, rtol=1e-12)
    np.testing.assert_allclose(corrected.weights, result.weights / 16, rtol=1e-12)
    assert corrected.gain.value == 0.25
    np.testing.assert_allclose(back.image, 1.0, rtol=1e-12)


def test_map_result_to_the_effective_gain_of_a_smoothed_map():
    # A map in Jy/beam smoothed to a beam twice as large: the effective gain is half,
    # and the flux per beam doubles, D Omega_1 / Omega_0.
    gain = AntennaGain(value=0.06, beam=round_beam(379.0))
    effective = AntennaGain(value=0.03, beam=round_beam(758.0))
    smoothed = _map_result(image=np.ones(SHAPE), unit="Jy/beam", gain=gain)

    with pytest.warns(RuntimeWarning, match="converted with a gain of 0.06 K/Jy"):
        converted = smoothed.to("Jy/beam", gain=effective)

    np.testing.assert_allclose(converted.image, 2.0, rtol=1e-12)
    assert converted.gain == effective


def test_map_result_to_keeps_the_mjd():
    observation = Observation(mjd=60765.9201)
    result = _map_result(unit="K", observation=observation)

    assert result.to("mK").observation == observation
