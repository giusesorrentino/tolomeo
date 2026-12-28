import numpy as np
import pytest
from scipy.constants import au, c, h, k

from tests.common import binned_map, model_params, square_geometry, synthetic_map
from tolomeo._lib.units import _ARCSEC_PER_RAD
from tolomeo.calibration import (
    antenna_gain,
    brightness_temperature,
    planet_flux,
    planet_gain,
)
from tolomeo.calibration._planetary import (
    _BAND_TOLERANCE,
    _BRIGHTNESS,
    _brightness_error,
    _planck,
)
from tolomeo.coordinates._ephemeris import body_ephemeris
from tolomeo.instrument import Bandpass
from tolomeo.mapmaking import MapResult, Observation, SolverInfo

MJD = 60600.9


# -----------------------------------------------------------------------------
# flux density
# -----------------------------------------------------------------------------


def test_planck_tends_to_rayleigh_jeans():
    # At low frequency, B = 2 k nu^2 T / c^2.
    nu, temperature = 1e9, 1000.0

    assert _planck(nu, temperature) == pytest.approx(
        2 * k * nu**2 * temperature / c**2, rel=1e-4
    )


def test_brightness_temperature():
    # Check that Mars scales with its distance from the Sun and Uranus does not.
    assert brightness_temperature("mars", 1.524, 90.0) == pytest.approx(206.8)
    assert brightness_temperature("Mars", 1.381, 90.0) == pytest.approx(
        206.8 * np.sqrt(1.524 / 1.381)
    )
    assert brightness_temperature("uranus", 19.0) == pytest.approx(
        brightness_temperature("uranus", 25.0)
    )


def test_brightness_temperature_without_model_raises():
    with pytest.raises(ValueError, match="pass `t_b`"):
        brightness_temperature("saturn", 9.5)


def test_brightness_temperature_at_the_pivot_is_t0():
    # The power law is written around its pivot: there it gives t0, at any distance
    # for a body with beta = 0.
    for body in ("venus", "jupiter", "uranus", "neptune"):
        model = _BRIGHTNESS[body]
        assert brightness_temperature(body, 7.0, model.pivot) == pytest.approx(model.t0)


def test_brightness_temperature_follows_the_power_law():
    # Uranus falls with the frequency: the values of the absolute fit of Planck at 90
    # and 217 GHz, the second also with its unit.
    assert brightness_temperature("uranus", 19.0, 90.0) == pytest.approx(
        124.48, abs=0.01
    )
    assert brightness_temperature("uranus", 19.0, 217.0) == pytest.approx(
        98.26, abs=0.01
    )
    assert brightness_temperature("uranus", 19.0, "0.217 THz") == pytest.approx(
        brightness_temperature("uranus", 19.0, 217.0)
    )


@pytest.mark.parametrize(
    "body, frequency",
    [
        ("uranus", 300.0),
        ("uranus", 50.0),
        ("mars", 300.0),
        ("mars", 69.0),
        ("venus", 30.0),
        ("venus", 230.0),
    ],
)
def test_brightness_temperature_out_of_its_range_raises(body, frequency):
    # Beyond 217 GHz the fit of Planck says nothing; below 70 GHz it is extrapolated
    # too far. The fit of Venus says nothing out of the bands of CLASS.
    with pytest.raises(ValueError, match=r"holds between .* pass `t_b`"):
        brightness_temperature(body, 1.5, frequency)


@pytest.mark.parametrize("body", ["mars", "jupiter", "uranus", "neptune"])
def test_brightness_temperature_covers_the_band_of_mistral(body):
    # The models of Mars and of the giants are extrapolated down to 70 GHz, below the
    # band of MISTRAL (80 to 98 GHz at half power), and hold at its default centre.
    for frequency in (70.0, 89.39):
        assert np.isfinite(brightness_temperature(body, 1.5, frequency))
    assert brightness_temperature(body, 1.5) == brightness_temperature(body, 1.5, 89.39)


def test_brightness_error_is_smallest_at_the_pivot():
    # sigma_T / T = sqrt((sigma_t0 / t0)^2 + ln^2(nu / pivot) sigma_alpha^2): the
    # error of t0 at the pivot, more away from it on both sides.
    model = _BRIGHTNESS["uranus"]
    at_pivot = _brightness_error("uranus", model.pivot)

    assert at_pivot == pytest.approx(model.sigma_t0 / model.t0)
    assert _brightness_error("uranus", 90.0) > at_pivot
    assert _brightness_error("uranus", 217.0) > at_pivot
    assert _brightness_error("uranus", 90.0) == pytest.approx(0.0105, abs=1e-4)
    assert _brightness_error("uranus", "90 GHz") == _brightness_error("uranus", 90.0)


def test_brightness_temperature_of_mars_follows_its_spectral_index():
    # The 206.8 K of Ulich at 90 GHz, times (217 / 90)^0.04493 of the fit of Planck.
    assert brightness_temperature("mars", 1.524, 217.0) == pytest.approx(
        215.14, abs=0.01
    )


def test_brightness_error_of_mars_is_its_five_percent():
    assert _brightness_error("mars", 90.0) == pytest.approx(0.05)


# absolute Rayleigh-Jeans temperatures of Venus of CLASS (Dahal et al. 2021, 2023):
# frequency in GHz, temperature and its error in K
_VENUS_CLASS = [
    (38.8, 432.3, 2.8),
    (93.7, 355.6, 1.3),
    (147.9, 317.9, 1.7),
    (217.5, 294.7, 1.9),
]


@pytest.mark.parametrize("frequency, t_rj, sigma_rj", _VENUS_CLASS)
def test_brightness_temperature_of_venus_passes_through_class(
    frequency, t_rj, sigma_rj
):
    # The power law passes within 2 sigma through each band of CLASS, made
    # thermodynamic: T = x / ln(1 + x / T_RJ), with x = h nu / k. The largest pull is
    # about 1.4 sigma, at 147.9 GHz.
    x = h * frequency * 1e9 / k
    t = x / np.log1p(x / t_rj)

    assert brightness_temperature("venus", 0.72, frequency) == pytest.approx(
        t, abs=2 * sigma_rj
    )


def test_brightness_temperature_of_venus_at_90_ghz():
    # The value of the docstring, with the 0.3% error of the fit at 90 GHz.
    assert brightness_temperature("venus", 0.72, 90.0) == pytest.approx(
        360.64, abs=0.01
    )
    assert _brightness_error("venus", 90.0) == pytest.approx(0.0033, abs=1e-4)


def test_planet_flux_of_uranus():
    # Check the flux density against the formula written here, with the diameter of
    # the ephemeris and the default frequency (the centre of the band of MISTRAL),
    # and that Uranus is a few jansky of about 3.7 arcsec.
    nu, t_b, t_cmb = 89.39e9, 120.0, 2.72548  # T_CMB of Fixsen 2009

    flux, diameter, t_b_used = planet_flux("uranus", MJD, t_b=t_b)

    theta = body_ephemeris("uranus", MJD).diameter

    def planck(temperature):
        return 2 * h * nu**3 / c**2 / np.expm1(h * nu / (k * temperature))

    expected = np.pi * theta**2 / 4 * (planck(t_b) - planck(t_cmb)) / 1e-26
    assert flux == pytest.approx(expected, rel=1e-12)
    assert diameter == pytest.approx(theta * _ARCSEC_PER_RAD)
    assert t_b_used == t_b
    assert 6 < flux < 9
    assert 3.3 < diameter < 4.1


def test_venus_has_the_radius_of_class():
    # The disc of Venus is the one of the temperatures of CLASS, 6120 km in radius
    # (surface and atmosphere), not the 6051.8 km of its surface.
    track = body_ephemeris("venus", MJD)
    radius = 6120.0 / (float(track.distance) * au / 1e3)

    assert float(track.diameter) == pytest.approx(2 * np.arcsin(radius), rel=1e-12)


def test_planet_flux_takes_the_temperature_at_its_frequency():
    # At 150 GHz the flux density is that of the temperature of Uranus at 150 GHz,
    # about 13% below the one at 90 GHz.
    sun_distance = float(body_ephemeris("uranus", MJD).sun_distance)
    t_b = brightness_temperature("uranus", sun_distance, 150.0)

    flux, _, t_b_used = planet_flux("uranus", MJD, frequency=150.0)

    expected, _, _ = planet_flux("uranus", MJD, frequency=150.0, t_b=t_b)
    assert flux == pytest.approx(expected)
    assert t_b_used == pytest.approx(t_b)
    assert t_b < 0.9 * brightness_temperature("uranus", sun_distance, 90.0)


def test_antenna_gain_takes_the_time_and_the_elevation_of_the_map():
    # The MJD and the mean elevation of the map go with the gain; planet_gain then
    # puts the MJD it was given, the one of the ephemeris, and keeps the elevation.
    flux, diameter, _ = planet_flux("uranus", MJD)
    image = synthetic_map(model_params(0.03 * flux), diameter)
    sky_map = MapResult(
        image=image,
        hits=np.full(image.shape, 100, dtype=np.int64),
        geometry=square_geometry(64, 2.0),
        solver=SolverInfo(name="cg", n_iter=1, residual=0.0),
        weights=np.ones(image.shape),
        unit="K",
        observation=Observation(mjd=MJD - 0.01, mean_elevation=52.5),
    )

    result = antenna_gain(sky_map, 20.0)
    planet = planet_gain(sky_map, "uranus", MJD)

    assert result.mjd == MJD - 0.01
    assert result.mean_elevation == 52.5
    assert planet.mjd == MJD
    assert planet.mean_elevation == 52.5
    assert "elevation 52.5 deg" in str(planet)
    # the frequency: none for a flux density given without it, the one of the model
    # for a planet (89.39 GHz by default), and any unit of frequency
    assert result.frequency is None
    assert planet.frequency == 89.39
    assert antenna_gain(sky_map, 20.0, frequency="0.15 THz").frequency == 150.0


def _log_slope(body, t_b, frequency=89.39, step=1e-4):
    """
    d ln S / d ln T_B of the flux density of planet_flux, by central differences: the
    factor between the relative error of T_B and that of the gain.
    """
    up, _, _ = planet_flux(body, MJD, frequency=frequency, t_b=t_b * (1 + step))
    down, _, _ = planet_flux(body, MJD, frequency=frequency, t_b=t_b * (1 - step))
    flux, _, _ = planet_flux(body, MJD, frequency=frequency, t_b=t_b)
    return (up - down) / (2 * step * flux)


def test_planet_gain_of_a_synthetic_uranus():
    # Check the whole chain: the flux density and diameter of Uranus at MJD, the fit,
    # and the error of its model at the default frequency.
    gain = 0.03
    flux, diameter, t_b = planet_flux("uranus", MJD)
    image = synthetic_map(model_params(gain * flux), diameter)

    result = planet_gain(binned_map(image, 2.0, 0.005), "uranus", MJD)

    assert abs(result.value - gain) < 4 * result.stat_error
    # the error of the model of T_B, through the flux density: about 1.03 times the
    # relative one at 89.39 GHz, for the CMB behind the planet and the Planck function
    slope = _log_slope("uranus", t_b)
    assert slope == pytest.approx(1.027, abs=0.001)
    assert result.model_error == pytest.approx(
        _brightness_error("uranus", 89.39) * slope * result.value
    )
    assert result.source.flux == pytest.approx(flux)
    assert result.source.diameter == pytest.approx(diameter)
    assert result.source.t_b == pytest.approx(t_b)
    # the error of the model, in K, goes with the temperature
    expected = _brightness_error("uranus", 89.39) * t_b
    assert result.source.t_b_error == pytest.approx(expected)
    assert result.source.name == "uranus"
    assert result.mjd == MJD
    assert "Gain:" in str(result)
    assert f"(T_B {t_b:.2f} K)" in str(result)


def test_planet_gain_at_another_frequency():
    # A frequency given as a string goes to the model and to its error.
    gain = 0.03
    flux, diameter, t_b = planet_flux("uranus", MJD, frequency="150 GHz")
    image = synthetic_map(model_params(gain * flux), diameter)

    result = planet_gain(
        binned_map(image, 2.0, 0.005), "uranus", MJD, frequency="150 GHz"
    )

    assert result.frequency == 150.0
    assert abs(result.value - gain) < 4 * result.stat_error
    assert result.model_error == pytest.approx(
        _brightness_error("uranus", 150.0)
        * _log_slope("uranus", t_b, 150.0)
        * result.value
    )


def test_planet_gain_temperature_error_in_kelvin():
    # A temperature of 130 K with an error of 2.6 K: 2% of it, through the flux density.
    gain = 0.03
    flux, diameter, _ = planet_flux("uranus", MJD, t_b=130.0)
    image = synthetic_map(model_params(gain * flux), diameter)

    result = planet_gain(
        binned_map(image, 2.0, 0.005), "uranus", MJD, t_b=130.0, t_b_error=2.6
    )

    expected = 2.6 / 130.0 * _log_slope("uranus", 130.0) * result.value
    assert result.model_error == pytest.approx(expected)
    assert result.source.t_b == 130.0
    assert result.source.t_b_error == 2.6


def test_planet_gain_given_temperature_without_error():
    # A temperature given without its error: the error of the gain is not known.
    flux, diameter, _ = planet_flux("uranus", MJD, t_b=130.0)
    image = synthetic_map(model_params(0.03 * flux), diameter)

    result = planet_gain(binned_map(image, 2.0, 0.005), "uranus", MJD, t_b=130.0)

    assert result.model_error is None
    assert result.source.t_b_error is None


def test_planet_gain_negative_temperature_error_raises():
    flux, diameter, _ = planet_flux("uranus", MJD, t_b=130.0)
    sky_map = binned_map(synthetic_map(model_params(0.03 * flux), diameter), 2.0, 0.005)

    with pytest.raises(ValueError, match="t_b_error"):
        planet_gain(sky_map, "uranus", MJD, t_b=130.0, t_b_error=-2.6)


# -----------------------------------------------------------------------------
# over a band
# -----------------------------------------------------------------------------

# a band like the one of MISTRAL (half power about 82-97 GHz), within the 70 GHz of the
# models, and one so narrow that it is a single frequency
_BAND_FREQUENCY = np.linspace(72.0, 108.0, 181)
_BAND = Bandpass(
    frequency=_BAND_FREQUENCY,
    efficiency=np.exp(-0.5 * ((_BAND_FREQUENCY - 89.4) / 6.0) ** 2),
)
_NARROW = Bandpass(
    frequency=np.array([89.38, 89.39, 89.40]), efficiency=np.array([0.0, 1.0, 0.0])
)


@pytest.mark.parametrize("t_b", [None, 120.0])
def test_planet_flux_narrow_band_is_a_single_frequency(t_b):
    band = planet_flux("uranus", MJD, frequency=_NARROW, t_b=t_b)
    single = planet_flux("uranus", MJD, frequency=89.39, t_b=t_b)

    assert band == pytest.approx(single, rel=1e-12)


@pytest.mark.parametrize("t_b", [None, 120.0])
def test_planet_flux_over_a_band_averages_the_single_frequencies(t_b):
    # The flux density over the band is the average, weighted as for a compact
    # source, of the flux densities at its frequencies, each with the temperature of
    # the model there (or t_b at all of them). The temperature returned is the one at
    # the centre.
    flux, diameter, t_b_used = planet_flux("uranus", MJD, frequency=_BAND, t_b=t_b)

    def single(nu):
        return np.array(
            [planet_flux("uranus", MJD, frequency=f, t_b=t_b)[0] for f in nu]
        )

    at_center = planet_flux("uranus", MJD, frequency=_BAND.center, t_b=t_b)
    assert flux == pytest.approx(_BAND.average(single), rel=1e-12)
    assert diameter == at_center[1]
    assert t_b_used == pytest.approx(at_center[2])


def test_planet_flux_band_out_of_the_model_raises():
    # The model must hold where the band has its weight: here 8% of it is below 70
    # GHz, more than _BAND_TOLERANCE. With t_b the model is not used.
    band = Bandpass(
        frequency=np.array([60.0, 80.0, 100.0]), efficiency=np.array([0.2, 1.0, 0.2])
    )

    with pytest.raises(ValueError, match=r"holds between 70 and 217 GHz, but 8\.3e-02"):
        planet_flux("uranus", MJD, frequency=band)
    assert planet_flux("uranus", MJD, frequency=band, t_b=120.0)[0] > 0


@pytest.mark.parametrize("throughput_exponent", [-2.0, 0.0])
def test_planet_flux_band_tails_out_of_the_model_are_left_out(throughput_exponent):
    # The tails of a measured band below 70 GHz, of a weight under _BAND_TOLERANCE,
    # are left out: the flux density is the one of the band without them, with the
    # same throughput.
    frequency = np.linspace(50.0, 110.0, 301)
    efficiency = np.exp(-0.5 * ((frequency - 89.4) / 6.0) ** 2)
    band = Bandpass(
        frequency=frequency,
        efficiency=efficiency,
        throughput_exponent=throughput_exponent,
    )
    inside = frequency >= 70.0
    cut = Bandpass(
        frequency=frequency[inside],
        efficiency=efficiency[inside],
        throughput_exponent=throughput_exponent,
    )
    assert 0 < band.average(lambda nu: nu < 70.0) < _BAND_TOLERANCE

    flux, _, _ = planet_flux("uranus", MJD, frequency=band)

    expected, _, _ = planet_flux("uranus", MJD, frequency=cut)
    assert flux == pytest.approx(expected, rel=1e-12)


def test_planet_flux_band_beyond_the_model_where_it_sees_nothing():
    # Below 70 GHz the efficiency is zero: the model is not called there.
    band = Bandpass(
        frequency=np.array([60.0, 80.0, 90.0, 100.0]),
        efficiency=np.array([0.0, 0.5, 1.0, 0.5]),
    )

    assert planet_flux("uranus", MJD, frequency=band)[0] > 0


def test_planet_gain_over_a_band():
    # A synthetic Uranus with the flux density over the band: the fit finds the gain,
    # which keeps the band itself, so that a conversion with it is over the band too.
    gain = 0.03
    flux, diameter, t_b = planet_flux("uranus", MJD, frequency=_BAND)
    image = synthetic_map(model_params(gain * flux), diameter)

    result = planet_gain(binned_map(image, 2.0, 0.005), "uranus", MJD, frequency=_BAND)

    assert abs(result.value - gain) < 4 * result.stat_error
    assert result.frequency is _BAND
    assert result.source.flux == pytest.approx(flux)
    assert result.source.t_b == pytest.approx(t_b)
