import numpy as np
import pytest
from scipy.constants import au, c, h, k

from tolomeo._lib.units import _ARCSEC_PER_RAD, _FWHM2SIGMA
from tolomeo.calibration import (
    AntennaGain,
    antenna_gain,
    brightness_temperature,
    planet_flux,
    planet_gain,
)
from tolomeo.calibration._planetary import (
    _BRIGHTNESS,
    _brightness_error,
    _find_peak,
    _model_map,
    _planck,
)
from tolomeo.coordinates._ephemeris import body_ephemeris
from tolomeo.map import BinnedMapResult, MapGeometry, MapResult

MJD = 60600.9


def _params(
    amplitude,
    x0=0.0,
    y0=0.0,
    fwhm_x=12.0,
    fwhm_y=12.0,
    phi=0.0,
    offset=0.0,
    eta=0.0,
    rho=3.0,
):
    """Parameters of _model_map by name: a round beam of 12 arcsec without halo."""
    return [amplitude, x0, y0, fwhm_x, fwhm_y, phi, offset, eta, rho]


def _grid(n, pixel):
    """Frequencies of an n x n grid of pixels of side ``pixel``, as _model_map wants."""
    freqs = np.fft.fftfreq(n, d=pixel)
    return np.meshgrid(freqs, freqs)


def _geometry(n, pixel):
    return MapGeometry(nx=n, ny=n, pixel_size=pixel, center=(0.0, 0.0))


def _binned_map(image, pixel, noise):
    """A binned map of ``image``, 100 samples of rms ``10 * noise`` in every pixel."""
    hits = np.full(image.shape, 100, dtype=np.int64)
    std = np.full(image.shape, 10 * noise)
    return BinnedMapResult(
        image=image, hits=hits, std=std, geometry=_geometry(image.shape[0], pixel)
    )


def _synthetic(params, diameter, pixel=2.0, n=64, noise=0.005, seed=1):
    """A map of _model_map with white noise of rms ``noise``."""
    kx, ky = _grid(n, pixel)
    rng = np.random.default_rng(seed)
    return _model_map(params, kx, ky, diameter, pixel) + noise * rng.standard_normal(
        (n, n)
    )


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
    assert brightness_temperature("mars", 1.524) == pytest.approx(206.8)
    assert brightness_temperature("Mars", 1.381) == pytest.approx(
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
    assert brightness_temperature("uranus", 19.0) == pytest.approx(124.48, abs=0.01)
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
        ("venus", 30.0),
        ("venus", 230.0),
    ],
)
def test_brightness_temperature_out_of_its_range_raises(body, frequency):
    # Beyond 217 GHz the fit of Planck says nothing; below 90 GHz it is extrapolated
    # too far. The fit of Venus says nothing out of the bands of CLASS.
    with pytest.raises(ValueError, match=r"holds between .* pass `t_b`"):
        brightness_temperature(body, 1.5, frequency)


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
    assert brightness_temperature("venus", 0.72) == pytest.approx(360.64, abs=0.01)
    assert _brightness_error("venus", 90.0) == pytest.approx(0.0033, abs=1e-4)


def test_planet_flux_of_uranus():
    # Check the flux density against the formula written here, with the diameter of
    # the ephemeris, and that Uranus is a few jansky of about 3.7 arcsec.
    nu, t_b, t_cmb = 90e9, 120.0, 2.72548  # T_CMB of Fixsen 2009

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


# -----------------------------------------------------------------------------
# model of the map
# -----------------------------------------------------------------------------


def test_model_map_of_a_point_source_peaks_at_its_amplitude():
    # With pixels much smaller than the beam, the peak is A, at the centre of the
    # pixel [n // 2, n // 2].
    kx, ky = _grid(400, 0.25)

    image = _model_map(_params(2.0), kx, ky, 0.0, 0.25)

    assert image.max() == pytest.approx(2.0, rel=1e-3)
    assert np.unravel_index(image.argmax(), image.shape) == (200, 200)


@pytest.mark.parametrize("diameter", [4.0, 10.0, 25.0])
def test_model_map_of_a_disc_is_diluted(diameter):
    # The peak of a uniform disc in a round Gaussian beam is A (1 - e^-x) / x, with
    # x = ln 2 (diameter / FWHM)^2.
    kx, ky = _grid(400, 0.25)
    x = np.log(2) * (diameter / 12.0) ** 2

    image = _model_map(_params(1.0), kx, ky, diameter, 0.25)

    assert image[200, 200] == pytest.approx((1 - np.exp(-x)) / x, rel=2e-3)


def test_model_map_pixels_lower_the_peak():
    # Pixels of 4 arcsec spread a point source in a beam of 12 arcsec: its peak is the
    # Gaussian averaged over the pixel, 0.950 of A.
    kx, ky = _grid(64, 4.0)

    image = _model_map(_params(1.0), kx, ky, 0.0, 4.0)

    assert image[32, 32] == pytest.approx(0.950, abs=0.002)


def test_model_map_with_a_halo_peaks_at_its_amplitude():
    # The core and the halo add to 1 at the centre: the peak of a point source is A
    # whatever the height of the halo.
    kx, ky = _grid(400, 0.25)

    image = _model_map(_params(2.0, eta=0.1, rho=4.0), kx, ky, 0.0, 0.25)

    assert image[200, 200] == pytest.approx(2.0, rel=1e-3)


def test_model_map_sums_to_the_solid_angle_of_the_beam():
    # A point source of A = 1 sums to the solid angle of the beam,
    # 2 pi [(1 - eta) sx sy + eta sh^2] with sh = rho sqrt(sx sy). The halo, 5% of the
    # peak but four times wider, carries almost half of it.
    pixel, eta, rho = 1.0, 0.05, 4.0
    sx, sy = 13.0 * _FWHM2SIGMA, 11.0 * _FWHM2SIGMA
    solid_angle = 2 * np.pi * ((1 - eta) * sx * sy + eta * rho**2 * sx * sy)
    kx, ky = _grid(256, pixel)

    params = _params(1.0, fwhm_x=13.0, fwhm_y=11.0, eta=eta, rho=rho)
    image = _model_map(params, kx, ky, 0.0, pixel)

    assert image.sum() * pixel**2 == pytest.approx(solid_angle, rel=1e-9)


# -----------------------------------------------------------------------------
# the source in the map
# -----------------------------------------------------------------------------


def test_find_peak_of_a_source_off_the_centre():
    # 30 arcsec right and 20 arcsec down of the origin of the model, the centre of
    # the pixel [32, 32]: with pixels of 2 arcsec, row 22 and column 47.
    image = _synthetic(_params(1.0, x0=30.0, y0=-20.0), 0.0)

    assert _find_peak(_binned_map(image, 2.0, 0.005), 12.0) == (22, 47)


def test_find_peak_ignores_a_hot_pixel():
    # A pixel three times as bright as the source: the beam dilutes it by about
    # 2 pi sigma^2 = 41 pixels, and the source wins.
    image = _synthetic(_params(1.0), 0.0)
    image[10, 50] = 3.0

    assert _find_peak(_binned_map(image, 2.0, 0.005), 12.0) == (32, 32)


def test_find_peak_skips_the_pixels_without_data():
    # NaN on a side of the map, as gls_map leaves where there are no hits, with a few
    # bright isolated pixels in it, as at a ragged edge: they have data under much
    # less than half of the beam, so they are not used, and the NaN do not spread.
    image = _synthetic(_params(1.0, x0=10.0, y0=6.0), 0.0)
    image[:, :10] = np.nan
    image[5::12, 2] = 5.0

    assert _find_peak(_binned_map(image, 2.0, 0.005), 12.0) == (35, 37)


def test_find_peak_of_a_map_without_data_raises():
    image = np.full((64, 64), np.nan)

    with pytest.raises(ValueError, match="no source to find"):
        _find_peak(_binned_map(image, 2.0, 0.005), 12.0)


# -----------------------------------------------------------------------------
# fit
# -----------------------------------------------------------------------------


def test_antenna_gain_recovers_a_synthetic_map():
    # A disc of 6 arcsec in an elliptical beam, with white noise: the fit returns the
    # gain, the beam and the position. The origin of the model is the centre of the
    # pixel [32, 32], 1 arcsec from the centre of the map along both axes.
    gain, flux, diameter = 0.03, 50.0, 6.0
    image = _synthetic(_params(gain * flux, 1.5, -1.0, 13.0, 11.0, 0.3, 0.2), diameter)

    result = antenna_gain(_binned_map(image, 2.0, 0.005), flux, diameter=diameter)

    assert abs(result.gain - gain) < 4 * result.gain_error
    assert result.gain_error < 0.01 * gain
    assert result.gain_model_error is None
    assert result.fwhm_major == pytest.approx(13.0, abs=0.1)
    assert result.fwhm_minor == pytest.approx(11.0, abs=0.1)
    # the angle of the model is in radians, the one of the result in degrees
    assert result.angle == pytest.approx(np.rad2deg(0.3), abs=np.rad2deg(0.02))
    assert result.x0 == pytest.approx(2.5, abs=0.05)
    assert result.y0 == pytest.approx(0.0, abs=0.05)
    assert result.offset == pytest.approx(0.2, abs=0.005)
    assert result.chi2_red == pytest.approx(1.0, abs=0.15)
    assert 0 < result.dilution < 1
    assert result.halo_height == pytest.approx(0.0, abs=0.01)


def test_antenna_gain_names_the_major_axis():
    # The same beam as fitted with the axes swapped: the major one is reported.
    image = _synthetic(_params(1.0, fwhm_x=10.0, fwhm_y=14.0), 0.0)

    result = antenna_gain(_binned_map(image, 2.0, 0.005), 30.0)

    assert result.fwhm_major == pytest.approx(14.0, abs=0.1)
    assert result.fwhm_minor == pytest.approx(10.0, abs=0.1)
    assert abs(abs(result.angle) - 90) < np.rad2deg(0.02)


def test_antenna_gain_recovers_a_halo():
    # A point source in a core of 13 x 11 arcsec under a halo 8% of the peak and 3.5
    # times wider: the fit returns the gain, the core and the halo.
    gain, flux = 0.03, 50.0
    params = _params(gain * flux, fwhm_x=13.0, fwhm_y=11.0, phi=0.3, eta=0.08, rho=3.5)
    image = _synthetic(params, 0.0)

    result = antenna_gain(_binned_map(image, 2.0, 0.005), flux)

    assert abs(result.gain - gain) < 4 * result.gain_error
    assert result.fwhm_major == pytest.approx(13.0, abs=0.2)
    assert result.fwhm_minor == pytest.approx(11.0, abs=0.2)
    assert result.halo_height == pytest.approx(0.08, abs=0.005)
    assert result.halo_fwhm == pytest.approx(3.5 * np.sqrt(13.0 * 11.0), rel=0.03)
    assert "Halo:" in str(result)
    # a flux density given, not the one of a planet: no temperature
    assert result.t_b is None
    assert "T_B" not in str(result)


def test_antenna_gain_of_a_source_off_the_centre():
    # The square of the fit is around the source, not around the centre of the map.
    # The position is from the centre of the map, 1 arcsec from the origin of the
    # model along both axes.
    gain, flux = 0.03, 50.0
    image = _synthetic(_params(gain * flux, 30.0, -20.0, 13.0, 11.0, 0.3), 0.0)

    result = antenna_gain(_binned_map(image, 2.0, 0.005), flux)

    assert abs(result.gain - gain) < 4 * result.gain_error
    assert result.fwhm_major == pytest.approx(13.0, abs=0.1)
    assert result.x0 == pytest.approx(31.0, abs=0.05)
    assert result.y0 == pytest.approx(-19.0, abs=0.05)


def test_antenna_gain_of_a_source_at_the_edge_raises():
    # Two pixels from the edge: no square of at least 3 pixels around the source.
    image = _synthetic(_params(1.0, x0=60.0), 0.0)

    with pytest.raises(ValueError, match="too close to the edge"):
        antenna_gain(_binned_map(image, 2.0, 0.005), 10.0)


def test_antenna_gain_without_room_for_a_halo_raises():
    # A square of 16 arcsec from the centre holds no halo 1.5 times wider than a
    # beam of 12 arcsec.
    image = _synthetic(_params(1.0), 0.0)

    with pytest.raises(ValueError, match="no room for a halo"):
        antenna_gain(_binned_map(image, 2.0, 0.005), 10.0, fit_radius=16.0)


def test_antenna_gain_with_a_halo_wider_than_the_square_raises():
    # A halo 8 times wider than the core in a square of 40 arcsec, which holds one
    # at most 3.3 times wider: the fit stops at the edge, where the halo is a level.
    image = _synthetic(_params(1.0, eta=0.1, rho=8.0), 0.0, n=128)

    with pytest.raises(ValueError, match="as wide as the fit window"):
        antenna_gain(_binned_map(image, 2.0, 0.005), 10.0, fit_radius=40.0)


def test_antenna_gain_of_a_map_in_mk_is_in_k_per_jy():
    gain, flux = 0.03, 20.0
    image = 1000 * _synthetic(_params(gain * flux), 0.0)
    hits = np.full(image.shape, 100, dtype=np.int64)
    sky_map = MapResult(
        image=image,
        hits=hits,
        n_iter=1,
        residual=0.0,
        geometry=_geometry(64, 2.0),
        solver="cg",
        weights=np.ones(image.shape),
        unit="mK",
    )

    result = antenna_gain(sky_map, flux)

    assert result.gain == pytest.approx(gain, rel=0.01)


def test_antenna_gain_takes_the_time_and_the_elevation_of_the_map():
    # The MJD and the mean elevation of the map go with the gain; planet_gain then
    # puts the MJD it was given, the one of the ephemeris, and keeps the elevation.
    flux, diameter, _ = planet_flux("uranus", MJD)
    image = _synthetic(_params(0.03 * flux), diameter)
    sky_map = MapResult(
        image=image,
        hits=np.full(image.shape, 100, dtype=np.int64),
        n_iter=1,
        residual=0.0,
        geometry=_geometry(64, 2.0),
        solver="cg",
        weights=np.ones(image.shape),
        unit="K",
        mjd=MJD - 0.01,
        mean_elevation=52.5,
    )

    result = antenna_gain(sky_map, 20.0)
    planet = planet_gain(sky_map, "uranus", MJD)

    assert result.mjd == MJD - 0.01
    assert result.mean_elevation == 52.5
    assert planet.mjd == MJD
    assert planet.mean_elevation == 52.5
    assert "elevation 52.5 deg" in str(planet)
    # the frequency: none for a flux density given without it, the one of the model
    # for a planet (90 GHz by default), and any unit of frequency
    assert result.frequency is None
    assert planet.frequency == 90.0
    assert antenna_gain(sky_map, 20.0, frequency="0.15 THz").frequency == 150.0


def test_antenna_gain_of_a_map_not_in_temperature_raises():
    image = _synthetic(_params(1.0), 0.0)
    sky_map = MapResult(
        image=image,
        hits=np.full(image.shape, 100, dtype=np.int64),
        n_iter=1,
        residual=0.0,
        geometry=_geometry(64, 2.0),
        solver="cg",
        unit="rad",
    )

    with pytest.raises(ValueError, match="not a temperature"):
        antenna_gain(sky_map, 10.0)


def test_antenna_gain_without_source_raises():
    image = np.zeros((64, 64))

    with pytest.raises(ValueError, match="No source"):
        antenna_gain(_binned_map(image, 2.0, 0.005), 10.0)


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


def _log_slope(body, t_b, frequency=90.0, step=1e-4):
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
    # and the error of its model at 90 GHz.
    gain = 0.03
    flux, diameter, t_b = planet_flux("uranus", MJD)
    image = _synthetic(_params(gain * flux), diameter)

    result = planet_gain(_binned_map(image, 2.0, 0.005), "uranus", MJD)

    assert abs(result.gain - gain) < 4 * result.gain_error
    # the error of the model of T_B, through the flux density: about 1.03 times the
    # relative one at 90 GHz, for the CMB behind the planet and the Planck function
    slope = _log_slope("uranus", t_b)
    assert slope == pytest.approx(1.027, abs=0.001)
    assert result.gain_model_error == pytest.approx(
        _brightness_error("uranus", 90.0) * slope * result.gain
    )
    assert result.flux == pytest.approx(flux)
    assert result.diameter == pytest.approx(diameter)
    assert result.t_b == pytest.approx(t_b)
    assert result.source_name == "uranus"
    assert result.mjd == MJD
    assert "Gain:" in str(result)
    assert f"(T_B {t_b:.2f} K)" in str(result)


def test_planet_gain_at_another_frequency():
    # A frequency given as a string goes to the model and to its error.
    gain = 0.03
    flux, diameter, t_b = planet_flux("uranus", MJD, frequency="150 GHz")
    image = _synthetic(_params(gain * flux), diameter)

    result = planet_gain(
        _binned_map(image, 2.0, 0.005), "uranus", MJD, frequency="150 GHz"
    )

    assert result.frequency == 150.0
    assert abs(result.gain - gain) < 4 * result.gain_error
    assert result.gain_model_error == pytest.approx(
        _brightness_error("uranus", 150.0)
        * _log_slope("uranus", t_b, 150.0)
        * result.gain
    )


def test_planet_gain_temperature_error_in_kelvin():
    # A temperature of 130 K with an error of 2.6 K: 2% of it, through the flux density.
    gain = 0.03
    flux, diameter, _ = planet_flux("uranus", MJD, t_b=130.0)
    image = _synthetic(_params(gain * flux), diameter)

    result = planet_gain(
        _binned_map(image, 2.0, 0.005), "uranus", MJD, t_b=130.0, t_b_error=2.6
    )

    expected = 2.6 / 130.0 * _log_slope("uranus", 130.0) * result.gain
    assert result.gain_model_error == pytest.approx(expected)


def test_planet_gain_given_temperature_without_error():
    # A temperature given without its error: the error of the gain is not known.
    flux, diameter, _ = planet_flux("uranus", MJD, t_b=130.0)
    image = _synthetic(_params(0.03 * flux), diameter)

    result = planet_gain(_binned_map(image, 2.0, 0.005), "uranus", MJD, t_b=130.0)

    assert result.gain_model_error is None


@pytest.mark.parametrize("flux_error", [None, 0.0, 1.5])
def test_antenna_gain_flux_error(flux_error):
    # The relative error of the flux density is that of the gain; None: not known.
    flux = 50.0
    image = _synthetic(_params(0.03 * flux), 0.0)

    result = antenna_gain(_binned_map(image, 2.0, 0.005), flux, flux_error)

    if flux_error is None:
        assert result.gain_model_error is None
    else:
        assert result.gain_model_error == pytest.approx(result.gain * flux_error / flux)


def test_antenna_gain_negative_flux_error_raises():
    image = _synthetic(_params(1.5), 0.0)

    with pytest.raises(ValueError, match=r"`flux_error` must not be negative"):
        antenna_gain(_binned_map(image, 2.0, 0.005), 50.0, -1.0)


def _fitted_beam(**kwargs):
    """An AntennaGain with made-up fit results and the given beam."""
    fields = {
        "gain": 0.03,
        "gain_error": 1e-4,
        "flux": 7.7,
        "diameter": 3.7,
        "dilution": 0.95,
        "fwhm_major": 14.0,
        "fwhm_minor": 12.0,
        "angle": 0.0,
        "halo_height": 0.0,
        "halo_fwhm": 36.0,
        "x0": 0.0,
        "y0": 0.0,
        "offset": 0.0,
        "chi2_red": 1.0,
        "n_pixels": 400,
    }
    return AntennaGain(**(fields | kwargs))


def test_beam_area_without_halo():
    # One elliptical Gaussian, 1 at its peak: pi FWHM_maj FWHM_min / (4 ln 2), the
    # beam area of radio astronomy. The FWHM of the halo does not count without it.
    expected = np.pi * 14.0 * 12.0 / (4 * np.log(2))

    assert _fitted_beam().beam_area == pytest.approx(expected, rel=1e-12)
    assert _fitted_beam(halo_fwhm=90.0).beam_area == pytest.approx(expected, rel=1e-12)


def test_beam_area_with_halo():
    # The core of height 1 - eta and the halo of height eta, each with its own
    # Gaussian area: here the halo holds more of the area than the core.
    eta = 0.2
    core = np.pi * 14.0 * 12.0 / (4 * np.log(2))
    halo = np.pi * 36.0**2 / (4 * np.log(2))

    beam = _fitted_beam(halo_height=eta)

    assert beam.beam_area == pytest.approx((1 - eta) * core + eta * halo, rel=1e-12)
    assert eta * halo > (1 - eta) * core
