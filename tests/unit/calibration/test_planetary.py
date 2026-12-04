import numpy as np
import pytest
from scipy.constants import c, h, k

from tolomeo._lib.units import _ARCSEC_PER_RAD
from tolomeo.calibration import (
    antenna_gain,
    brightness_temperature,
    planet_flux,
    planet_gain,
)
from tolomeo.calibration._planetary import _model_map, _planck
from tolomeo.coordinates._ephemeris import body_ephemeris
from tolomeo.map import BinnedMapResult, MapGeometry, MapResult

MJD = 60600.9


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
    assert brightness_temperature("uranus", 19.0) == pytest.approx(124.39)


def test_brightness_temperature_without_model_raises():
    with pytest.raises(ValueError, match="pass `t_b`"):
        brightness_temperature("saturn", 9.5)


def test_planet_flux_of_uranus():
    # Check the flux density against the formula written here, with the diameter of
    # the ephemeris, and that Uranus is a few jansky of about 3.7 arcsec.
    nu, t_b, t_cmb = 90e9, 120.0, 2.7255

    flux, diameter = planet_flux("uranus", MJD, t_b=t_b)

    theta = body_ephemeris("uranus", MJD).diameter

    def planck(temperature):
        return 2 * h * nu**3 / c**2 / np.expm1(h * nu / (k * temperature))

    expected = np.pi * theta**2 / 4 * (planck(t_b) - planck(t_cmb)) / 1e-26
    assert flux == pytest.approx(expected, rel=1e-12)
    assert diameter == pytest.approx(theta * _ARCSEC_PER_RAD)
    assert 6 < flux < 9
    assert 3.3 < diameter < 4.1


# -----------------------------------------------------------------------------
# model of the map
# -----------------------------------------------------------------------------


def test_model_map_of_a_point_source_peaks_at_its_amplitude():
    # With pixels much smaller than the beam, the peak is A, at the centre of the
    # pixel [n // 2, n // 2].
    kx, ky = _grid(400, 0.25)

    image = _model_map([2.0, 0.0, 0.0, 12.0, 12.0, 0.0, 0.0], kx, ky, 0.0, 0.25)

    assert image.max() == pytest.approx(2.0, rel=1e-3)
    assert np.unravel_index(image.argmax(), image.shape) == (200, 200)


@pytest.mark.parametrize("diameter", [4.0, 10.0, 25.0])
def test_model_map_of_a_disc_is_diluted(diameter):
    # The peak of a uniform disc in a round Gaussian beam is A (1 - e^-x) / x, with
    # x = ln 2 (diameter / FWHM)^2.
    kx, ky = _grid(400, 0.25)
    x = np.log(2) * (diameter / 12.0) ** 2

    image = _model_map([1.0, 0.0, 0.0, 12.0, 12.0, 0.0, 0.0], kx, ky, diameter, 0.25)

    assert image[200, 200] == pytest.approx((1 - np.exp(-x)) / x, rel=2e-3)


def test_model_map_pixels_lower_the_peak():
    # Pixels of 4 arcsec spread a point source in a beam of 12 arcsec: its peak is the
    # Gaussian averaged over the pixel, 0.950 of A.
    kx, ky = _grid(64, 4.0)

    image = _model_map([1.0, 0.0, 0.0, 12.0, 12.0, 0.0, 0.0], kx, ky, 0.0, 4.0)

    assert image[32, 32] == pytest.approx(0.950, abs=0.002)


# -----------------------------------------------------------------------------
# fit
# -----------------------------------------------------------------------------


def test_antenna_gain_recovers_a_synthetic_map():
    # A disc of 6 arcsec in an elliptical beam, with white noise: the fit returns the
    # gain, the beam and the position. The origin of the model is the centre of the
    # pixel [32, 32], 1 arcsec from the centre of the map along both axes.
    gain, flux, diameter = 0.03, 50.0, 6.0
    image = _synthetic([gain * flux, 1.5, -1.0, 13.0, 11.0, 0.3, 0.2], diameter)

    result = antenna_gain(_binned_map(image, 2.0, 0.005), flux, diameter)

    assert abs(result.gain - gain) < 4 * result.gain_error
    assert result.gain_error < 0.01 * gain
    assert result.gain_model_error is None
    assert result.fwhm_major == pytest.approx(13.0, abs=0.1)
    assert result.fwhm_minor == pytest.approx(11.0, abs=0.1)
    assert result.angle == pytest.approx(0.3, abs=0.02)
    assert result.x0 == pytest.approx(2.5, abs=0.05)
    assert result.y0 == pytest.approx(0.0, abs=0.05)
    assert result.offset == pytest.approx(0.2, abs=0.005)
    assert result.chi2_red == pytest.approx(1.0, abs=0.15)
    assert 0 < result.dilution < 1


def test_antenna_gain_names_the_major_axis():
    # The same beam as fitted with the axes swapped: the major one is reported.
    image = _synthetic([1.0, 0.0, 0.0, 10.0, 14.0, 0.0, 0.0], 0.0)

    result = antenna_gain(_binned_map(image, 2.0, 0.005), 30.0)

    assert result.fwhm_major == pytest.approx(14.0, abs=0.1)
    assert result.fwhm_minor == pytest.approx(10.0, abs=0.1)
    assert abs(abs(result.angle) - np.pi / 2) < 0.02


def test_antenna_gain_of_a_map_in_mk_is_in_k_per_jy():
    gain, flux = 0.03, 20.0
    image = 1000 * _synthetic([gain * flux, 0.0, 0.0, 12.0, 12.0, 0.0, 0.0], 0.0)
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


def test_antenna_gain_of_a_map_not_in_temperature_raises():
    image = _synthetic([1.0, 0.0, 0.0, 12.0, 12.0, 0.0, 0.0], 0.0)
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


def test_planet_gain_of_a_synthetic_uranus():
    # Check the whole chain: the flux density and diameter of Uranus at MJD, the fit,
    # and the 0.83% error of its model.
    gain = 0.03
    flux, diameter = planet_flux("uranus", MJD)
    image = _synthetic([gain * flux, 0.0, 0.0, 12.0, 12.0, 0.0, 0.0], diameter)

    result = planet_gain(_binned_map(image, 2.0, 0.005), "uranus", MJD)

    assert abs(result.gain - gain) < 4 * result.gain_error
    assert result.gain_model_error == pytest.approx(0.0083 * result.gain)
    assert result.flux == pytest.approx(flux)
    assert result.diameter == pytest.approx(diameter)
    assert result.source_name == "uranus"
    assert result.mjd == MJD
    assert "Gain:" in str(result)
