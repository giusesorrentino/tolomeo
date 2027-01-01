import numpy as np
import pytest

from tests.common import ARCSEC, DEC0, RA0, SAMPLE_RATE, make_scan, with_signal
from tolomeo.calibration import Calibrator, fit_planet, fit_source, planet_flux
from tolomeo.calibration._source_fit import (
    PARAMETERS,
    _brightest_sample,
    _detector_equations,
    _filter_rows,
    _gain_of_fit,
    _source_model,
)
from tolomeo.coordinates import radec2latlon
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import InverseNoise
from tolomeo.mapmaking._pointing import _pointing_matrix

NPERSEG = 128
FLUX = 8.0
DIAMETER = 5.0
# core, halo, x0, y0, fwhm_x, fwhm_y, phi, fwhm_halo
TRUTH = np.array([0.4, 0.06, 6.0, -4.0, 32.0, 26.0, 0.4, 90.0])
FWHM = 25.0  # the nominal beam the fits start from: not the true one


def _positions_of(scan):
    """x and y of every detector, in arcsec: each ``(n_det, n_samples)``."""
    lat, lon = radec2latlon(
        scan.pointing.ra,
        scan.pointing.dec,
        RA0,
        DEC0,
        "sin",
        scan.pointing.par_angle,
        scan.offsets["lon"],
        scan.offsets["lat"],
        "azel",
    )
    return -lon / ARCSEC, lat / ARCSEC


def _planet_scan(rms, det_gain=1.0):
    """A raster with the source in every detector, times its gain, and white noise."""
    scan = make_scan(noise_rms=rms, par_angle=0.3)
    signal = scan.tod.signal.copy()
    det_gain = np.broadcast_to(det_gain, signal.shape[1])
    x, y = _positions_of(scan)
    for j in range(signal.shape[1]):
        model, _ = _source_model(TRUTH, x[j], y[j], DIAMETER)
        signal[:, j] += det_gain[j] * model
    return with_signal(scan, signal)


def _white_noise(scan, rms):
    """The noise model of white noise: the one-sided PSD is ``2 rms^2 / f_s``."""
    n_det = scan.tod.n_det
    level = SAMPLE_RATE / (2 * rms**2)
    n_freqs = NPERSEG // 2 + 1
    return InverseNoise(
        inv_noiseps=np.full((n_freqs, n_det), level),
        det_pairs=np.array([(j, j) for j in range(n_det)], dtype=np.uintp),
        lag_zero=np.full(n_det, level * n_freqs / NPERSEG),
        sample_rate=scan.tod.sample_rate,
        channel_ids=scan.channel_ids,
    )


def _positions(n=500, seed=2):
    """Positions of a detector within 60 arcsec of the centre."""
    return np.random.default_rng(seed).uniform(-60, 60, (2, n))


# -----------------------------------------------------------------------------
# coordinates, starting point and filter
# -----------------------------------------------------------------------------


def test_positions_are_those_of_the_pixels():
    # The planet of these tests is where the map maker puts it.
    scan = make_scan(par_angle=0.3)
    geometry = MapGeometry(
        nx=40, ny=40, pixel_size=10.0, center=(RA0, DEC0), frame="azel"
    )
    pixels, valid = _pointing_matrix(scan.pointing, scan.offsets, geometry)

    x, y = _positions_of(scan)

    ix = np.floor(x.T / geometry.pixel_size + geometry.nx / 2)
    iy = np.floor(y.T / geometry.pixel_size + geometry.ny / 2)
    assert valid.any()
    np.testing.assert_array_equal(
        (iy * geometry.nx + ix)[valid], pixels[valid].astype(float)
    )


def test_brightest_sample():
    # The highest sample is not ok: the second one is taken.
    signal = np.array([0.1, 9.0, 0.4, 0.3])
    x, y = np.array([1.0, 2.0, 3.0, 4.0]), np.array([-1.0, -2.0, -3.0, -4.0])
    ok = np.array([True, False, True, True])

    assert _brightest_sample(signal, x, y, ok) == (3.0, -3.0)


def test_brightest_sample_below_zero():
    # A flagged sample is not a zero: here all the good ones are negative.
    signal, x = np.array([-3.0, 5.0, -1.0]), np.array([1.0, 2.0, 3.0])

    assert _brightest_sample(signal, x, -x, np.array([True, False, True])) == (3, -3)


def test_brightest_sample_of_a_dead_detector_is_nan():
    # Flat but for the flagged sample, and not at zero.
    signal, x = np.array([0.7, 0.7, 5.0, 0.7]), np.arange(4.0)
    ok = np.array([True, True, False, True])

    assert np.all(np.isnan(_brightest_sample(signal, x, x, ok)))


def test_brightest_sample_without_samples_is_nan():
    x = np.arange(3.0)

    assert np.all(np.isnan(_brightest_sample(x, x, x, np.zeros(3, dtype=bool))))


def test_filter_rows_of_white_noise_is_a_product():
    rows = np.random.default_rng(1).standard_normal((3, 1000))

    filtered = _filter_rows(rows, np.full(NPERSEG // 2 + 1, 2.5), NPERSEG)

    np.testing.assert_allclose(filtered, 2.5 * rows, atol=1e-12)


# -----------------------------------------------------------------------------
# model and derivatives
# -----------------------------------------------------------------------------


def test_source_model_of_a_point_source():
    # At the source, and at half the FWHM along the x axis of the core.
    core, halo, x0, y0, fwhm_x, _, phi, fwhm_halo = TRUTH
    x = x0 + np.array([0.0, fwhm_x / 2 * np.cos(phi)])
    y = y0 + np.array([0.0, fwhm_x / 2 * np.sin(phi)])

    model, _ = _source_model(TRUTH, x, y, 0.0)

    half = core / 2 + halo * 2 ** (-((fwhm_x / fwhm_halo) ** 2))
    np.testing.assert_allclose(model, [core + halo, half], rtol=1e-12)


def test_source_model_of_a_disc():
    # Against the mean of the point source over the disc.
    radius = DIAMETER / 2 * np.sqrt((np.arange(200) + 0.5) / 200)
    angle = 2 * np.pi * np.arange(48) / 48
    dx = (radius[:, None] * np.cos(angle)).ravel()
    dy = (radius[:, None] * np.sin(angle)).ravel()
    x, y = _positions(40)

    model, _ = _source_model(TRUTH, x, y, DIAMETER)

    point = _source_model(
        TRUTH, (x[:, None] - dx).ravel(), (y[:, None] - dy).ravel(), 0
    )
    expected = point[0].reshape(x.size, -1).mean(axis=1)
    np.testing.assert_allclose(model, expected, atol=1e-4 * TRUTH[0])


@pytest.mark.parametrize("diameter", [0.0, DIAMETER])
@pytest.mark.parametrize("k", range(8), ids=PARAMETERS)
def test_source_model_jacobian(k, diameter):
    # Every row against the central difference of the model.
    x, y = _positions()
    step = np.zeros(8)
    step[k] = 1e-5 * max(abs(TRUTH[k]), 1.0)

    _, jacobian = _source_model(TRUTH, x, y, diameter)

    above, _ = _source_model(TRUTH + step, x, y, diameter)
    below, _ = _source_model(TRUTH - step, x, y, diameter)
    expected = (above - below) / (2 * step[k])
    assert jacobian.shape == (8, x.size)
    np.testing.assert_allclose(
        jacobian[k], expected, atol=1e-6 * np.abs(expected).max()
    )


# -----------------------------------------------------------------------------
# equations and fit
# -----------------------------------------------------------------------------


def test_detector_equations_of_white_noise():
    # N^-1 is a number: the equations are those of an ordinary least-squares fit.
    rng = np.random.default_rng(4)
    residual, jacobian = rng.standard_normal(700), rng.standard_normal((8, 700))

    matrix, vector, chi2 = _detector_equations(
        residual, jacobian, np.full(NPERSEG // 2 + 1, 3.0), NPERSEG
    )

    np.testing.assert_allclose(matrix, 3 * jacobian @ jacobian.T, rtol=1e-10, atol=1e-9)
    np.testing.assert_array_equal(matrix, matrix.T)
    np.testing.assert_allclose(vector, 3 * jacobian @ residual, rtol=1e-10, atol=1e-9)
    assert chi2 == pytest.approx(3 * residual @ residual)


def test_fit_source_without_noise_finds_the_source():
    scan = _planet_scan(rms=0.0)
    gain, fit = fit_source(
        scan, _white_noise(scan, 1e-3), FLUX, 0.1 * FLUX, DIAMETER, fwhm=FWHM
    )

    assert fit.converged
    np.testing.assert_allclose(fit.params, TRUTH, rtol=1e-4)
    assert gain.value == pytest.approx(0.46 / FLUX, rel=1e-5)
    beam = gain.beam
    np.testing.assert_allclose(
        [
            beam.fwhm_major,
            beam.fwhm_minor,
            beam.angle,
            beam.halo_height,
            beam.halo_fwhm,
        ],
        [32.0, 26.0, np.rad2deg(0.4), 0.06 / 0.46, 90.0],
        rtol=1e-4,
    )
    assert gain.source == Calibrator(
        name="FAKE", flux=FLUX, flux_error=0.1 * FLUX, diameter=DIAMETER
    )
    assert gain.model_error == pytest.approx(0.1 * gain.value)
    assert gain.mjd == scan.tod.time.min()
    assert gain.mean_elevation == pytest.approx(np.rad2deg(0.8))
    np.testing.assert_allclose(fit.det_gain, 1.0, atol=1e-5)


def test_fit_source_errors():
    # The parameters are within 4 sigma of the truth, and the noise model gives chi2 = 1.
    rms = 0.01
    scan = _planet_scan(rms)

    gain, fit = fit_source(
        scan, _white_noise(scan, rms), FLUX, diameter=DIAMETER, fwhm=FWHM
    )

    sigma = np.sqrt(np.diag(fit.covariance))
    assert fit.covariance.shape == (8, 8)
    assert np.all(np.abs(fit.params - TRUTH) < 4 * sigma)
    assert fit.chi2_red == pytest.approx(1.0, abs=0.05)
    core, halo = fit.covariance[:2, :2]
    error = np.sqrt(core[0] + halo[1] + 2 * core[1]) / FLUX
    assert gain.stat_error == pytest.approx(error)


def test_fit_source_gain_of_the_detectors():
    det_gain = np.array([0.8, 1.1, 1.0, 1.15])
    rms = 0.002
    scan = _planet_scan(rms, det_gain)

    gain, fit = fit_source(
        scan, _white_noise(scan, rms), FLUX, diameter=DIAMETER, fwhm=FWHM
    )

    # relative to the gain of the fit, whose level depends on all of them
    ratio = fit.det_gain * gain.value / (0.46 / FLUX)
    assert np.all(np.abs(ratio - det_gain) < 5 * fit.det_gain_error)
    assert np.all(fit.det_gain_error < 0.02)


def test_fit_source_does_not_see_the_flagged_samples():
    # Some samples on the source are flagged, without signal, as after the patch: the fit
    # must not take the hole for a fainter source.
    scan = _planet_scan(rms=0.0)
    scan.tod.flags[900:1000] = False
    scan.tod.signal[900:1000] = 0.0

    _, fit = fit_source(
        scan, _white_noise(scan, 1e-3), FLUX, diameter=DIAMETER, fwhm=FWHM
    )

    np.testing.assert_allclose(fit.params, TRUTH, rtol=1e-6)


def test_fit_source_not_converged_warns():
    scan = _planet_scan(rms=0.0)

    with pytest.warns(RuntimeWarning, match=r"did not converge"):
        _, fit = fit_source(
            scan,
            _white_noise(scan, 1e-3),
            FLUX,
            diameter=DIAMETER,
            fwhm=FWHM,
            maxiter=1,
        )

    assert not fit.converged
    assert fit.n_iter == 1


@pytest.mark.parametrize(
    "numbers",
    [{"flux": 0.0}, {"flux": 1.0, "flux_error": -1.0}, {"flux": 1.0, "diameter": -1.0}],
    ids=["flux", "flux_error", "diameter"],
)
def test_fit_source_invalid_source_raises(numbers):
    scan = _planet_scan(rms=0.0)

    with pytest.raises(ValueError, match="greater than"):
        fit_source(scan, _white_noise(scan, 1e-3), **numbers)


def test_fit_planet():
    # The same as fit_source with the output of planet_flux, and the gain also has the
    # model of the planet, and its name if the scan has none.
    scan = _planet_scan(rms=0.0)
    pointing = scan.pointing.model_copy(update={"source_name": None})
    scan = scan.model_copy(update={"pointing": pointing})
    scan._comoving = "uranus"
    inv_noise = _white_noise(scan, 1e-3)
    flux, diameter, t_b = planet_flux("uranus", scan.tod.time.min(), frequency=100.0)

    gain, fit = fit_planet(scan, inv_noise, "uranus", frequency=100.0, fwhm=FWHM)

    expected, expected_fit = fit_source(
        scan, inv_noise, flux, diameter=diameter, fwhm=FWHM
    )
    np.testing.assert_allclose(fit.params, expected_fit.params, rtol=1e-12)
    assert gain.value == pytest.approx(expected.value, rel=1e-12)
    assert gain.source.flux == flux
    assert (gain.source.name, gain.source.t_b) == ("uranus", t_b)
    assert gain.frequency == 100.0
    # the flux density is almost proportional to t_b
    ratio = gain.source.t_b_error / t_b
    assert gain.model_error / gain.value == pytest.approx(ratio, rel=0.05)


@pytest.mark.parametrize("t_b_error", [None, 4.0])
def test_fit_planet_with_its_brightness_temperature(t_b_error):
    # The flux density is the one of the given temperature, and the error of the model of
    # the planet is not that of a given temperature.
    scan = _planet_scan(rms=0.0)
    scan._comoving = "uranus"
    inv_noise = _white_noise(scan, 1e-3)
    flux, _, _ = planet_flux("uranus", scan.tod.time.min(), t_b=100.0)

    gain, _ = fit_planet(
        scan, inv_noise, "uranus", t_b=100.0, t_b_error=t_b_error, fwhm=FWHM
    )

    assert gain.source.flux == flux
    assert (gain.source.t_b, gain.source.t_b_error) == (100.0, t_b_error)
    if t_b_error is None:
        assert gain.model_error is None
    else:
        assert gain.model_error / gain.value == pytest.approx(0.04, rel=0.05)


@pytest.mark.parametrize("comoving", [None, "mars"])
def test_fit_planet_of_a_scan_that_does_not_follow_it_warns(comoving):
    scan = _planet_scan(rms=0.0)
    scan._comoving = comoving

    with pytest.warns(UserWarning, match="not comoving with uranus"):
        fit_planet(scan, _white_noise(scan, 1e-3), "uranus", fwhm=FWHM)


def test_gain_of_fit_names_the_major_axis():
    # The second axis is the longer one: it becomes the first, 90 degrees away.
    params = np.array([0.4, 0.06, 0, 0, 26.0, 32.0, 0.4, 90.0])
    source = Calibrator(flux=2.0, flux_error=0.1)

    gain = _gain_of_fit(params, np.eye(8), source, 60000.0, 45.0)

    assert (gain.beam.fwhm_major, gain.beam.fwhm_minor) == (32.0, 26.0)
    assert gain.beam.angle == pytest.approx(np.rad2deg(0.4) - 90)
    assert gain.model_error == pytest.approx(0.05 * gain.value)


@pytest.mark.parametrize("halo, sigma", [(-0.01, 0.01), (-0.1, 0.01)])
def test_gain_of_fit_with_a_negative_halo(halo, sigma):
    # Within the noise there is no halo, beyond it the beam is wrong.
    params = np.array([0.4, halo, 0, 0, 32.0, 26.0, 0.4, 90.0])
    args = (params, sigma**2 * np.eye(8), Calibrator(flux=FLUX), 60000.0, 45.0)

    if halo > -3 * sigma:
        assert _gain_of_fit(*args).beam.halo_height == 0
    else:
        with pytest.raises(ValueError, match=r"found no source with a core and a halo"):
            _gain_of_fit(*args)


def test_fit_source_without_the_position_raises():
    scan = _planet_scan(rms=0.0)
    inv_noise = _white_noise(scan, 1e-3)
    pointing = scan.pointing.model_copy(update={"source_ra": None, "source_dec": None})
    scan = scan.model_copy(update={"pointing": pointing})

    with pytest.raises(ValueError, match=r"no position of the source"):
        fit_source(scan, inv_noise, FLUX)
