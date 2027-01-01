from itertools import pairwise

import numpy as np
import pytest

from tests.common import DEC0, PIXEL_SIZE, RA0, SOURCE_NAME, make_scan, with_signal
from tolomeo.calibration import AntennaGain
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import (
    FillSeeds,
    InverseNoise,
    NoiseSims,
    SolverInfo,
    binned_map,
    estimate_inverse_noise,
    gls_map,
)
from tolomeo.mapmaking._binning import _BLOCK, _bin, _bin_block, _unbias_error
from tolomeo.mapmaking._pointing import _pointing_matrix

rng = np.random.default_rng(29)

NPERSEG = 64
GEOMETRY = MapGeometry(nx=24, ny=18, pixel_size=PIXEL_SIZE, center=(RA0, DEC0))


def _white_inverse_noise(scan, level=None):
    """Noise model with flat inverse spectra: ``N^-1`` is ``level`` times one."""
    n_det = len(scan.channel_ids)
    level = np.ones(n_det) if level is None else np.asarray(level)
    return InverseNoise(
        inv_noiseps=np.tile(level, (NPERSEG // 2 + 1, 1)),
        det_pairs=np.array([(j, j) for j in range(n_det)], dtype=np.uintp),
        lag_zero=level.copy(),
        sample_rate=scan.tod.sample_rate,
        channel_ids=scan.channel_ids,
    )


def _colored_inverse_noise(scan):
    """
    Noise model with the same smooth inverse spectrum for every detector: ``1/f`` noise
    below a knee at a tenth of the Nyquist frequency, white above, and a weight above
    zero at ``f = 0``. With it ``A`` is (nearly) symmetric and positive definite, so the
    CG and MINRES converge to the same map.
    """
    n_det = len(scan.channel_ids)
    freqs = np.fft.rfftfreq(NPERSEG, d=1 / scan.tod.sample_rate)
    f_knee = 0.1 * freqs[-1]
    level = 1 / (1 + (f_knee / np.maximum(freqs, freqs[1] / 2)) ** 2)
    return InverseNoise(
        inv_noiseps=np.tile(level[:, None], (1, n_det)),
        det_pairs=np.array([(j, j) for j in range(n_det)], dtype=np.uintp),
        lag_zero=np.full(n_det, np.fft.irfft(level, n=NPERSEG)[0]),
        sample_rate=scan.tod.sample_rate,
        channel_ids=scan.channel_ids,
    )


def _expected_binned(scan, geometry=GEOMETRY):
    """Hits, mean and sample standard deviation of every pixel, one pixel at a time."""
    pixels, valid = _pointing_matrix(scan.pointing, scan.offsets, geometry)
    used = valid & scan.tod.flags[:, None] & np.isfinite(scan.tod.signal)

    hits = np.zeros(geometry.n_pixels, dtype=int)
    mean = np.full(geometry.n_pixels, np.nan)
    std = np.full(geometry.n_pixels, np.nan)
    for p in np.unique(pixels[used]):
        values = scan.tod.signal[used & (pixels == p)]
        hits[p] = values.size
        mean[p] = values.mean()
        if values.size > 1:
            std[p] = values.std(ddof=1)

    shape = (geometry.ny, geometry.nx)
    return hits.reshape(shape), mean.reshape(shape), std.reshape(shape)


# -----------------------------------------------------------------------------
# _bin
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("power", [None, 1, 2])
def test_bin_is_the_sum_over_the_samples_of_a_pixel(power, weighted):
    # More rows than a block, with the last one shorter. The samples that are not used
    # are NaN and do not count. None: no values, the samples are counted.
    shape = (_BLOCK + 50, 3)
    n_pixels = 7  # the last one has no samples
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, n_pixels - 1, shape)
    used = rng.random(shape) < 0.8
    tod = np.where(used, rng.normal(size=shape), np.nan)
    before = tod.copy()
    weights = np.array([1.0, 2.0, 0.5]) if weighted else None

    options = {} if power is None else {"values": tod, "power": power}
    result = _bin(pixels, used, n_pixels, weights=weights, **options)

    terms = np.ones(shape) if power is None else tod**power
    terms = terms * (1.0 if weights is None else weights)
    expected = [terms[used & (pixels == p)].sum() for p in range(n_pixels)]
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    assert result[-1] == 0
    np.testing.assert_array_equal(tod, before)


def test_bin_block_keeps_the_virtual_pixel():
    # 4 pixels, and the virtual one after the last.
    pixels = np.array([[0, 2, 4], [3, 4, 0]])

    np.testing.assert_array_equal(_bin_block(pixels, 4), [2, 0, 1, 1, 2])
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    np.testing.assert_array_equal(_bin_block(pixels, 4, values), [7, 0, 2, 4, 8])


# -----------------------------------------------------------------------------
# _unbias_error
# -----------------------------------------------------------------------------


def test_unbias_error_by_hand():
    # Two subscans of two rows, two detectors with weights 1 and 3, and one sample that is
    # not used. Weight of the two subscans: 2 and 1 in pixel 0, 3 and 4 in pixel 1, 0 and
    # 3 in pixel 2. Nothing in the others.
    pixels = np.array([[0, 1], [0, 1], [0, 2], [1, 1]])
    used = np.array([[True, True], [True, False], [True, True], [True, True]])
    segments, weights = np.array([0, 2, 4]), np.array([1.0, 3.0])
    nan = np.nan
    error = np.array([[2.0, 2.0, 2.0], [nan, nan, nan]])
    before = error.copy()

    result = _unbias_error(error, pixels, used, segments, weights)

    first = 2 / np.sqrt(1 - (2**2 + 1**2) / 3**2)
    second = 2 / np.sqrt(1 - (3**2 + 4**2) / 7**2)
    np.testing.assert_allclose(result, [[first, second, nan], [nan, nan, nan]])
    np.testing.assert_array_equal(error, before)


# -----------------------------------------------------------------------------
# binned_map
# -----------------------------------------------------------------------------


def test_binned_map_mean_error_hits():
    scan = make_scan()

    result = binned_map(scan, GEOMETRY)

    hits, mean, std = _expected_binned(scan)
    np.testing.assert_array_equal(result.hits, hits)
    np.testing.assert_allclose(result.image, mean, rtol=1e-12, equal_nan=True)
    error = std / np.sqrt(np.maximum(hits, 1))
    np.testing.assert_allclose(result.error, error, rtol=1e-9, equal_nan=True)
    assert result.geometry == GEOMETRY


def test_binned_map_describes_the_observation():
    # The unit, the source and the time are those that gls_map would give.
    scan = make_scan()

    binned = binned_map(scan, GEOMETRY)
    gls = gls_map(scan, GEOMETRY, _white_inverse_noise(scan))

    assert binned.solver == SolverInfo(name="binned", n_iter=0, residual=0.0)
    assert binned.weights is None
    for name in ("unit", "temperature_type", "frequency", "gain"):
        assert getattr(binned, name) == getattr(gls, name)
    seen, expected = binned.observation, gls.observation
    assert (seen.source_name, seen.mjd) == (expected.source_name, expected.mjd)
    assert seen.mean_elevation == pytest.approx(expected.mean_elevation)


def test_binned_map_without_samples_is_empty():
    scan = make_scan()
    scan.tod.flags[:] = False

    result = binned_map(scan, GEOMETRY)

    assert np.all(result.hits == 0)
    assert np.isnan(result.image).all()
    assert np.isnan(result.error).all()
    assert result.observation.mean_elevation is None


def test_binned_map_does_not_depend_on_the_workers():
    scan = make_scan()

    one = binned_map(scan, GEOMETRY, workers=1)
    three = binned_map(scan, GEOMETRY, workers=3)

    np.testing.assert_array_equal(one.image, three.image)
    np.testing.assert_array_equal(one.hits, three.hits)


def test_binned_map_skips_flagged_and_nan_samples():
    scan = make_scan()
    scan.tod.flags[:300] = False
    scan.tod.signal[400:420, 1] = np.nan

    result = binned_map(scan, GEOMETRY)

    hits, mean, _ = _expected_binned(scan)
    np.testing.assert_array_equal(result.hits, hits)
    np.testing.assert_allclose(result.image, mean, rtol=1e-12, equal_nan=True)
    assert np.isfinite(result.image[hits > 0]).all()


def test_binned_map_constant_sky():
    # A sky of 5 everywhere gives 5 in every observed pixel, with no dispersion.
    scan = with_signal(make_scan(), np.full(make_scan().tod.signal.shape, 5.0))

    result = binned_map(scan, GEOMETRY)

    observed = result.hits > 0
    np.testing.assert_allclose(result.image[observed], 5.0)
    np.testing.assert_allclose(result.error[result.hits > 1], 0.0, atol=1e-12)
    assert np.isnan(result.image[~observed]).all()


# -----------------------------------------------------------------------------
# gls_map
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("solver", ["cg", "minres"])
def test_gls_map_with_white_weights_is_the_binned_map(solver):
    # With N^-1 proportional to the identity, A = P^T P is diagonal and the GLS map is
    # the mean of the samples of every pixel. Starting from zero, the solver must find
    # it.
    scan = make_scan()
    inv_noise = _white_inverse_noise(scan)

    result = gls_map(
        scan,
        GEOMETRY,
        inv_noise,
        initial_map=np.zeros(GEOMETRY.n_pixels),
        solver=solver,
        tol=1e-12,
    )

    binned = binned_map(scan, GEOMETRY)
    observed = binned.hits > 0
    assert result.solver.name == solver
    assert result.solver.converged
    assert result.solver.n_iter >= 1
    np.testing.assert_array_equal(result.hits, binned.hits)
    np.testing.assert_allclose(
        result.image[observed], binned.image[observed], atol=1e-10
    )
    assert np.isnan(result.image[~observed]).all()


def test_gls_map_starts_from_the_binned_map():
    # With white weights the binned map already solves the system: no iteration.
    scan = make_scan()

    result = gls_map(scan, GEOMETRY, _white_inverse_noise(scan))

    assert result.solver.n_iter == 0
    assert result.solver.converged
    assert result.solver.name == "cg"  # the default


@pytest.mark.parametrize("residual_norm", ["plain", "preconditioned", "m_inverse"])
def test_gls_map_cg_and_minres_give_the_same_map(residual_norm):
    # Check that the two solvers, from zero and with a tight tolerance, converge to the
    # same map with colored noise. The tolerance of the comparison, 1e-6 of the peak, is
    # 100 times the relative residual: room for the conditioning of A.
    scan = make_scan()
    inv_noise = _colored_inverse_noise(scan)

    maps = {
        solver: gls_map(
            scan,
            GEOMETRY,
            inv_noise,
            initial_map=np.zeros(GEOMETRY.n_pixels),
            solver=solver,
            residual_norm=residual_norm,
            tol=1e-8,
            workers=1,
        )
        for solver in ["cg", "minres"]
    }

    cg, minres = maps["cg"], maps["minres"]
    for result in (cg, minres):
        assert result.solver.converged
        assert result.solver.residual <= 1e-8
    observed = cg.hits > 0
    np.testing.assert_allclose(
        minres.image[observed],
        cg.image[observed],
        rtol=0,
        atol=1e-6 * np.abs(cg.image[observed]).max(),
    )


def test_gls_map_source_name():
    # The map takes the name of the source from the headers of the scan.
    scan = make_scan()

    result = gls_map(scan, GEOMETRY, _white_inverse_noise(scan))

    assert result.observation.source_name == scan.pointing.source_name == SOURCE_NAME


def test_gls_map_unit_of_a_raw_scan():
    # The map takes the unit of the TOD: rad, the default, for a raw scan, which has
    # no temperature scale.
    scan = make_scan()

    result = gls_map(scan, GEOMETRY, _white_inverse_noise(scan))

    assert result.unit == "rad"
    assert result.temperature_type is None


def test_gls_map_weights_and_unit():
    # The weight of a pixel is the sum of the zero-lag weights of its samples.
    scan = make_scan()
    tod = scan.tod.model_copy(update={"unit": "K", "temperature_type": "antenna"})
    scan = scan.model_copy(update={"tod": tod})
    level = np.array([1.0, 2.0, 0.5, 4.0])

    result = gls_map(scan, GEOMETRY, _white_inverse_noise(scan, level))

    pixels, valid = _pointing_matrix(scan.pointing, scan.offsets, GEOMETRY)
    expected = sum(
        level[j] * np.bincount(pixels[valid[:, j], j], minlength=GEOMETRY.n_pixels)
        for j in range(4)
    )
    np.testing.assert_allclose(result.weights.ravel(), expected)
    assert result.unit == "K"
    assert result.temperature_type == "antenna"  # the scale of the TOD
    assert result.frequency is None  # not given to the TOD


def test_gls_map_frequency():
    # The map takes the frequency of the TOD.
    scan = make_scan()
    tod = scan.tod.model_copy(update={"frequency": 90.0})
    scan = scan.model_copy(update={"tod": tod})

    assert gls_map(scan, GEOMETRY, _white_inverse_noise(scan)).frequency == 90.0


def test_gls_map_gain():
    # The map takes the gain the TOD was converted with, and Scan.to stores it there.
    scan = make_scan()
    scan = scan.model_copy(update={"tod": scan.tod.model_copy(update={"unit": "K"})})
    scan = scan.to("mJy/beam", gain=0.5)

    result = gls_map(scan, GEOMETRY, _white_inverse_noise(scan))

    assert scan.tod.gain == AntennaGain(value=0.5)
    assert result.gain == scan.tod.gain
    assert result.unit == "mJy beam-1"


def test_gls_map_flagged_samples_do_not_touch_the_map():
    # Flagged samples go to the virtual pixel: a huge value there changes nothing.
    scan = make_scan()
    scan.tod.flags[100:200] = False
    reference = gls_map(scan, GEOMETRY, _white_inverse_noise(scan), tol=1e-12)

    scan.tod.signal[100:200] = 1e6
    result = gls_map(scan, GEOMETRY, _white_inverse_noise(scan), tol=1e-12)

    np.testing.assert_allclose(result.image, reference.image, atol=1e-8, equal_nan=True)
    np.testing.assert_array_equal(result.hits, reference.hits)


@pytest.mark.parametrize("solver", ["cg", "minres"])
def test_gls_map_not_converged_warns(solver):
    scan = make_scan()
    inv_noise = estimate_inverse_noise(scan, nperseg=NPERSEG, workers=1)

    with pytest.warns(RuntimeWarning, match=r"did not converge.*Increase `maxiter`"):
        result = gls_map(
            scan,
            GEOMETRY,
            inv_noise,
            initial_map=np.zeros(GEOMETRY.n_pixels),
            solver=solver,
            tol=1e-14,
            maxiter=1,
        )

    assert not result.solver.converged
    assert result.solver.n_iter == 1


def test_gls_map_min_hits_frac():
    # Check that the pixels with fewer hits than the fraction of the maximum are left
    # empty, and the others keep their hits.
    scan = make_scan()
    all_hits = binned_map(scan, GEOMETRY).hits

    result = gls_map(scan, GEOMETRY, _white_inverse_noise(scan), min_hits_frac=0.5)

    keep = all_hits >= 0.5 * all_hits.max()
    np.testing.assert_array_equal(result.hits[keep], all_hits[keep])
    np.testing.assert_array_equal(result.hits[~keep], 0)
    assert np.isnan(result.image[~keep]).all()


def test_gls_map_error():
    # Without error_sims there is no error; with it, one value in every observed pixel,
    # and the image does not change.
    scan = make_scan()
    inv_noise = _white_inverse_noise(scan)

    plain = gls_map(scan, GEOMETRY, inv_noise)
    result = gls_map(scan, GEOMETRY, inv_noise, error_sims=3)

    assert plain.error is None
    assert plain.noise_sims is None
    noise_sims = NoiseSims(n_sims=3, n_failed=0, seed=1, error_from="spectra")
    assert result.noise_sims == noise_sims
    np.testing.assert_array_equal(result.image, plain.image)
    np.testing.assert_array_equal(np.isfinite(result.error), result.hits > 0)


def test_gls_map_error_from_data_has_what_is_common_to_the_detectors():
    # The noise is a random level in every subscan, the same for all the detectors. With
    # flat weights the map is the mean of the samples, and its error sqrt(sum h^2), with h
    # the fraction of the samples of the pixel in a subscan. For the spectra the samples
    # are independent: rms / sqrt(hits).
    scan = make_scan()
    geometry = MapGeometry(nx=12, ny=9, pixel_size=20.0, center=(RA0, DEC0))
    shape = (geometry.ny, geometry.nx)
    segments = scan.tod.segments
    pixels, valid = _pointing_matrix(scan.pointing, scan.offsets, geometry)
    hits = np.array(
        [
            _bin(pixels[start:stop], valid[start:stop], geometry.n_pixels)
            for start, stop in pairwise(segments)
        ]
    )
    fraction = hits / np.maximum(hits.sum(axis=0), 1)
    expected = np.sqrt(np.sum(fraction**2, axis=0)).reshape(shape)
    several = (np.sum(hits > 0, axis=0) > 1).reshape(shape)
    # the inverse of the PSD of white noise with rms 1
    level = np.full(scan.tod.n_det, scan.tod.sample_rate / 2)
    inv_noise = _white_inverse_noise(scan, level)

    options = {"error_sims": 5, "workers": 1}

    rng = np.random.default_rng(4)
    errors = []
    for seed in range(20):
        levels = np.repeat(rng.normal(size=len(segments) - 1), np.diff(segments))
        noisy = with_signal(scan, np.tile(levels[:, None], scan.tod.n_det))
        before = noisy.tod.signal.copy()
        result = gls_map(
            noisy, geometry, inv_noise, seed=seed, error_from="data", **options
        )
        errors.append(result.error)
    spectra = gls_map(noisy, geometry, inv_noise, **options)

    def rms(values):
        return np.sqrt(np.mean(np.square(values)))

    np.testing.assert_array_equal(np.isfinite(result.error), several)
    ratio = rms([error[several] for error in errors]) / rms(expected[several])
    assert ratio == pytest.approx(1, abs=0.2)
    assert rms(spectra.error[several]) / rms(expected[several]) < 0.5
    np.testing.assert_array_equal(result.image, spectra.image)
    np.testing.assert_array_equal(noisy.tod.signal, before)
    assert result.noise_sims.error_from == "data"


@pytest.mark.parametrize("error_from", ["spectra", "data"])
def test_gls_map_error_is_the_same_with_its_seed(error_from):
    # Also when the seed is drawn: the one in the map gives its error again.
    scan = make_scan()
    inv_noise = _white_inverse_noise(scan)
    options = {"error_sims": 2, "error_from": error_from}

    drawn = gls_map(scan, GEOMETRY, inv_noise, seed=None, **options)
    seed = drawn.noise_sims.seed
    again = gls_map(scan, GEOMETRY, inv_noise, seed=seed, **options)
    other = gls_map(scan, GEOMETRY, inv_noise, seed=seed + 1, **options)

    np.testing.assert_array_equal(again.error, drawn.error)
    assert again.noise_sims == drawn.noise_sims
    assert not np.array_equal(other.error, drawn.error, equal_nan=True)


def test_maps_keep_the_seeds_of_the_fills():
    # From the scan and from the noise model, with nothing to give to the map; a seed that
    # is drawn is also kept, and gives the same data again.
    scan = make_scan()
    scan.tod.flags[300:320] = False
    patched = scan.patch(where="flag", seed=None)
    (seed,) = patched.tod.patch_seeds
    inv_noise = estimate_inverse_noise(patched, nperseg=NPERSEG, seed=8)

    # the fill changes at every run, and with some of them the solver is slow: the map
    # does not matter here
    gls = gls_map(patched, GEOMETRY, inv_noise, tol=0.1)
    binned = binned_map(patched, GEOMETRY)

    assert gls.fill_seeds == FillSeeds(patch=(seed,), source=8)
    assert binned.fill_seeds == FillSeeds(patch=(seed,))
    assert binned_map(scan, GEOMETRY).fill_seeds == FillSeeds()
    assert make_scan().patch(where="flag").tod.patch_seeds == ()  # nothing to fill
    again = scan.patch(where="flag", seed=seed)
    np.testing.assert_array_equal(again.tod.signal, patched.tod.signal)


def test_gls_map_does_not_depend_on_workers():
    scan = make_scan()
    inv_noise = estimate_inverse_noise(scan, nperseg=NPERSEG, workers=1)

    one = gls_map(scan, GEOMETRY, inv_noise, workers=1)
    many = gls_map(scan, GEOMETRY, inv_noise, workers=3)

    assert one.solver.n_iter == many.solver.n_iter
    np.testing.assert_allclose(one.image, many.image, atol=1e-10, equal_nan=True)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"solver": "gc"}, r"`solver` must be 'cg' or 'minres'"),
        ({"residual_norm": "max"}, r"`residual_norm` must be"),
        ({"min_hits_frac": 1.0}, r"`min_hits_frac` must be in \[0, 1\)"),
        ({"error_sims": 1}, r"`error_sims` must be at least 2"),
        ({"error_from": "subscans"}, r"`error_from` must be 'spectra' or 'data'"),
        ({"initial_map": np.zeros((18, 24))}, r"`initial_map` has shape"),
        ({"workers": 0}, r"workers"),
    ],
    ids=[
        "solver",
        "residual_norm",
        "min_hits_frac",
        "error_sims",
        "error_from",
        "initial_map",
        "workers",
    ],
)
def test_gls_map_invalid_option_raises(kwargs, match):
    scan = make_scan()

    with pytest.raises(ValueError, match=match):
        gls_map(scan, GEOMETRY, _white_inverse_noise(scan), **kwargs)


def test_gls_map_noise_of_another_scan_raises():
    scan = make_scan()
    other = make_scan(n_det=3)

    with pytest.raises(ValueError, match=r"estimate it on this scan"):
        gls_map(scan, GEOMETRY, _white_inverse_noise(other))


def test_gls_map_no_sample_in_the_map_raises():
    scan = make_scan()
    far = GEOMETRY.model_copy(update={"center": (RA0 + 0.1, DEC0)})

    with pytest.raises(ValueError, match=r"No valid sample"):
        gls_map(scan, far, _white_inverse_noise(scan))


def test_gls_map_mjd_of_the_first_sample():
    # The map takes the time of the first sample of the TOD.
    scan = make_scan()

    result = gls_map(scan, GEOMETRY, _white_inverse_noise(scan))

    assert result.observation.mjd == float(np.nanmin(scan.tod.time))


def test_gls_map_mean_elevation_of_the_samples_in_the_map():
    # The mean elevation of the boresight, in degrees, over the samples that enter
    # the map: a flagged sample, or one with every detector outside the map, does not
    # count, whatever its elevation.
    scan = make_scan()
    narrow = MapGeometry(nx=8, ny=18, pixel_size=PIXEL_SIZE, center=(RA0, DEC0))
    scan.tod.flags[:200] = False
    _, valid = _pointing_matrix(scan.pointing, scan.offsets, narrow)
    used = valid.any(axis=1) & scan.tod.flags
    assert 0 < used.sum() < used.size  # both kinds of samples are there
    scan.pointing.el[:] = np.where(used, np.linspace(0.6, 0.9, used.size), 1.5)

    result = gls_map(scan, narrow, _white_inverse_noise(scan))

    expected = np.rad2deg(scan.pointing.el[used].mean())
    mean_elevation = result.observation.mean_elevation
    assert mean_elevation == pytest.approx(expected, rel=1e-12)
    assert isinstance(mean_elevation, float)
