from itertools import pairwise

import numpy as np
import pytest

from tests.common import (
    ARCSEC,
    DEC0,
    MJD_START,
    PIXEL_SIZE,
    RA0,
    SAMPLE_RATE,
    make_two_passes,
    pixelized_source,
    with_signal,
)
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import (
    NoiseSims,
    SolverInfo,
    binned_map,
    estimate_inverse_noise,
    gls_map,
)
from tolomeo.mapmaking._binning import _bin
from tolomeo.mapmaking._destriper._baselines import (
    Baselines,
    _baseline_starts,
    _expand,
    _linked_baselines,
    _sum_baselines,
    remove_baselines,
)
from tolomeo.mapmaking._destriper._destripe import (
    _fit_plane,
    _plane_as_baselines,
    _solve_baselines,
    destripe,
)
from tolomeo.mapmaking._destriper._map import destriped_map
from tolomeo.mapmaking._destriper._operators import (
    _BLOCK,
    CommonModeOperator,
    DestripingOperator,
    _baseline_blocks,
)
from tolomeo.mapmaking._pointing import _pointing_matrix
from tolomeo.masks import RadiusMask
from tolomeo.scan import DestriperInfo, TimeOrderedData


def _tod(segments, n_det=2):
    """A TOD of n_det detectors sampled at SAMPLE_RATE, with the given subscans."""
    n_samples = segments[-1]
    return TimeOrderedData(
        signal=np.zeros((n_samples, n_det)),
        time=MJD_START + np.arange(n_samples) / SAMPLE_RATE / 86400,
        flags=np.ones(n_samples, dtype=bool),
        segments=np.array(segments, dtype=np.int64),
    )


# -----------------------------------------------------------------------------
# _baseline_starts
# -----------------------------------------------------------------------------


def test_baseline_starts_one_per_subscan():
    # Without a length, the baselines are the subscans: a copy of segments.
    tod = _tod([0, 600, 1000])

    starts = _baseline_starts(tod)

    np.testing.assert_array_equal(starts, [0, 600, 1000])
    assert starts is not tod.segments


@pytest.mark.parametrize(
    "samples, expected",
    [
        (200, [0, 200, 400, 600, 800, 1000]),  # 3 and 2 baselines of 200 samples
        (300, [0, 300, 600, 1000]),  # 600 / 300 = 2, 400 / 300 = 1.3: 1
        (2000, [0, 600, 1000]),  # longer than a subscan: one per subscan
    ],
)
def test_baseline_starts_with_a_length(samples, expected):
    # The length in seconds of `samples` samples: a subscan of n samples has
    # round(n / samples) baselines, at least one.
    tod = _tod([0, 600, 1000])

    starts = _baseline_starts(tod, samples / SAMPLE_RATE)

    np.testing.assert_array_equal(starts, expected)
    assert starts.dtype == np.int64


def test_baseline_starts_of_equal_length():
    # 1000 / 300 = 3.3: 3 baselines, of lengths that differ by one sample at most,
    # none across the end of the subscan.
    tod = _tod([0, 1000, 1500])

    starts = _baseline_starts(tod, 300 / SAMPLE_RATE)

    lengths = np.diff(starts)
    assert starts[0] == 0
    assert starts[-1] == 1500
    assert 1000 in starts
    np.testing.assert_array_equal(lengths[:3], [334, 333, 333])
    assert lengths.max() - lengths[:3].min() <= 500 - 333  # the second subscan


@pytest.mark.parametrize(
    "length, match",
    [
        (0.0, "must be positive"),
        (-1.0, "must be positive"),
        (0.5 / SAMPLE_RATE, "at least one sample"),
    ],
    ids=["zero", "negative", "below_one_sample"],
)
def test_baseline_starts_invalid_length_raises(length, match):
    with pytest.raises(ValueError, match=match):
        _baseline_starts(_tod([0, 600, 1000]), length)


# -----------------------------------------------------------------------------
# F and its transpose
# -----------------------------------------------------------------------------

STARTS = np.array([0, 3, 5, 9])  # 3 baselines of 3, 2 and 4 samples


def test_expand_repeats_every_offset_over_its_baseline():
    amplitudes = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])

    tod = _expand(amplitudes, STARTS)

    expected = np.repeat([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], [3, 2, 4], axis=0)
    np.testing.assert_array_equal(tod, expected)
    assert tod.shape == (9, 2)


def test_sum_baselines_sums_the_samples_of_every_baseline():
    values = np.arange(18.0).reshape(9, 2)

    sums = _sum_baselines(values, STARTS)

    expected = [values[i:j].sum(axis=0) for i, j in [(0, 3), (3, 5), (5, 9)]]
    np.testing.assert_allclose(sums, expected)
    assert sums.shape == (3, 2)


def test_sum_baselines_is_the_transpose_of_expand():
    # <F a, x> = <a, F^T x> for any a and x: the two operators of the destriper
    # are each the transpose of the other.
    rng = np.random.default_rng(3)
    amplitudes = rng.standard_normal((3, 2))
    values = rng.standard_normal((9, 2))

    left = np.sum(_expand(amplitudes, STARTS) * values)
    right = np.sum(amplitudes * _sum_baselines(values, STARTS))

    assert left == pytest.approx(right, rel=1e-12)


# -----------------------------------------------------------------------------
# _linked_baselines
# -----------------------------------------------------------------------------


def test_linked_baselines_keeps_the_largest_group():
    # 5 baselines of 3 samples. Detector 0 goes from pixel 1 to 5, and every baseline
    # shares a pixel with the next one only: the first and the last are linked through
    # all the others. Detector 1 is on the pixels 9 to 12, where detector 0 never goes:
    # its first two baselines are linked to each other, not to detector 0.
    first = [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 5, 5]
    second = [9, 9, 10, 10, 11, 11, 12, 4, 12, 0, 0, 0, 0, 0, 0]
    pixels = np.array([first, second], dtype=np.uintp).T
    used = np.ones(pixels.shape, dtype=bool)
    used[7, 1] = False  # flagged: its pixel 4 is not a link with detector 0
    used[9:, 1] = False  # outside the map

    linked = _linked_baselines(pixels, used, np.array([0, 3, 6, 9, 12, 15]), 13)

    assert linked.dtype == bool
    np.testing.assert_array_equal(linked, [[True, False]] * 5)


def test_linked_baselines_link_after_a_flagged_sample():
    # Pixel 5 links the two baselines only through the third sample, which comes after a
    # flagged one on the same pixel.
    pixels = np.array([[1], [5], [5], [5], [2], [2]], dtype=np.uintp)
    used = np.array([[True], [False], [True], [True], [True], [True]])

    linked = _linked_baselines(pixels, used, np.array([0, 3, 6]), 6)

    np.testing.assert_array_equal(linked, [[True], [True]])


def test_linked_baselines_all_linked_by_one_pixel():
    # Every baseline of the 3 detectors goes through pixel 0.
    pixels = np.array([[0, 0, 0], [1, 2, 3], [4, 5, 6], [0, 0, 0]], dtype=np.uintp)
    used = np.ones(pixels.shape, dtype=bool)

    linked = _linked_baselines(pixels, used, np.array([0, 2, 4]), 7)

    np.testing.assert_array_equal(linked, np.ones((2, 3), dtype=bool))


# -----------------------------------------------------------------------------
# Z: without the binned map
# -----------------------------------------------------------------------------

# 6 samples of 2 detectors on 3 pixels; the last sample of detector 1 is not used
# (outside the map: pixel 0, as from _pointing_matrix)
PIXELS = np.array([[0, 1], [1, 2], [2, 0], [0, 1], [1, 2], [2, 0]])
USED = np.ones((6, 2), dtype=bool)
USED[5, 1] = False
WEIGHTS = np.array([1.0, 3.0])


def _remove_binned_map(values, pixels, used, weights, n_pixels):
    r"""
    :math:`Z x`: a TOD without its binned map read back along the pointing.

    The binned map is :math:`(P^T C_n^{-1} P)^{-1} P^T C_n^{-1} x`, the mean of the used
    samples of every pixel weighted by the detectors (see ``_bin`` in
    ``mapmaking/_binning.py``); the samples that are not used (flagged, or outside the
    map) are 0 in the result, as they have no weight.

    It is the definition of Z on the whole TOD, which the operators never build: they
    are compared with it.
    """
    num = _bin(pixels, used, n_pixels, values=values, weights=weights)
    den = _bin(pixels, used, n_pixels, weights=weights)
    binned = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return np.subtract(values, binned[pixels], out=np.zeros_like(values), where=used)


def test_remove_binned_map_of_the_sky_is_zero():
    # A TOD that is a map read along the pointing is all in the map: Z removes it.
    sky = np.array([2.0, -1.0, 5.0])

    result = _remove_binned_map(sky[PIXELS], PIXELS, USED, WEIGHTS, 3)

    np.testing.assert_allclose(result, 0.0, atol=1e-12)


def test_remove_binned_map_weights_the_detectors():
    # Pixel 0 is seen twice by detector 0 (weight 1, values 1 and 3) and once by
    # detector 1 (weight 3, value 5; its other sample is not used): the binned value
    # is (1 + 3 + 3 * 5) / (1 + 1 + 3) = 3.8.
    values = np.zeros((6, 2))
    values[[0, 3], 0] = [1.0, 3.0]
    values[2, 1] = 5.0
    values[5, 1] = 100.0  # not used

    result = _remove_binned_map(values, PIXELS, USED, WEIGHTS, 3)

    np.testing.assert_allclose(result[[0, 3], 0], [1.0 - 3.8, 3.0 - 3.8])
    assert result[2, 1] == pytest.approx(5.0 - 3.8)


def test_remove_binned_map_zero_where_not_used():
    values = np.random.default_rng(1).standard_normal((6, 2))

    result = _remove_binned_map(values, PIXELS, USED, WEIGHTS, 3)

    assert result[5, 1] == 0.0


def test_remove_binned_map_is_a_projector():
    # Z removes the binned map: what is left has none, so Z Z x = Z x, and its
    # weighted sum over every pixel, P^T C_n^-1 Z x, is 0.
    values = np.random.default_rng(2).standard_normal((6, 2))

    once = _remove_binned_map(values, PIXELS, USED, WEIGHTS, 3)
    twice = _remove_binned_map(once, PIXELS, USED, WEIGHTS, 3)

    np.testing.assert_allclose(twice, once, atol=1e-12)
    for pixel in range(3):
        on_pixel = (PIXELS == pixel) & USED
        assert np.sum((WEIGHTS * once)[on_pixel]) == pytest.approx(0.0, abs=1e-12)


# -----------------------------------------------------------------------------
# DestripingOperator
# -----------------------------------------------------------------------------


def _operator():
    """The operator of the 6 samples of PIXELS, in 3 baselines of 2 samples."""
    return DestripingOperator(PIXELS, USED, np.array([0, 2, 4, 6]), WEIGHTS, 3)


def test_destriping_operator_is_symmetric():
    # A = F^T C_n^-1 Z F is symmetric: <A x, y> = <x, A y>, as the CG needs.
    rng = np.random.default_rng(4)
    x, y = rng.standard_normal(6), rng.standard_normal(6)
    operator = _operator()

    left = np.dot(operator.project(x), y)
    right = np.dot(x, operator.project(y))

    assert left == pytest.approx(right, rel=1e-12)


def test_destriping_operator_of_a_constant_is_zero():
    # An offset common to every baseline of every detector is a constant map: Z
    # removes it, and A has it in its kernel.
    result = _operator().project(np.ones(6))

    np.testing.assert_allclose(result, 0.0, atol=1e-12)


def test_destriping_operator_is_positive_semidefinite():
    x = np.random.default_rng(5).standard_normal(6)

    assert np.dot(x, _operator().project(x)) >= -1e-12


def test_destriping_operator_precondition():
    # M^-1 r: r over the used samples of the baseline times the weight. Baseline 2 of
    # detector 1 (the last 2 samples) has one used sample: 1 / (1 * 3).
    result = _operator().precondition(np.ones(6))

    expected = 1 / np.array(
        [[2 * 1.0, 2 * 3.0], [2 * 1.0, 2 * 3.0], [2 * 1.0, 1 * 3.0]]
    )
    np.testing.assert_allclose(result, expected.ravel())
    assert result.shape == (6,)


# -----------------------------------------------------------------------------
# destripe
# -----------------------------------------------------------------------------

GEOMETRY = MapGeometry(nx=30, ny=30, pixel_size=PIXEL_SIZE, center=(RA0, DEC0))


def _crossed_passes():
    """
    The two passes of make_two_passes, the second turned by 90 degrees around the
    centre: subscans along RA, then along Dec, as the scans of MISTRAL.
    """
    scan = make_two_passes()
    second = slice(scan.tod.n_samples // 2, None)
    coords = scan.pointing
    ra, dec = coords.ra.copy(), coords.dec.copy()
    ra[second] = RA0 + (coords.dec[second] - DEC0) / np.cos(DEC0)
    dec[second] = DEC0 + (coords.ra[second] - RA0) * np.cos(DEC0)
    turned = coords.model_copy(update={"ra": ra, "dec": dec})
    return scan.model_copy(update={"pointing": turned})


def _striped(scan, seed=6):
    """
    ``scan`` over a pixelized source, every subscan of every detector with its own
    offset, without noise: the model of the destriper holds exactly. Return the scan
    and the offsets, ``(n_subscans, n_det)``.
    """
    _, signal = pixelized_source(scan, GEOMETRY, 1.0)
    segments = scan.tod.segments
    rng = np.random.default_rng(seed)
    offsets = rng.normal(0.0, 0.3, (len(segments) - 1, scan.tod.n_det))
    stripes = np.repeat(offsets, np.diff(segments), axis=0)
    return with_signal(scan, signal + stripes), offsets


def _null_modes(scan):
    """Offsets that A cannot see: its eigenvalues that are 0, from A built in full."""
    pixels, used = _pointing_matrix(scan.pointing, scan.offsets, GEOMETRY)
    weights = np.ones(scan.tod.n_det)
    operator = DestripingOperator(
        pixels, used, scan.tod.segments, weights, GEOMETRY.n_pixels
    )
    n = (len(scan.tod.segments) - 1) * scan.tod.n_det
    matrix = np.column_stack([operator.project(e) for e in np.eye(n)])
    eigenvalues = np.linalg.eigvalsh(matrix)
    return int(np.sum(np.abs(eigenvalues) < 1e-9 * eigenvalues.max()))


def test_destriper_needs_crossed_scans():
    # With the subscans all along RA an offset of a row is a stripe of the sky: A
    # cannot tell them apart, and has many null modes. Along RA and Dec only the
    # offset common to all is left, which the map takes.
    assert _null_modes(make_two_passes()) > 1
    assert _null_modes(_crossed_passes()) == 1


def test_destripe_finds_the_offsets():
    # One baseline per subscan, as the offsets: they come back up to their mean.
    scan, offsets = _striped(_crossed_passes())

    baselines = destripe(scan, GEOMETRY, common_mode=False, tol=1e-10)

    np.testing.assert_array_equal(baselines.starts, scan.tod.segments)
    np.testing.assert_allclose(
        baselines.amplitudes, offsets - offsets.mean(), atol=1e-8
    )
    assert baselines.amplitudes.mean() == pytest.approx(0.0, abs=1e-12)
    assert 0 < baselines.n_iter < 300
    assert baselines.residual <= 1e-10
    assert baselines.converged
    assert baselines.common_mode is None


def _repeated(scan, times):
    """``scan`` observed ``times`` times, one after the other: more subscans per pixel."""
    n_samples, n_subscans = scan.tod.n_samples, len(scan.tod.segments) - 1
    rows = np.tile(np.arange(n_samples), times)
    starts = np.arange(times)[:, None] * n_samples + scan.tod.segments[:-1]
    assert starts.shape == (times, n_subscans)
    tod = scan.tod.model_copy(
        update={
            "signal": scan.tod.signal[rows],
            "flags": scan.tod.flags[rows],
            "time": MJD_START + np.arange(len(rows)) / SAMPLE_RATE / 86400,
            "segments": np.append(starts.ravel(), len(rows)),
            "chunks": np.array([0, len(rows)]),
        }
    )
    names = ["ra", "dec", "par_angle", "az", "el", "source_ra", "source_dec"]
    coords = scan.pointing.model_copy(
        update={name: getattr(scan.pointing, name)[rows] for name in names}
    )
    return scan.model_copy(update={"tod": tod, "pointing": coords})


def _noisy(rms=0.05, seed=21, times=1):
    """
    The crossed passes, observed ``times`` times, with white noise, offsets and a common
    mode, without sky.
    """
    scan = _repeated(_crossed_passes(), times)
    rng = np.random.default_rng(seed)
    segments = scan.tod.segments
    offsets = rng.normal(0.0, 0.3, (len(segments) - 1, scan.tod.n_det))
    signal = np.repeat(offsets, np.diff(segments), axis=0)
    signal += np.cumsum(rng.normal(0.0, 0.1, scan.tod.n_samples))[:, None]
    signal += rng.normal(0.0, rms, signal.shape)
    return with_signal(scan, signal)


def _with_an_isolated_subscan(level=-20.0):
    """
    The crossed passes with the first subscan moved to the edge of the map, where the
    detectors 1 and 2 are alone; ``level`` is added to these two.
    """
    scan = _noisy()
    dec, signal = scan.pointing.dec.copy(), scan.tod.signal.copy()
    first = slice(*scan.tod.segments[:2])
    dec[first] -= 50 * ARCSEC
    signal[first, 1:3] += level
    moved = scan.pointing.model_copy(update={"dec": dec})
    return with_signal(scan.model_copy(update={"pointing": moved}), signal)


@pytest.mark.parametrize("common_mode", [True, False])
def test_destripe_levels_the_offsets_without_comparison(common_mode):
    # 20 K that nothing in the data tells from the sky: they do not stay in the TOD, and
    # they do not change the rest of the map.
    scan = _with_an_isolated_subscan()
    same = _with_an_isolated_subscan(level=0.0)

    baselines = destripe(scan, GEOMETRY, common_mode=common_mode)
    cleaned = remove_baselines(scan, baselines).tod.signal

    image = destriped_map(scan, GEOMETRY, baselines).image
    expected = destriped_map(
        same, GEOMETRY, destripe(same, GEOMETRY, common_mode=common_mode)
    ).image
    shift = 0 if common_mode else np.nanmedian(image - expected)  # mean of the offsets
    np.testing.assert_allclose(image, expected + shift, atol=1e-6)
    levels = cleaned[slice(*scan.tod.segments[:2])].mean(axis=0)
    np.testing.assert_allclose(levels[1:3], np.nanmedian(image), atol=0.02)


def test_destripe_tells_the_offsets_without_comparison(capsys):
    destripe(_with_an_isolated_subscan(), GEOMETRY)
    assert "2 of 64 offsets have no pixel in common" in capsys.readouterr().out

    destripe(_noisy(), GEOMETRY)
    assert "no pixel in common" not in capsys.readouterr().out


# -----------------------------------------------------------------------------
# destriped_map
# -----------------------------------------------------------------------------


def test_destriped_map_gives_the_sky_back():
    # Without noise the map of the TOD without the offsets is the sky, plus the mean
    # of the offsets, which the baselines leave to the map.
    scan, offsets = _striped(_crossed_passes())
    sky, _ = pixelized_source(scan, GEOMETRY, 1.0)
    baselines = destripe(scan, GEOMETRY, common_mode=False, tol=1e-10)

    result = destriped_map(scan, GEOMETRY, baselines)

    seen = result.hits > 0
    np.testing.assert_allclose(
        result.image[seen], sky[seen] + offsets.mean(), atol=1e-8
    )
    assert np.all(np.isnan(result.image[~seen]))
    assert result.image.shape == (GEOMETRY.ny, GEOMETRY.nx)


def test_destriped_map_fields():
    # The hits are integers; with the same weight for every detector the weight map
    # is the hits; the map needs no solver, and the one of the baselines is in
    # `destriper`; the metadata are the ones of the scan.
    scan, _ = _striped(_crossed_passes())
    baselines = destripe(scan, GEOMETRY, tol=1e-10)

    result = destriped_map(scan, GEOMETRY, baselines)

    assert result.hits.dtype == np.int64
    assert result.hits.sum() == scan.tod.n_samples * scan.tod.n_det  # all inside
    np.testing.assert_allclose(result.weights, result.hits)
    assert result.solver == SolverInfo(name="binned", n_iter=0, residual=0.0)
    assert result.destriper == DestriperInfo(
        n_modes=1,
        n_iter=baselines.n_iter,
        residual=baselines.residual,
        converged=True,
    )
    assert result.unit == scan.tod.unit
    assert result.observation.source_name == scan.pointing.source_name
    assert result.observation.mjd == pytest.approx(scan.tod.time.min())


@pytest.mark.parametrize(
    "field, value, match",
    [
        ("starts", np.array([0, 10, 20]), "end at sample 20"),
        ("amplitudes", np.zeros((16, 3)), "have 3 detectors"),
    ],
)
def test_destriped_map_baselines_of_another_scan_raise(field, value, match):
    scan, _ = _striped(_crossed_passes())
    baselines = destripe(scan, GEOMETRY).model_copy(update={field: value})

    with pytest.raises(ValueError, match=match):
        destriped_map(scan, GEOMETRY, baselines)


def test_destriped_map_min_hits_frac():
    # As in gls_map: the pixels with fewer hits than the fraction of the maximum are left
    # empty, also in the error, and the others do not change. The errors do, by little:
    # the samples of the empty pixels have no noise in the simulations.
    scan = _noisy()
    baselines = destripe(scan, GEOMETRY)
    whole = destriped_map(scan, GEOMETRY, baselines, error_sims=2)

    result = destriped_map(scan, GEOMETRY, baselines, min_hits_frac=0.5, error_sims=2)

    keep = whole.hits >= 0.5 * whole.hits.max()
    assert 0 < keep.sum() < np.sum(whole.hits > 0)
    np.testing.assert_array_equal(result.hits, np.where(keep, whole.hits, 0))
    np.testing.assert_array_equal(result.image, np.where(keep, whole.image, np.nan))
    np.testing.assert_array_equal(
        np.isfinite(result.error), keep & np.isfinite(whole.error)
    )


@pytest.mark.parametrize("frac", [-0.1, 1.0])
def test_destriped_map_invalid_min_hits_frac_raises(frac):
    scan = _noisy()
    baselines = destripe(scan, GEOMETRY)
    with pytest.raises(ValueError, match=r"`min_hits_frac` must be in \[0, 1\)"):
        destriped_map(scan, GEOMETRY, baselines, min_hits_frac=frac)


def _rms(values):
    return np.sqrt(np.mean(np.square(values)))


@pytest.mark.parametrize("common_mode", [True, False])
def test_destriped_map_error(common_mode):
    # The map has no sky: it is noise, and its rms is the one of the errors. Not the
    # scatter of image / error: with few subscans the error of a pixel has a large error.
    scan = _noisy(times=4)
    if not common_mode:  # leave the offsets only
        true = scan.tod.signal
        scan = with_signal(scan, true - true.mean(axis=1, keepdims=True))
    before = scan.tod.signal.copy()
    baselines = destripe(scan, GEOMETRY, common_mode=common_mode)

    result = destriped_map(scan, GEOMETRY, baselines, error_sims=10)

    observed = result.hits > 0  # by 4 subscans at least
    np.testing.assert_array_equal(np.isfinite(result.error), observed)
    noise_sims = NoiseSims(n_sims=10, n_failed=0, seed=1, error_from="data")
    assert result.noise_sims == noise_sims
    ratio = _rms(result.error[observed]) / _rms(result.image[observed])
    assert ratio == pytest.approx(1, abs=0.15)
    np.testing.assert_array_equal(scan.tod.signal, before)


def test_destriped_map_error_of_noise_correlated_between_the_detectors():
    # In every subscan the detectors drift together, each one with its own coefficient:
    # the destriper with one common mode leaves it in the map, and the error has it. The
    # error of independent samples does not.
    rms = 0.05
    scan = _noisy(rms, times=4)
    segments = scan.tod.segments
    slopes = np.random.default_rng(3).normal(0.0, 0.3, len(segments) - 1)
    drift = np.concatenate(
        [
            slope * np.linspace(-1, 1, stop - start)
            for slope, (start, stop) in zip(slopes, pairwise(segments), strict=True)
        ]
    )
    scan = with_signal(scan, scan.tod.signal + drift[:, None] * TWO_MODES[:, 1])
    baselines = destripe(scan, GEOMETRY)

    result = destriped_map(scan, GEOMETRY, baselines, error_sims=10)

    observed = result.hits > 0
    image = result.image[observed]
    assert _rms(result.error[observed]) / _rms(image) == pytest.approx(1, abs=0.2)
    assert _rms(rms / np.sqrt(result.hits[observed])) / _rms(image) < 0.5


def test_destriped_map_error_with_few_subscans():
    # The map is made from the same subscans as its error, which would be too small: with
    # n of them by sqrt(1 - 1 / n). It is corrected, and with one subscan it is not known.
    geometry = GEOMETRY
    images, errors = [], []
    for seed in range(20):
        scan = _noisy(seed=seed)
        result = destriped_map(scan, geometry, destripe(scan, geometry), error_sims=5)
        images.append(result.image)
        errors.append(result.error)

    pixels, used = _pointing_matrix(scan.pointing, scan.offsets, geometry)
    n_subscans = sum(
        _bin(pixels[start:stop], used[start:stop], geometry.n_pixels) > 0
        for start, stop in pairwise(scan.tod.segments)
    ).reshape(result.image.shape)
    np.testing.assert_array_equal(np.isfinite(result.error), n_subscans > 1)
    for n in (2, 3):
        same = n_subscans == n
        ratio = _rms([x[same] for x in errors]) / _rms([x[same] for x in images])
        assert ratio == pytest.approx(1, abs=0.15)


def test_destriped_map_error_is_added_to_the_same_map():
    scan = _noisy()
    baselines = destripe(scan, GEOMETRY)

    without = destriped_map(scan, GEOMETRY, baselines)
    result = destriped_map(scan, GEOMETRY, baselines, error_sims=2)

    assert without.error is None
    assert without.noise_sims is None
    np.testing.assert_array_equal(result.image, without.image)
    np.testing.assert_array_equal(result.hits, without.hits)


def test_destriped_map_error_seed():
    scan = _noisy()
    baselines = destripe(scan, GEOMETRY)

    def error(seed):
        return destriped_map(scan, GEOMETRY, baselines, error_sims=2, seed=seed)

    np.testing.assert_array_equal(error(4).error, error(4).error)
    assert np.nanmax(np.abs(error(4).error - error(5).error)) > 0
    # None: a new seed, saved in the result
    drawn = error(None)
    np.testing.assert_array_equal(error(drawn.noise_sims.seed).error, drawn.error)


def test_destriped_map_error_uses_the_settings_of_the_baselines(monkeypatch):
    scan = _noisy()
    mask = RadiusMask(radius=0.5)
    baselines = destripe(scan, GEOMETRY, baseline_length=0.5, mask=mask)
    assert baselines.baseline_length == 0.5
    assert baselines.mask == mask
    calls = []

    def recorded(*args, **kwargs):
        calls.append(kwargs)
        return _solve_baselines(*args, **kwargs)

    monkeypatch.setattr("tolomeo.mapmaking._destriper._map._solve_baselines", recorded)
    destriped_map(scan, GEOMETRY, baselines, error_sims=2)

    assert len(calls) == 2
    for call in calls:
        assert call["baseline_length"] == 0.5
        assert call["mask"] == mask


def test_destriped_map_error_hides_the_messages_of_the_solver(capsys):
    scan = _noisy()
    baselines = destripe(scan, GEOMETRY)
    capsys.readouterr()  # drops the messages of the destriper of the data

    destriped_map(scan, GEOMETRY, baselines, error_sims=2)

    out = capsys.readouterr().out
    assert "Simulation 2 of 2... [100%]" in out
    assert "[CG" not in out
    assert "Removed a plane" not in out


def test_destriped_map_error_without_comparison():
    # The level of the two detectors does not enter the noise of the simulations.
    scans = _with_an_isolated_subscan(), _with_an_isolated_subscan(level=0.0)

    errors = [
        destriped_map(scan, GEOMETRY, destripe(scan, GEOMETRY), error_sims=2).error
        for scan in scans
    ]

    np.testing.assert_allclose(errors[0], errors[1], rtol=1e-4)


def test_destriped_map_error_not_converged_warns(monkeypatch):
    scan = _noisy()
    baselines = destripe(scan, GEOMETRY)

    def interrupted(*args, **kwargs):
        return _solve_baselines(*args, **kwargs, maxiter=1)

    target = "tolomeo.mapmaking._destriper._map._solve_baselines"
    monkeypatch.setattr(target, interrupted)
    with pytest.warns(RuntimeWarning) as record:
        result = destriped_map(scan, GEOMETRY, baselines, error_sims=2)

    # one for all the simulations, and not one each
    assert len(record) == 1
    assert "2 of the 2 simulations" in str(record[0].message)
    assert result.noise_sims.n_failed == 2
    assert result.destriper.converged  # the map of the data is the one of baselines


def test_destriped_map_one_simulation_raises():
    scan = _noisy()
    baselines = destripe(scan, GEOMETRY)
    with pytest.raises(ValueError, match="`error_sims` must be at least 2"):
        destriped_map(scan, GEOMETRY, baselines, error_sims=1)


# -----------------------------------------------------------------------------
# remove_baselines
# -----------------------------------------------------------------------------


def _baselines(scan, with_common_mode, seed=15):
    """Random offsets, one per subscan, and common modes, not fitted on ``scan``."""
    rng = np.random.default_rng(seed)
    starts = scan.tod.segments
    return Baselines(
        amplitudes=rng.standard_normal((len(starts) - 1, scan.tod.n_det)),
        starts=starts,
        n_iter=1,
        residual=0.0,
        converged=True,
        common_mode=(
            rng.standard_normal((scan.tod.n_samples, 2)) if with_common_mode else None
        ),
        coefficients=TWO_MODES if with_common_mode else None,
    )


@pytest.mark.parametrize("with_common_mode", [True, False])
def test_remove_baselines_leaves_the_rest_of_the_signal(with_common_mode):
    # y = sky + a_kj + sum_q c_tq G_jq, written one detector and one subscan at a time:
    # what is left is the sky.
    scan = _crossed_passes()
    _, sky = pixelized_source(scan, GEOMETRY, 1.0)
    baselines = _baselines(scan, with_common_mode)
    signal = sky.copy()
    for k, (i, j) in enumerate(pairwise(baselines.starts)):
        for det in range(scan.tod.n_det):
            signal[i:j, det] += baselines.amplitudes[k, det]
            if with_common_mode:
                modes = baselines.common_mode[i:j] * baselines.coefficients[det]
                signal[i:j, det] += modes.sum(axis=1)

    result = remove_baselines(with_signal(scan, signal), baselines)

    np.testing.assert_allclose(result.tod.signal, sky, atol=1e-12)


def test_remove_baselines_changes_only_the_signal_of_a_copy():
    scan, _ = _striped(_crossed_passes())
    before = scan.tod.signal.copy()

    result = remove_baselines(scan, _baselines(scan, with_common_mode=True))

    np.testing.assert_array_equal(scan.tod.signal, before)
    assert not np.array_equal(result.tod.signal, before)
    np.testing.assert_array_equal(result.tod.flags, scan.tod.flags)
    np.testing.assert_array_equal(result.tod.segments, scan.tod.segments)
    np.testing.assert_array_equal(result.pointing.ra, scan.pointing.ra)
    np.testing.assert_array_equal(result.offsets["lon"], scan.offsets["lon"])
    assert result.tod.unit == scan.tod.unit


@pytest.mark.parametrize("common_mode", [True, False])
def test_maps_keep_the_destriper(common_mode):
    # Also after a patch: the maps of the scan say how its offsets were found.
    scan = _noisy()
    scan.tod.flags[300:320] = False
    options = {"common_mode": common_mode, "baseline_length": 0.5, "maxiter": 2}
    with pytest.warns(RuntimeWarning, match="The destriper did not converge"):
        baselines = destripe(scan, GEOMETRY, **options)
    clean = remove_baselines(scan, baselines).patch(where="flag")
    inv_noise = estimate_inverse_noise(clean, nperseg=64)

    expected = DestriperInfo(
        n_modes=int(common_mode),
        n_iter=baselines.n_iter,
        residual=baselines.residual,
        converged=False,
        baseline_length=0.5,
    )
    assert clean.tod.destriper == expected
    assert binned_map(clean, GEOMETRY).destriper == expected
    assert gls_map(clean, GEOMETRY, inv_noise, tol=0.1).destriper == expected
    assert destriped_map(scan, GEOMETRY, baselines).destriper == expected
    assert binned_map(scan, GEOMETRY).destriper is None


@pytest.mark.parametrize("common_mode", [True, False])
def test_remove_baselines_then_binned_map_is_the_destriped_map(common_mode):
    # With the same weight for every detector the destriped map is the binned map of the
    # scan without the offsets and the common mode: no plane is left to remove.
    scan, _ = _striped(_crossed_passes())
    baselines = destripe(scan, GEOMETRY, common_mode=common_mode)

    result = binned_map(remove_baselines(scan, baselines), GEOMETRY)

    expected = destriped_map(scan, GEOMETRY, baselines)
    np.testing.assert_allclose(result.image, expected.image, atol=1e-12)
    np.testing.assert_array_equal(result.hits, expected.hits)


@pytest.mark.parametrize(
    "field, value, match",
    [
        ("starts", np.array([0, 10, 20]), "end at sample 20"),
        ("amplitudes", np.zeros((16, 3)), "have 3 detectors"),
    ],
)
def test_remove_baselines_of_another_scan_raise(field, value, match):
    scan = _crossed_passes()
    baselines = _baselines(scan, True).model_copy(update={field: value})

    with pytest.raises(ValueError, match=match):
        remove_baselines(scan, baselines)


# -----------------------------------------------------------------------------
# DestripingOperator against its definition
# -----------------------------------------------------------------------------


def _definition(values, pixels, used, starts, weights, n_pixels):
    """F^T C_n^-1 Z of a TOD, with the functions of every factor: the reference."""
    weighted = _remove_binned_map(values, pixels, used, weights, n_pixels) * weights
    return _sum_baselines(weighted, starts).ravel()


def _crossed_problem():
    """Pointing, used samples, baselines and unequal weights of _crossed_passes."""
    scan, _ = _striped(_crossed_passes())
    pixels, used = _pointing_matrix(scan.pointing, scan.offsets, GEOMETRY)
    weights = np.array([1.0, 2.0, 0.5, 3.0])
    return scan, pixels, used, scan.tod.segments, weights


def test_destriping_operator_by_hand():
    # One detector of weight 1, baselines over pixels [0, 0, 1] and [1, 2, 2]:
    # B = [[2, 0], [1, 1], [0, 2]], M = [2, 2, 2], D = [3, 3], and
    # A = D - B^T M^-1 B = [[0.5, -0.5], [-0.5, 0.5]].
    pixels = np.array([[0], [0], [1], [1], [2], [2]])
    used = np.ones((6, 1), dtype=bool)
    operator = DestripingOperator(pixels, used, np.array([0, 3, 6]), np.ones(1), 3)

    matrix = np.column_stack([operator.project(e) for e in np.eye(2)])

    np.testing.assert_allclose(matrix, [[0.5, -0.5], [-0.5, 0.5]], atol=1e-12)


def test_destriping_operator_project_is_its_definition():
    # A x = F^T C_n^-1 Z F x, with Z, F and F^T done on the TOD.
    scan, pixels, used, starts, weights = _crossed_problem()
    operator = DestripingOperator(pixels, used, starts, weights, GEOMETRY.n_pixels)
    x = np.random.default_rng(7).standard_normal((len(starts) - 1) * scan.tod.n_det)

    expected = _definition(
        _expand(x.reshape(-1, scan.tod.n_det), starts),
        pixels,
        used,
        starts,
        weights,
        GEOMETRY.n_pixels,
    )

    np.testing.assert_allclose(operator.project(x), expected, rtol=1e-10, atol=1e-10)


def test_destriping_operator_right_hand_side_is_its_definition():
    # b = F^T C_n^-1 Z y, with Z and F^T done on the TOD.
    scan, pixels, used, starts, weights = _crossed_problem()
    operator = DestripingOperator(pixels, used, starts, weights, GEOMETRY.n_pixels)

    result = operator.right_hand_side(scan.tod.signal)

    expected = _definition(
        scan.tod.signal, pixels, used, starts, weights, GEOMETRY.n_pixels
    )
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)


# -----------------------------------------------------------------------------
# CommonModeOperator
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "starts",
    [
        [0, 100],
        [0, _BLOCK, 3 * _BLOCK, 3 * _BLOCK + 1],
        [*range(0, 5 * _BLOCK, 300), 5 * _BLOCK],
    ],
    ids=["one_short", "long", "many_short"],
)
def test_baseline_blocks_cover_whole_baselines(starts):
    # Every baseline is in one block, in order; only the last block can be short.
    blocks = _baseline_blocks(np.array(starts))

    assert [first for first, _, _ in blocks] == [0] + [last for _, last, _ in blocks][
        :-1
    ]
    assert blocks[-1][1] == len(starts) - 1
    for first, last, rows in blocks:
        assert (rows.start, rows.stop) == (starts[first], starts[last])
    assert all(rows.stop - rows.start >= _BLOCK for _, _, rows in blocks[:-1])


# two common modes for the 4 detectors: the same for all, and one that they see with
# different coefficients
TWO_MODES = np.column_stack([np.ones(4), [1.0, 0.5, -0.5, -1.0]])


def _common_mode_operator(problem, workers=1, coefficients=None):
    _, pixels, used, starts, weights = problem
    return CommonModeOperator(
        pixels, used, starts, weights, GEOMETRY.n_pixels, workers, coefficients
    )


def _crossed_problem_with_flags():
    """As _crossed_problem, with some samples not used: alone, and for all detectors."""
    scan, pixels, used, starts, weights = _crossed_problem()
    used = used.copy()
    used[::7, 1] = False
    used[40:60] = False
    return scan, pixels, used, starts, weights


def _common_mode_definition(problem, values, coefficients=None):
    """F^T C_n^-1 Z of a TOD, done on the whole TOD: the reference."""
    _, pixels, used, starts, weights = problem
    if coefficients is None:
        coefficients = np.ones((len(weights), 1))
    weighted = weights * _remove_binned_map(
        values, pixels, used, weights, GEOMETRY.n_pixels
    )
    modes = np.einsum("tj,jq->tq", weighted, coefficients)
    return np.concatenate([_sum_baselines(weighted, starts).ravel(), modes.ravel()])


def _unknowns(problem, seed=8, coefficients=None):
    """Random offsets and common modes, the vector of both and the TOD F x."""
    scan, _, _, starts, _ = problem
    if coefficients is None:
        coefficients = np.ones((scan.tod.n_det, 1))
    rng = np.random.default_rng(seed)
    offsets = rng.standard_normal((len(starts) - 1, scan.tod.n_det))
    common_mode = rng.standard_normal((scan.tod.n_samples, coefficients.shape[1]))
    x = np.concatenate([offsets.ravel(), common_mode.ravel()])
    modes = np.einsum("tq,jq->tj", common_mode, coefficients)
    return x, _expand(offsets, starts) + modes


COEFFICIENTS = pytest.mark.parametrize(
    "coefficients", [None, TWO_MODES], ids=["one_mode", "two_modes"]
)


@COEFFICIENTS
@pytest.mark.parametrize("workers", [1, 3])
def test_common_mode_operator_project_is_its_definition(
    monkeypatch, workers, coefficients
):
    # A x = F^T C_n^-1 Z F x, with F x the offsets plus the common mode, also when the
    # TOD is cut into many blocks and shared among the threads.
    monkeypatch.setattr("tolomeo.mapmaking._destriper._operators._BLOCK", 100)
    problem = _crossed_problem_with_flags()
    x, model = _unknowns(problem, coefficients=coefficients)

    result = _common_mode_operator(problem, workers, coefficients).project(x)

    expected = _common_mode_definition(problem, model, coefficients)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)


def test_common_mode_operator_coefficients_of_1_are_the_default():
    problem = _crossed_problem_with_flags()
    x, _ = _unknowns(problem)

    default = _common_mode_operator(problem)
    result = _common_mode_operator(problem, coefficients=np.ones((4, 1)))

    np.testing.assert_allclose(result.project(x), default.project(x), rtol=1e-12)
    np.testing.assert_allclose(result.precondition(x), default.precondition(x))


@COEFFICIENTS
def test_common_mode_operator_right_hand_side_is_its_definition(coefficients):
    # b = F^T C_n^-1 Z y. The samples that are not used do not matter, NaN included.
    problem = _crossed_problem_with_flags()
    signal = problem[0].tod.signal
    expected = _common_mode_definition(problem, signal, coefficients)
    signal = np.where(problem[2], signal, np.nan)
    operator = _common_mode_operator(problem, coefficients=coefficients)

    result = operator.right_hand_side(signal)

    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)


@COEFFICIENTS
def test_common_mode_operator_is_symmetric_and_positive_semidefinite(coefficients):
    problem = _crossed_problem_with_flags()
    operator = _common_mode_operator(problem, coefficients=coefficients)
    x, _ = _unknowns(problem, seed=9, coefficients=coefficients)
    y, _ = _unknowns(problem, seed=10, coefficients=coefficients)

    assert operator.project(x) @ y == pytest.approx(x @ operator.project(y), rel=1e-10)
    assert x @ operator.project(x) > 0


def test_common_mode_operator_kernel():
    # What the map can take is in the kernel: a constant, on the offsets or on the
    # common mode, and a constant moved from the offsets of a baseline to its common
    # mode, which does not change F x.
    problem = _crossed_problem_with_flags()
    scan, _, _, starts, _ = problem
    operator = _common_mode_operator(problem)
    n_offsets = (len(starts) - 1) * scan.tod.n_det
    on_offsets = np.zeros(n_offsets + scan.tod.n_samples)
    on_offsets[:n_offsets] = 1.0
    moved = np.zeros_like(on_offsets)
    moved[: scan.tod.n_det] = 1.0  # the first baseline, every detector
    moved[n_offsets : n_offsets + starts[1]] = -1.0

    for x in (on_offsets, 1.0 - on_offsets, moved):
        np.testing.assert_allclose(operator.project(x), 0.0, atol=1e-10)


def test_common_mode_operator_hardly_sees_a_gradient_of_the_sky():
    # A gradient of the sky is a common mode plus an offset per detector, up to the size
    # of a pixel: x . A x, the chi2 that it leaves, is almost 0 compared with x . D x.
    problem = _crossed_problem()
    _, pixels, _, starts, _ = problem
    column = (pixels % GEOMETRY.nx).astype(float)
    column -= column.mean()
    common_mode = column.mean(axis=1)
    offset = (column - common_mode[:, None]).mean(axis=0)
    x = np.concatenate([np.tile(offset, len(starts) - 1), common_mode])
    operator = _common_mode_operator(problem)

    left = x @ operator.project(x)

    total = x @ (x * (1 / operator.precondition(np.ones_like(x))))
    assert 0 <= left < 1e-2 * total


def test_common_mode_operator_precondition():
    # The diagonal of F^T C_n^-1 F by hand, for the 6 samples of PIXELS in 3 baselines:
    # sample 5 has only detector 0. Sample 2, not used by any detector, gives 0.
    used = USED.copy()
    used[2] = False
    operator = CommonModeOperator(PIXELS, used, np.array([0, 2, 4, 6]), WEIGHTS, 3)

    result = operator.precondition(np.ones(12))

    offsets = 1 / np.array([2 * 1.0, 2 * 3.0, 1 * 1.0, 1 * 3.0, 2 * 1.0, 1 * 3.0])
    common_mode = [1 / 4, 1 / 4, 0.0, 1 / 4, 1 / 4, 1 / 1]
    np.testing.assert_allclose(result, np.concatenate([offsets, common_mode]))

    # with a second mode, seen with coefficients 2 and -1: the sum of w_j G_j^2 is
    # 1 * 4 + 3 * 1 = 7, and 4 for sample 5. The two modes of a sample are next to
    # each other in the unknowns
    operator = CommonModeOperator(
        PIXELS,
        used,
        np.array([0, 2, 4, 6]),
        WEIGHTS,
        3,
        coefficients=np.array([[1.0, 2.0], [1.0, -1.0]]),
    )
    second = [1 / 7, 1 / 7, 0.0, 1 / 7, 1 / 7, 1 / 4]
    modes = np.column_stack([common_mode, second])
    np.testing.assert_allclose(
        operator.precondition(np.ones(18)), np.concatenate([offsets, modes.ravel()])
    )


# -----------------------------------------------------------------------------
# destripe and destriped_map with the common mode
# -----------------------------------------------------------------------------


def _with_atmosphere(scan, seed=11):
    """``scan`` with a random walk, the same for all the detectors: a red atmosphere."""
    rng = np.random.default_rng(seed)
    atmosphere = np.cumsum(rng.normal(0.0, 0.1, scan.tod.n_samples))
    return with_signal(scan, scan.tod.signal + atmosphere[:, None]), atmosphere


def _error(result, sky):
    """Map minus sky on the pixels seen, without its mean."""
    seen = result.hits > 0
    error = result.image[seen] - sky[seen]
    return error - error.mean()


def test_destripe_with_the_common_mode_gives_the_sky_back():
    # Offsets and common mode without white noise: the model holds exactly, so the map
    # is the sky up to its mean. Without the common mode in the model it is not.
    striped, _ = _striped(_crossed_passes())
    sky, _ = pixelized_source(striped, GEOMETRY, 1.0)
    scan, _ = _with_atmosphere(striped)

    baselines = destripe(scan, GEOMETRY, tol=1e-11, workers=2)
    offsets_only = destripe(scan, GEOMETRY, common_mode=False, tol=1e-11)

    assert baselines.converged
    error = _error(destriped_map(scan, GEOMETRY, baselines), sky)
    np.testing.assert_allclose(error, 0.0, atol=1e-7)
    assert _error(destriped_map(scan, GEOMETRY, offsets_only), sky).std() > 0.05


def test_destripe_common_mode_is_what_the_detectors_share():
    # The offsets of a baseline have zero mean over the detectors; with the common mode
    # they are the noise put in, up to a constant.
    striped, offsets = _striped(_crossed_passes())
    scan, atmosphere = _with_atmosphere(striped)

    baselines = destripe(scan, GEOMETRY, tol=1e-11)

    assert baselines.common_mode.shape == (scan.tod.n_samples, 1)
    np.testing.assert_array_equal(baselines.coefficients, np.ones((4, 1)))
    np.testing.assert_allclose(baselines.amplitudes.mean(axis=1), 0.0, atol=1e-12)
    noise = _expand(offsets, scan.tod.segments) + atmosphere[:, None]
    found = (
        _expand(baselines.amplitudes, baselines.starts)
        + baselines.common_mode @ baselines.coefficients.T
    )
    np.testing.assert_allclose(found - found.mean(), noise - noise.mean(), atol=1e-7)


def _with_two_modes(scan):
    """``scan`` with the two common modes of TWO_MODES, two independent random walks."""
    scan, _ = _with_atmosphere(scan)
    second, _ = _with_atmosphere(with_signal(scan, 0 * scan.tod.signal), seed=12)
    return with_signal(scan, scan.tod.signal + second.tod.signal * TWO_MODES[:, 1])


def test_solve_baselines_with_two_modes_gives_the_sky_back():
    # Two common modes, the second seen by every detector with its own coefficient, and
    # no white noise: the model holds exactly and the map is the sky up to its mean. With
    # one mode only, the second stays in the map. The pixels with one sample are left out:
    # 4 detectors are few for two modes there, and their level is not determined.
    striped, _ = _striped(_crossed_passes())
    sky, _ = pixelized_source(striped, GEOMETRY, 1.0)
    scan = _with_two_modes(striped)

    baselines = _solve_baselines(scan, GEOMETRY, None, TWO_MODES, tol=1e-11)
    one_mode = destripe(scan, GEOMETRY, tol=1e-11)

    assert baselines.converged
    assert baselines.common_mode.shape == (scan.tod.n_samples, 2)
    np.testing.assert_array_equal(baselines.coefficients, TWO_MODES)
    np.testing.assert_allclose(baselines.amplitudes.mean(axis=1), 0.0, atol=1e-12)
    result = destriped_map(scan, GEOMETRY, baselines, min_hits_frac=0.1)
    np.testing.assert_allclose(_error(result, sky), 0.0, atol=1e-6)
    result = destriped_map(scan, GEOMETRY, one_mode, min_hits_frac=0.1)
    assert _error(result, sky).std() > 0.1


def test_solve_baselines_with_two_modes_levels_the_isolated_offsets():
    # As with one mode: the 20 K of the detectors 1 and 2 in the first subscan, alone at
    # the edge of the map, do not stay in the TOD.
    scan = _with_two_modes(_with_an_isolated_subscan())

    baselines = _solve_baselines(scan, GEOMETRY, None, TWO_MODES)

    cleaned = remove_baselines(scan, baselines).tod.signal
    levels = cleaned[slice(*scan.tod.segments[:2])].mean(axis=0)
    np.testing.assert_allclose(levels[1:3], 0.0, atol=0.1)


def test_destriped_map_error_with_two_modes(monkeypatch):
    # The simulations have the same modes as the data.
    scan = _with_two_modes(_noisy())
    baselines = _solve_baselines(scan, GEOMETRY, None, TWO_MODES)
    calls = []

    def recorded(*args, **kwargs):
        calls.append(_solve_baselines(*args, **kwargs))
        return calls[-1]

    monkeypatch.setattr("tolomeo.mapmaking._destriper._map._solve_baselines", recorded)
    destriped_map(scan, GEOMETRY, baselines, error_sims=2)

    assert len(calls) == 2
    for found in calls:
        np.testing.assert_array_equal(found.coefficients, TWO_MODES)


def test_destripe_finds_the_mode_coefficients():
    # Two common modes, offsets and noise. With n_modes = 2 the coefficients come from
    # the TOD, up to a constant and a factor, which the first mode and the second mode
    # take, and the map has less noise than with one mode.
    scan = _with_two_modes(_noisy())

    baselines = destripe(scan, GEOMETRY, n_modes=2)
    one_mode = destripe(scan, GEOMETRY)

    assert baselines.common_mode.shape == (scan.tod.n_samples, 2)
    np.testing.assert_array_equal(baselines.coefficients[:, 0], 1.0)
    found = baselines.coefficients[:, 1]
    assert abs(np.corrcoef(found, TWO_MODES[:, 1])[0, 1]) > 0.99
    noise = [
        np.nanstd(destriped_map(scan, GEOMETRY, b, min_hits_frac=0.1).image)
        for b in (baselines, one_mode)
    ]
    assert noise[0] < 0.3 * noise[1]


def test_destripe_finds_the_mode_coefficients_off_the_source():
    # A bright source, seen by one detector after the other: with the mask it does not
    # enter the coefficients.
    scan = _with_two_modes(_noisy())
    _, source = pixelized_source(scan, GEOMETRY, 1.0)
    bright = with_signal(scan, scan.tod.signal + 20 * source)
    mask = RadiusMask(radius="60 arcsec")

    found = destripe(bright, GEOMETRY, n_modes=2, mask=mask).coefficients[:, 1]

    assert abs(np.corrcoef(found, TWO_MODES[:, 1])[0, 1]) > 0.9


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_modes": 0}, "at least 1 and less than the 4 detectors"),
        ({"n_modes": 4}, "at least 1 and less than the 4 detectors"),
        ({"n_modes": 2, "common_mode": False}, "needs `common_mode"),
    ],
    ids=["no_mode", "too_many", "without_common_mode"],
)
def test_destripe_invalid_n_modes_raises(kwargs, match):
    with pytest.raises(ValueError, match=match):
        destripe(_noisy(), GEOMETRY, **kwargs)


def test_destripe_not_converged_warns():
    with pytest.warns(RuntimeWarning, match=r"after 2 iterations. Increase `maxiter`"):
        baselines = destripe(_noisy(), GEOMETRY, maxiter=2)

    assert not baselines.converged


def test_destripe_with_two_modes_warns_if_the_last_solver_did_not_converge(monkeypatch):
    # The first one, with one mode, does: the offsets returned are those of the second.
    def interrupted(scan, geometry, inv_noise, coefficients, **kwargs):
        if coefficients.shape[1] == 2:
            kwargs["maxiter"] = 1
        return _solve_baselines(scan, geometry, inv_noise, coefficients, **kwargs)

    target = "tolomeo.mapmaking._destriper._destripe._solve_baselines"
    monkeypatch.setattr(target, interrupted)
    with pytest.warns(RuntimeWarning, match="The destriper did not converge"):
        baselines = destripe(_noisy(), GEOMETRY, n_modes=2)

    assert baselines.n_iter == 1
    assert not baselines.converged


def test_destripe_undoes_a_cleaning_that_is_in_the_model():
    # The mean over the detectors, then the mean of every subscan, removed with the
    # source inside: both are in the model, so the map is the one of the raw TOD.
    striped, _ = _striped(_crossed_passes())
    sky, _ = pixelized_source(striped, GEOMETRY, 1.0)
    signal = striped.tod.signal - striped.tod.signal.mean(axis=1, keepdims=True)
    starts = striped.tod.segments
    means = _sum_baselines(signal, starts) / np.diff(starts)[:, None]
    scan = with_signal(striped, signal - _expand(means, starts))

    result = destriped_map(scan, GEOMETRY, destripe(scan, GEOMETRY, tol=1e-11))

    np.testing.assert_allclose(_error(result, sky), 0.0, atol=1e-7)


def test_destripe_common_mode_of_one_detector_raises():
    scan = make_two_passes(n_det=1)

    with pytest.raises(ValueError, match="more than one detector"):
        destripe(scan, GEOMETRY)


# -----------------------------------------------------------------------------
# The plane of the map
# -----------------------------------------------------------------------------


def _tilted_map(noise=1.0, seed=12):
    """
    A map that is not square, with a plane, noise, a source of 50 times the noise on a
    fifth of the pixels and some pixels without samples. Return the map, its weights,
    the plane and where the source is not.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:60, :80]
    plane = 7.0 + 0.8 * x - 0.3 * y
    background = np.hypot(x - 45, y - 25) > 17
    weights = rng.integers(1, 10, plane.shape).astype(float)
    image = plane + noise * rng.standard_normal(plane.shape) / np.sqrt(weights)
    image += np.where(background, 0.0, 50.0)
    weights[:, :3] = 0.0
    image[:, :3] = np.nan
    return image, weights, plane, background


@pytest.mark.parametrize("with_background", [True, False], ids=["mask", "amplitude"])
def test_fit_plane_leaves_the_source_out(with_background):
    # The source is on 1/5 of the map and is 50 times the noise: the plane comes back
    # within the error of the fit, a few noise / sqrt(n_pixels) = 0.02, both with the
    # source given and with the source found by its amplitude.
    image, weights, plane, background = _tilted_map()

    result = _fit_plane(image, weights, background if with_background else None)

    assert result.shape == image.shape
    np.testing.assert_allclose(result, plane, atol=0.1)


def test_fit_plane_weights_the_pixels():
    # Two halves of the map at different levels: with almost all the weight on one of
    # them the plane is the level of that half.
    image = np.zeros((20, 30))
    image[::2] = 1.0
    weights = np.full(image.shape, 1e-9)
    weights[::2] = 1.0

    result = _fit_plane(image, weights, np.ones(image.shape, dtype=bool))

    np.testing.assert_allclose(result, 1.0, atol=1e-6)


def test_fit_plane_without_pixels_raises():
    image, weights, _, _ = _tilted_map()

    with pytest.raises(ValueError, match="Only 0 pixels"):
        _fit_plane(image, weights, np.zeros(image.shape, dtype=bool))


def _gradient(scan, geometry=GEOMETRY):
    """
    The plane 3 + 0.1 ix - 0.2 iy, with (ix, iy) the pixels of ``geometry``: the map,
    and the same read by every detector at its position, not at the center of the
    pixel. The position comes from pixels 50 times smaller.
    """
    fine = geometry.model_copy(
        update={
            "nx": 50 * geometry.nx,
            "ny": 50 * geometry.ny,
            "pixel_size": geometry.pixel_size / 50,
        }
    )
    pixels, valid = _pointing_matrix(scan.pointing, scan.offsets, fine)
    assert valid.all()
    iy, ix = np.divmod(pixels.astype(np.int64), fine.nx)
    signal = 3 + 0.1 * ((ix + 0.5) / 50 - 0.5) - 0.2 * ((iy + 0.5) / 50 - 0.5)
    y, x = np.indices((geometry.ny, geometry.nx))
    return 3 + 0.1 * x - 0.2 * y, signal


@pytest.mark.parametrize("frame", ["radec", "azel"])
def test_plane_as_baselines_is_the_plane_read_along_the_pointing(frame):
    scan = _crossed_passes()
    geometry = GEOMETRY.model_copy(update={"frame": frame})
    plane, signal = _gradient(scan, geometry)
    starts = scan.tod.segments

    amplitudes, common_mode = _plane_as_baselines(plane, scan, geometry, starts)

    found = _expand(amplitudes, starts) + common_mode[:, None]
    np.testing.assert_allclose(found, signal, atol=0.01)  # 0.003: half a fine pixel
    np.testing.assert_allclose(amplitudes.mean(axis=1), 0.0, atol=1e-12)


def test_plane_as_baselines_without_pointing():
    # The samples of a patch have no pointing: 0 there, and the rest does not change.
    scan = _crossed_passes()
    plane, _ = _gradient(scan)
    starts = scan.tod.segments
    ra, dec = scan.pointing.ra.copy(), scan.pointing.dec.copy()
    par_angle = scan.pointing.par_angle.copy()
    for values in (ra, dec, par_angle):
        values[5:10] = np.nan
    holes = scan.pointing.model_copy(
        update={"ra": ra, "dec": dec, "par_angle": par_angle}
    )
    expected, expected_common = _plane_as_baselines(plane, scan, GEOMETRY, starts)

    amplitudes, common_mode = _plane_as_baselines(
        plane, scan.model_copy(update={"pointing": holes}), GEOMETRY, starts
    )

    np.testing.assert_allclose(amplitudes, expected, atol=1e-3)
    np.testing.assert_array_equal(common_mode[5:10], 0.0)
    np.testing.assert_allclose(
        np.delete(common_mode, slice(5, 10)), np.delete(expected_common, slice(5, 10))
    )


@pytest.mark.parametrize("mask", [None, RadiusMask(radius="40 arcsec")])
def test_maps_after_destripe_have_no_plane(mask):
    # A gradient of the sky over the whole map cannot be told from the common mode: it
    # goes in the baselines, so the destriped map and the GLS map of the scan without
    # them have both the source without it, and a background at 0.
    scan = _crossed_passes()
    sky, signal = pixelized_source(scan, GEOMETRY, 1.0, fwhm=15 * ARCSEC)
    _, gradient = _gradient(scan)
    noise = np.random.default_rng(13).normal(0.0, 1e-3, signal.shape)
    inv_noise = estimate_inverse_noise(with_signal(scan, noise))
    scan = with_signal(scan, signal + gradient + noise)

    baselines = destripe(scan, GEOMETRY, mask=mask, tol=1e-9)
    destriped = destriped_map(scan, GEOMETRY, baselines)
    gls = gls_map(remove_baselines(scan, baselines), GEOMETRY, inv_noise, tol=1e-6)

    for result in (destriped, gls):
        seen = result.hits > 0
        np.testing.assert_allclose(result.image[seen], sky[seen], atol=0.02)
        assert np.all(np.isnan(result.image[~seen]))


def test_destriped_map_without_the_common_mode_keeps_the_gradient():
    # Without the common mode the crossed subscans determine a gradient of the sky: no
    # plane is removed.
    scan, _ = _striped(_crossed_passes())
    sky, _ = pixelized_source(scan, GEOMETRY, 1.0)
    pixels, _ = _pointing_matrix(scan.pointing, scan.offsets, GEOMETRY)
    scan = with_signal(scan, scan.tod.signal + 0.1 * (pixels % GEOMETRY.nx))
    baselines = destripe(scan, GEOMETRY, common_mode=False, tol=1e-10)

    result = destriped_map(scan, GEOMETRY, baselines)

    error = _error(result, sky + 0.1 * np.arange(GEOMETRY.nx))
    np.testing.assert_allclose(error, 0.0, atol=1e-7)
