import numpy as np
import pytest
from scipy.signal import welch

from tests.common import MJD_START, SAMPLE_RATE
from tolomeo._signal.spectra import (
    _MIN_BLOCKS,
    _auto_nperseg,
    _prepare_for_spectrum,
    _welch_on_runs,
)

# -----------------------------------------------------------------------------
# _auto_nperseg
# -----------------------------------------------------------------------------


@pytest.fixture
def segments_only(monkeypatch):
    """``_auto_nperseg`` with the rule of the segments only: one Welch block is enough."""
    monkeypatch.setattr("tolomeo._signal.spectra._MIN_BLOCKS", 1)


def _times(n):
    return MJD_START + np.arange(n) / SAMPLE_RATE / 86400


def _segmented_times(lengths):
    """Time of a TOD made of segments of the given lengths, one second apart."""
    times = []
    start = MJD_START
    for length in lengths:
        times.append(start + np.arange(length) / SAMPLE_RATE / 86400)
        start = times[-1][-1] + 1.0 / 86400
    return np.concatenate(times)


@pytest.mark.parametrize(
    "lengths, expected",
    [
        ([1000], 512),
        ([1024], 1024),
        ([1000, 50], 512),  # 50 of 1050 samples left out: below 10%
        ([300, 1000], 256),  # with 512, 300 of 1300 samples left out: above 10%
        ([3, 3], 2),
    ],
)
@pytest.mark.usefixtures("segments_only")
def test_auto_nperseg(lengths, expected):
    time = _segmented_times(lengths)

    assert _auto_nperseg(time, np.ones(time.size, dtype=bool), SAMPLE_RATE) == expected


@pytest.mark.usefixtures("segments_only")
def test_auto_nperseg_flags_and_gaps_end_the_segments():
    # Check that a run of flagged samples and a jump in time both end a segment: if
    # either were missed, the 100 samples would be one segment, and nperseg 64.
    ok = np.ones(100, dtype=bool)
    ok[20:30] = False  # segments of 20 and 70 samples: 16
    time = _times(100)
    time[60:] += 1.0 / 86400  # one second of nothing: segments of 60 and 40, 32

    assert _auto_nperseg(_times(100), np.ones(100, dtype=bool), SAMPLE_RATE) == 64
    assert _auto_nperseg(_times(100), ok, SAMPLE_RATE) == 16
    assert _auto_nperseg(time, np.ones(100, dtype=bool), SAMPLE_RATE) == 32


def test_auto_nperseg_is_at_least_two():
    # Isolated good samples are segments of one sample: still a block of 2, as the
    # Notes promise, not 1 (half of it would be a division by zero in Welch).
    ok = np.zeros(100, dtype=bool)
    ok[::2] = True

    assert _auto_nperseg(_times(100), ok, SAMPLE_RATE) == 2


@pytest.mark.parametrize(
    "n_samples, expected",
    [
        ((_MIN_BLOCKS + 1) * 256, 512),  # exactly _MIN_BLOCKS blocks of 512
        ((_MIN_BLOCKS + 1) * 256 - 1, 256),  # one sample less: too few blocks of 512
        (10, 2),  # a tiny TOD: the smallest block
    ],
)
def test_auto_nperseg_min_blocks(n_samples, expected):
    # Check that a continuous TOD, as a patched scan, gets blocks short enough for
    # _MIN_BLOCKS Welch blocks, not one block as long as the TOD.
    time = _times(n_samples)

    nperseg = _auto_nperseg(time, np.ones(n_samples, dtype=bool), SAMPLE_RATE)

    assert nperseg == expected
    if nperseg > 2:
        # blocks of welch on the whole TOD, with half overlap
        assert (n_samples - nperseg) // (nperseg // 2) + 1 >= _MIN_BLOCKS


def test_auto_nperseg_no_good_sample_raises():
    with pytest.raises(ValueError, match=r"No good sample"):
        _auto_nperseg(_times(10), np.zeros(10, dtype=bool), SAMPLE_RATE)


# -----------------------------------------------------------------------------
# _welch_on_runs
# -----------------------------------------------------------------------------


def test_welch_on_runs_without_holes_is_welch():
    x = np.random.default_rng(0).standard_normal((1024, 3))

    freqs, psd = _welch_on_runs(x, np.ones(1024, dtype=bool), SAMPLE_RATE, 128)

    expected_freqs, expected = welch(x, fs=SAMPLE_RATE, nperseg=128, axis=0)
    np.testing.assert_allclose(freqs, expected_freqs)
    np.testing.assert_allclose(psd, expected, rtol=1e-12)


def test_welch_on_runs_is_the_average_over_the_blocks():
    # Runs of 1024 and 256 samples have 15 and 3 blocks of 128: these are the weights.
    # The bad samples between them are huge, and must not enter.
    x = np.random.default_rng(1).standard_normal(1380)
    x[1024:1124] = 1e9
    good = np.ones(1380, dtype=bool)
    good[1024:1124] = False

    _, psd = _welch_on_runs(x, good, SAMPLE_RATE, 128)

    _, first = welch(x[:1024], fs=SAMPLE_RATE, nperseg=128)
    _, second = welch(x[1124:], fs=SAMPLE_RATE, nperseg=128)
    np.testing.assert_allclose(psd, (15 * first + 3 * second) / 18, rtol=1e-12)


def test_welch_on_runs_without_a_whole_block_is_nan():
    good = np.ones(400, dtype=bool)
    good[100::101] = False  # runs of 100 samples at most

    _, psd = _welch_on_runs(np.ones(400), good, SAMPLE_RATE, 128)

    assert np.isnan(psd).all()


# -----------------------------------------------------------------------------
# _prepare_for_spectrum
# -----------------------------------------------------------------------------


def test_prepare_for_spectrum_removes_the_mean():
    tod = np.arange(10.0) + 3.0

    out = _prepare_for_spectrum(tod, None)

    assert np.isclose(out.mean(), 0.0)


def test_prepare_for_spectrum_interpolates_the_masked_samples():
    # Check that the masked samples become a straight line through their neighbours,
    # and that the mean is computed on the good samples only.
    tod = np.array([0.0, 1.0, 100.0, 100.0, 4.0, 5.0])
    background = np.array([True, True, False, False, True, True])

    out = _prepare_for_spectrum(tod, background)

    good_mean = tod[background].mean()
    np.testing.assert_allclose(out, np.arange(6.0) - good_mean)


def test_prepare_for_spectrum_does_not_modify_the_input():
    tod = np.array([0.0, 1.0, 100.0, 3.0])
    original = tod.copy()

    _prepare_for_spectrum(tod, np.array([True, True, False, True]))

    np.testing.assert_array_equal(tod, original)


def test_prepare_for_spectrum_all_masked_raises():
    with pytest.raises(ValueError, match=r"Every sample is masked"):
        _prepare_for_spectrum(np.ones(5), np.zeros(5, dtype=bool))


def test_prepare_for_spectrum_wrong_shape_raises():
    with pytest.raises(ValueError, match=r"same shape"):
        _prepare_for_spectrum(np.ones(5), np.ones(4, dtype=bool))
