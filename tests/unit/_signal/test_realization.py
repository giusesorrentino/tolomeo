import numpy as np
import pytest
from scipy.linalg import circulant, solve_circulant
from scipy.signal import welch

from tests.common import MJD_START
from tolomeo._signal.realization import (
    _apply_precision,
    draw_noise,
    fill_column,
    fill_gaps,
    fill_source,
    linear_fill,
    rfft_variances,
)
from tolomeo._signal.spectra import _prepare_for_spectrum

SAMPLE_RATE = 244.0


def _one_over_f(n_samples, knee=1.0, alpha=2.0, white=1.0):
    """S_k of white noise plus a 1/f with ``knee`` in Hz, flat below bin 1."""
    f = np.fft.rfftfreq(n_samples, d=1 / SAMPLE_RATE)
    f[0] = f[1]
    return white * (1 + (knee / f) ** alpha)


def _gaps(n_samples, starts, width):
    """True everywhere but ``width`` samples from every one of ``starts``."""
    good = np.ones(n_samples, dtype=bool)
    for start in starts:
        good[start : start + width] = False
    return good


# -----------------------------------------------------------------------------
# rfft_variances
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("n_samples", [1024, 1025])
def test_rfft_variances_white_noise(n_samples):
    # A flat one-sided PSD P gives S_k = fs P / 2 at every frequency, bin 0 included.
    freqs = np.fft.rfftfreq(64, d=1 / SAMPLE_RATE)
    psd = np.full(freqs.size, 3.0)

    variances = rfft_variances(freqs, psd, n_samples, SAMPLE_RATE)

    assert variances.shape == (n_samples // 2 + 1,)
    np.testing.assert_allclose(variances, SAMPLE_RATE * 3.0 / 2, rtol=1e-12)


def test_rfft_variances_on_the_frequencies_of_the_estimate():
    # Where a frequency of the TOD is one of the estimate, S_k is fs/2 times the PSD
    # there; below the first positive frequency it is the first positive value, and
    # bin 0 is bin 1.
    nperseg, n_samples = 64, 64 * 16
    freqs = np.fft.rfftfreq(nperseg, d=1 / SAMPLE_RATE)
    psd = 1 + (2.0 / np.maximum(freqs, freqs[1])) ** 2

    variances = rfft_variances(freqs, psd, n_samples, SAMPLE_RATE)

    np.testing.assert_allclose(variances[::16], SAMPLE_RATE * psd / 2, rtol=1e-12)
    np.testing.assert_allclose(variances[:16], SAMPLE_RATE * psd[1] / 2, rtol=1e-12)


# -----------------------------------------------------------------------------
# draw_noise
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("n_samples", [2**16, 2**16 + 1])
def test_draw_noise_white_noise_rms(n_samples):
    # With a constant S_k = S the realization is white noise of rms sqrt(S).
    variances = np.full(n_samples // 2 + 1, 4.0)

    noise = draw_noise(variances, n_samples, np.random.default_rng(0))

    assert noise.shape == (n_samples,)
    assert noise.std() == pytest.approx(2.0, rel=0.02)


def test_draw_noise_has_the_spectrum_it_is_given():
    # The Welch spectrum of a long realization is the PSD that rfft_variances started
    # from: the normalization of S_k = fs P / 2 and of the FFTs agree.
    nperseg, n_samples = 512, 2**18
    freqs = np.fft.rfftfreq(nperseg, d=1 / SAMPLE_RATE)
    psd = 1e-2 * (1 + (1.0 / np.maximum(freqs, freqs[1])) ** 2)
    variances = rfft_variances(freqs, psd, n_samples, SAMPLE_RATE)

    noise = draw_noise(variances, n_samples, np.random.default_rng(1))

    _, estimate = welch(noise, fs=SAMPLE_RATE, window="hann", nperseg=nperseg)
    # bin 1 is left out: the Hann window leaks the flat part below it into it
    ratio = estimate[2:-1] / psd[2:-1]
    assert np.median(ratio) == pytest.approx(1.0, abs=0.02)


# -----------------------------------------------------------------------------
# _apply_precision
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("n_samples", [100, 101])
def test_apply_precision_solves_the_circulant_system(n_samples):
    # Check that Q is C^-1: the covariance C is circulant, S_k are its eigenvalues, and
    # solve_circulant inverts it from its first column, the autocovariance.
    variances = _one_over_f(n_samples, knee=20.0)
    autocovariance = np.fft.irfft(variances, n=n_samples)
    v = np.random.default_rng(10).standard_normal(n_samples)

    np.testing.assert_allclose(
        _apply_precision(v, variances), solve_circulant(autocovariance, v), atol=1e-13
    )


# -----------------------------------------------------------------------------
# fill_gaps
# -----------------------------------------------------------------------------


def test_fill_gaps_against_the_dense_solution():
    # Check against scipy on a short TOD: the covariance C, circulant, written from the
    # autocovariance and not with _apply_precision, the correction in the gaps
    # y = C_go C_oo^-1 delta_o (the Hoffman-Ribak formula), and the free realization
    # drawn with the same seed.
    n_samples = 101
    variances = _one_over_f(n_samples, knee=20.0)
    good = _gaps(n_samples, [20, 70], 12)
    tod = draw_noise(variances, n_samples, np.random.default_rng(2))

    filled = fill_gaps(tod, good, variances, np.random.default_rng(3), tol=1e-12)

    noise = draw_noise(variances, n_samples, np.random.default_rng(3))
    C = circulant(np.fft.irfft(variances, n=n_samples))
    gaps = ~good
    delta = tod[good] - noise[good]
    y = C[np.ix_(gaps, good)] @ np.linalg.solve(C[np.ix_(good, good)], delta)
    np.testing.assert_allclose(filled[gaps], noise[gaps] + y, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(filled[good], tod[good])


def test_fill_gaps_does_not_modify_the_tod():
    n_samples = 512
    variances = _one_over_f(n_samples)
    good = _gaps(n_samples, [100], 50)
    tod = np.random.default_rng(4).standard_normal(n_samples)
    original = tod.copy()

    filled = fill_gaps(tod, good, variances, np.random.default_rng(5))

    np.testing.assert_array_equal(tod, original)
    assert not np.shares_memory(filled, tod)


def test_fill_gaps_without_gaps_returns_a_copy():
    tod = np.arange(16.0)

    filled = fill_gaps(
        tod, np.ones(16, dtype=bool), np.ones(9), np.random.default_rng()
    )

    np.testing.assert_array_equal(filled, tod)
    assert filled is not tod


def test_fill_gaps_white_noise_is_a_free_realization():
    # With white noise Q is proportional to the identity, Q_go = 0: the good samples
    # say nothing about the gaps, which get the free realization as it is.
    n_samples = 1000
    variances = np.full(n_samples // 2 + 1, 2.0)
    good = _gaps(n_samples, [100, 600], 80)
    tod = np.random.default_rng(6).standard_normal(n_samples)

    filled = fill_gaps(tod, good, variances, np.random.default_rng(7))

    noise = draw_noise(variances, n_samples, np.random.default_rng(7))
    np.testing.assert_allclose(filled[~good], noise[~good], rtol=0, atol=1e-10)


def test_fill_gaps_not_converged_warns():
    n_samples = 4096
    variances = _one_over_f(n_samples, knee=10.0)
    good = _gaps(n_samples, [1000], 500)
    tod = draw_noise(variances, n_samples, np.random.default_rng(8))

    with pytest.warns(RuntimeWarning, match="did not reach"):
        fill_gaps(tod, good, variances, np.random.default_rng(9), maxiter=1)


def test_fill_gaps_with_a_nan_raises():
    # At once: the conjugate gradient would go on until maxiter.
    n_samples = 512
    good = _gaps(n_samples, [100], 50)
    tod = np.ones(n_samples)
    tod[3] = np.nan

    with pytest.raises(ValueError, match="not finite"):
        fill_gaps(tod, good, _one_over_f(n_samples), np.random.default_rng(0))


@pytest.mark.filterwarnings("error")
def test_fill_gaps_converges_in_a_few_iterations():
    # A steep 1/f, as in a TOD that is not cleaned: S_k covers five orders of
    # magnitude. It takes 13 iterations, and 52 without the preconditioner: then it warns.
    n_samples = 2**14
    variances = _one_over_f(n_samples, knee=5.0, alpha=2.0)
    good = _gaps(n_samples, range(500, 16000, 2000), 600)
    noise = draw_noise(variances, n_samples, np.random.default_rng(10))

    filled = fill_gaps(noise, good, variances, np.random.default_rng(11), maxiter=25)

    np.testing.assert_array_equal(filled[good], noise[good])


# -----------------------------------------------------------------------------
# fill_column
# -----------------------------------------------------------------------------


def _times(n_samples):
    return MJD_START + np.arange(n_samples) / SAMPLE_RATE / 86400


def test_fill_column_keeps_the_known_samples():
    # The known samples do not move, not even by a rounding error, and the input is not
    # modified; what is in the holes before the fill does not matter. The TOD has a
    # large mean, which the holes must have too.
    n_samples = 2**14
    noise = draw_noise(_one_over_f(n_samples), n_samples, np.random.default_rng(0))
    noise += 1e4
    known = _gaps(n_samples, starts=(3000, 9000), width=500)
    column = np.where(known, noise, 1e9)
    before = column.copy()

    args = (known, known, _times(n_samples), SAMPLE_RATE)
    filled = fill_column(column, *args, np.random.default_rng(1))
    same = fill_column(np.where(known, noise, 0), *args, np.random.default_rng(1))

    np.testing.assert_array_equal(column, before)
    np.testing.assert_array_equal(filled[known], noise[known])
    np.testing.assert_array_equal(filled, same)
    assert np.abs(filled[~known] - 1e4).max() < 10 * noise.std()


def test_fill_column_leaves_the_source_out_of_the_spectrum():
    # A hole in time (not known) and a source (known, not good): the source stays in
    # the column, and the noise of the hole does not have its power.
    n_samples = 2**14
    noise = draw_noise(np.ones(n_samples // 2 + 1), n_samples, np.random.default_rng(2))
    known = _gaps(n_samples, starts=(12000,), width=2000)
    good = known & _gaps(n_samples, starts=(4000,), width=1000)
    column = noise.copy()
    column[4000:5000] *= 1000

    rng = np.random.default_rng(3)
    filled = fill_column(column, known, good, _times(n_samples), SAMPLE_RATE, rng)

    np.testing.assert_array_equal(filled[4000:5000], column[4000:5000])
    assert filled[~known].std() == pytest.approx(1.0, rel=0.15)


def test_fill_column_without_a_whole_block_is_none():
    # Only isolated good samples: no block of 2 samples, so no spectrum.
    column = np.random.default_rng(4).standard_normal(1000)
    good = np.zeros(1000, dtype=bool)
    good[::2] = True
    args = (column, good)

    rng = np.random.default_rng(5)
    assert fill_column(*args, good, _times(1000), SAMPLE_RATE, rng) is None
    none_good = np.zeros(1000, dtype=bool)
    assert fill_column(*args, none_good, _times(1000), SAMPLE_RATE, rng) is None


def test_fill_column_without_holes_is_a_copy():
    column = np.random.default_rng(6).standard_normal(1000)
    known = np.ones(1000, dtype=bool)

    rng = np.random.default_rng(7)
    filled = fill_column(column, known, known, _times(1000), SAMPLE_RATE, rng)

    np.testing.assert_array_equal(filled, column)
    assert filled is not column


def test_fill_column_gives_back_the_spectrum_under_a_mask():
    # A masked source in every subscan, 10% of the samples, replaced by noise: the Welch
    # spectrum is the one of the TOD without a mask, in every band. With the straight
    # line of _prepare_for_spectrum it is not: the line has no noise.
    n_samples, n_det, nperseg = 2**16, 12, 1024
    rng = np.random.default_rng(8)
    good = _gaps(n_samples, starts=range(1500, n_samples - 400, 4000), width=400)
    variances = _one_over_f(n_samples, knee=5.0, alpha=1.5)
    kwargs = {"fs": SAMPLE_RATE, "nperseg": nperseg}

    true = filled = line = 0
    for _ in range(n_det):
        noise = draw_noise(variances, n_samples, rng)
        column = np.where(good, noise, 1e3)
        fill = fill_column(column, good, good, _times(n_samples), SAMPLE_RATE, rng)
        freqs, psd = welch(noise, **kwargs)
        true = true + psd
        filled = filled + welch(fill, **kwargs)[1]
        line = line + welch(_prepare_for_spectrum(column, good), **kwargs)[1]

    ratios = []
    for lo, hi in ((0.4, 2), (2, 10), (10, 120)):
        band = (freqs >= lo) & (freqs < hi)
        ratios.append([(psd[band] / true[band]).mean() for psd in (filled, line)])
    ratios = np.array(ratios)

    np.testing.assert_allclose(ratios[:, 0], 1, atol=0.05)
    assert ratios[-1, 1] < 0.93


# -----------------------------------------------------------------------------
# linear_fill
# -----------------------------------------------------------------------------


def test_linear_fill_without_noise_is_the_line():
    # On a straight line with no noise the fill is the line itself: the slope does not
    # count as noise.
    line = 3 + 0.5 * np.arange(200.0)
    good = _gaps(200, starts=(50, 120), width=20)
    column = np.where(good, line, 1e9)
    before = column.copy()

    filled = linear_fill(column, good, np.random.default_rng(0))

    np.testing.assert_allclose(filled, line, rtol=1e-12)
    np.testing.assert_array_equal(column, before)


def test_linear_fill_has_the_noise_of_the_good_samples():
    # White noise of rms 2 on a slow variation 50 times larger: only the noise is added.
    n_samples = 2**14
    rng = np.random.default_rng(1)
    slow = 100 * np.sin(2 * np.pi * np.arange(n_samples) / n_samples)
    column = slow + 2 * rng.standard_normal(n_samples)
    good = _gaps(n_samples, starts=range(1000, 16000, 3000), width=400)

    filled = linear_fill(column, good, rng)

    np.testing.assert_array_equal(filled[good], column[good])
    t = np.arange(n_samples)
    residual = filled[~good] - np.interp(t[~good], t[good], column[good])
    assert residual.std() == pytest.approx(2.0, rel=0.05)


# -----------------------------------------------------------------------------
# fill_source
# -----------------------------------------------------------------------------


def test_fill_source_chooses_the_fill():
    n_samples = 2**14
    noise = draw_noise(_one_over_f(n_samples), n_samples, np.random.default_rng(0))
    good = _gaps(n_samples, starts=(3000, 9000), width=500)
    column = np.where(good, noise, 1e9)
    args = (_times(n_samples), SAMPLE_RATE)

    def rng():
        return np.random.default_rng(1)

    constrained = fill_source(column, good, *args, "constrained", rng())
    linear = fill_source(column, good, *args, "linear", rng())

    expected = fill_column(column, good, good, *args, rng())
    np.testing.assert_array_equal(constrained, expected)
    np.testing.assert_array_equal(linear, linear_fill(column, good, rng()))


def test_fill_source_without_a_spectrum_warns_and_uses_the_line():
    # Only isolated good samples: no block of Welch, so no constrained realization.
    column = np.random.default_rng(2).standard_normal(1000)
    good = np.zeros(1000, dtype=bool)
    good[::2] = True
    args = (_times(1000), SAMPLE_RATE, "constrained")

    with pytest.warns(RuntimeWarning, match="straight line plus white noise"):
        filled = fill_source(column, good, *args, np.random.default_rng(3))

    expected = linear_fill(column, good, np.random.default_rng(3))
    np.testing.assert_array_equal(filled, expected)
