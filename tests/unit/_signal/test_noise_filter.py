import numpy as np
import pytest
from scipy.linalg import solve_circulant

from tolomeo._signal.blocks import BlockLayout
from tolomeo._signal.noise_filter import InverseNoiseFilter

rng = np.random.default_rng(17)

N_SAMPLES, N_DET, NPERSEG = 50, 3, 16  # core of 8 samples, context of 4
N_FREQS = NPERSEG // 2 + 1
LAYOUT = BlockLayout(n_samples=N_SAMPLES, n_det=N_DET, nperseg=NPERSEG)


def test_inverse_noise_filter_unit_weights_is_identity():
    noise_filter = InverseNoiseFilter(LAYOUT, np.ones((N_DET, N_FREQS)))
    block = rng.standard_normal((N_DET, NPERSEG))

    filtered = noise_filter.filter_block(block.copy())

    np.testing.assert_allclose(filtered, block, atol=1e-14)


def test_inverse_noise_filter_scales_every_detector():
    scale = np.array([0.5, 2.0, 7.0])
    noise_filter = InverseNoiseFilter(
        LAYOUT, np.repeat(scale[:, None], N_FREQS, axis=1)
    )
    block = rng.standard_normal((N_DET, NPERSEG))

    filtered = noise_filter.filter_block(block.copy())

    np.testing.assert_allclose(filtered, scale[:, None] * block, atol=1e-13)


def test_inverse_noise_filter_solves_the_circulant_system():
    # Check that the filter is N^-1: on one block N is circulant, its eigenvalues are
    # the noise spectrum, and solve_circulant inverts it from its first column, the
    # autocovariance. Every detector has its own 1/f noise.
    knee = np.array([1.0, 2.0, 4.0])
    k = np.maximum(np.arange(N_FREQS), 1)  # the bin 0 as the bin 1: no zero in N
    spectrum = 1 + (knee[:, None] / k) ** 2  # (n_det, n_freqs)
    autocovariance = np.fft.irfft(spectrum, n=NPERSEG, axis=1)
    noise_filter = InverseNoiseFilter(LAYOUT, 1 / spectrum)
    block = rng.standard_normal((N_DET, NPERSEG))

    filtered = noise_filter.filter_block(block.copy())

    for j in range(N_DET):
        expected = solve_circulant(autocovariance[j], block[j])
        np.testing.assert_allclose(filtered[j], expected, atol=1e-13)


def test_inverse_noise_filter_from_inv_noiseps():
    # Check that column i goes to the detector of det_pairs[i], in any order.
    inv_noiseps = rng.random((N_FREQS, N_DET))
    det_pairs = np.array([(2, 2), (0, 0), (1, 1)], dtype=np.uintp)

    noise_filter = InverseNoiseFilter.from_inv_noiseps(inv_noiseps, det_pairs, LAYOUT)

    np.testing.assert_array_equal(noise_filter.weights, inv_noiseps[:, [1, 2, 0]].T)


def test_inverse_noise_filter_cross_spectrum_raises():
    det_pairs = np.array([(0, 0), (1, 1), (0, 2)], dtype=np.uintp)

    with pytest.raises(NotImplementedError, match=r"cross spectrum"):
        InverseNoiseFilter.from_inv_noiseps(np.ones((N_FREQS, 3)), det_pairs, LAYOUT)


@pytest.mark.parametrize(
    "det_pairs, match",
    [
        ([(0, 0), (1, 1), (5, 5)], r"refers to detector 5"),
        ([(0, 0), (1, 1)], r"missing = \[2\]"),
        ([(0, 0), (1, 1), (1, 1)], r"repeated = \[1\]"),
    ],
    ids=["out_of_range", "missing", "repeated"],
)
def test_inverse_noise_filter_invalid_pairs_raise(det_pairs, match):
    det_pairs = np.array(det_pairs, dtype=np.uintp)
    inv_noiseps = np.ones((N_FREQS, len(det_pairs)))

    with pytest.raises(ValueError, match=match):
        InverseNoiseFilter.from_inv_noiseps(inv_noiseps, det_pairs, LAYOUT)
