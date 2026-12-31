import numpy as np
import pytest
from scipy.signal import welch

from tests.common import DEC0, PIXEL_SIZE, RA0, make_scan
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import InverseNoise
from tolomeo.mapmaking._error import (
    _error_map,
    _noise_rhs,
    _noise_tod,
)
from tolomeo.mapmaking._operators import _normal_equations
from tolomeo.mapmaking._pointing import _pointing_matrix

NPERSEG = 64
GEOMETRY = MapGeometry(nx=24, ny=18, pixel_size=PIXEL_SIZE, center=(RA0, DEC0))
N_PIXELS = GEOMETRY.n_pixels


def _operator(psd):
    """
    Operator of the map of a synthetic scan, for the same one-sided PSD in every
    detector; with the hits of every pixel and the sampling frequency.

    ``psd`` is a function of the frequencies of the blocks (the first one is 0).
    """
    scan = make_scan()
    n_det = scan.tod.n_det
    sample_rate = scan.tod.sample_rate
    inverse = 1 / psd(np.fft.rfftfreq(NPERSEG, d=1 / sample_rate))
    inv_noise = InverseNoise(
        inv_noiseps=np.tile(inverse[:, None], (1, n_det)),
        det_pairs=np.array([(j, j) for j in range(n_det)], dtype=np.uintp),
        lag_zero=np.full(n_det, inverse.sum() / NPERSEG),
        sample_rate=sample_rate,
        channel_ids=scan.channel_ids,
    )
    pixels, valid = _pointing_matrix(scan.pointing, scan.offsets, GEOMETRY)
    hits = np.bincount(pixels[valid], minlength=N_PIXELS)
    operator, _ = _normal_equations(
        scan.tod.signal, np.where(valid, pixels, N_PIXELS), inv_noise, N_PIXELS + 1, 1
    )
    return operator, hits, sample_rate


def _errors(operator, sample_rate, n_sims, seed=1):
    error, n_failed = _error_map(
        operator, sample_rate, n_sims, tol=1e-6, maxiter=300, seed=seed
    )
    assert n_failed == 0
    return error


def test_noise_rhs_of_white_noise_has_the_variance_of_the_operator():
    # With flat weights l the operator is diagonal, l times the hits: that is also the
    # variance of b in the pixel.
    level = 0.5
    operator, hits, _ = _operator(lambda freqs: np.full(freqs.size, 1 / level))
    rng = np.random.default_rng(5)

    draws = np.array([_noise_rhs(operator, rng) for _ in range(200)])

    assert draws.shape == (200, N_PIXELS + 1)
    observed = np.flatnonzero(hits)
    variance = np.mean(draws[:, observed] ** 2, axis=0)
    assert np.mean(variance / (level * hits[observed])) == pytest.approx(1, abs=0.05)
    np.testing.assert_array_equal(draws[:, :N_PIXELS][:, hits == 0], 0.0)


def test_error_map_of_white_noise_is_rms_over_sqrt_hits():
    # White noise of rms sigma has the one-sided PSD 2 sigma^2 / f_s: the map is the
    # mean of the samples, with error sigma / sqrt(hits).
    rms = 3e-3
    sample_rate = make_scan().tod.sample_rate
    operator, hits, _ = _operator(
        lambda freqs: np.full(freqs.size, 2 * rms**2 / sample_rate)
    )

    error = _errors(operator, sample_rate, 200)

    assert error.shape == (N_PIXELS + 1,)
    observed = np.flatnonzero(hits)
    ratio = error[observed] / (rms / np.sqrt(hits[observed]))
    assert np.mean(ratio) == pytest.approx(1, abs=0.02)
    assert np.std(ratio) < 0.08  # 1 / sqrt(2 * 200) = 0.05


def test_error_map_of_correlated_noise_is_the_diagonal_of_the_covariance():
    # 1/f noise: the errors are the square root of the diagonal of A^-1 (times f_s / 2),
    # here from the dense matrix, and not those of the diagonal of A.
    def psd(freqs):
        knee = 0.1 * freqs[-1]
        return 1 + (knee / np.maximum(freqs, freqs[1] / 2)) ** 2

    operator, hits, sample_rate = _operator(psd)
    unknowns = np.append(np.flatnonzero(hits), N_PIXELS)
    unknowns = unknowns[operator.inv_diag[unknowns] > 0]
    dense = np.array(
        [operator.project(row)[unknowns] for row in np.eye(N_PIXELS + 1)[unknowns]]
    )
    covariance = sample_rate / 2 * np.linalg.inv((dense + dense.T) / 2)
    expected = np.sqrt(np.diag(covariance))

    error = _errors(operator, sample_rate, 200)[unknowns]

    assert np.mean(error / expected) == pytest.approx(1, abs=0.03)
    assert np.std(error / expected) < 0.08


def test_error_map_seed():
    operator, _, sample_rate = _operator(np.ones_like)

    first = _errors(operator, sample_rate, 3)

    np.testing.assert_array_equal(first, _errors(operator, sample_rate, 3))
    assert np.any(first != _errors(operator, sample_rate, 3, seed=2))


def test_error_map_hides_the_steps_of_the_solver(capsys):
    operator, _, sample_rate = _operator(np.ones_like)
    capsys.readouterr()  # drops the messages of the operator

    _errors(operator, sample_rate, 2)

    assert capsys.readouterr().out.splitlines() == [
        "Simulation 1 of 2... [0%]",
        "Simulation 2 of 2... [50%]",
        "Simulation 2 of 2... [100%]",
    ]


def test_error_map_not_converged_warns():
    # 1/f noise, so that one iteration is not enough.
    operator, _, sample_rate = _operator(lambda freqs: 1 + 1 / np.maximum(freqs, 0.1))

    with pytest.warns(RuntimeWarning, match=r"2 of the 2 simulations"):
        _, n_failed = _error_map(operator, sample_rate, 2, tol=1e-12, maxiter=1, seed=1)

    assert n_failed == 2


# -----------------------------------------------------------------------------
# _noise_tod
# -----------------------------------------------------------------------------

FS = 200.0  # Hz
CHUNKS = np.array([0, 30000, 80000])


def _noise_model(*psds):
    """InverseNoise of a detector per one-sided PSD, a function of the frequencies."""
    freqs = np.fft.rfftfreq(512, d=1 / FS)
    inverse = np.column_stack([1 / psd(freqs) for psd in psds])
    inverse[0] = 0  # as from estimate_inverse_noise
    n_det = len(psds)
    return InverseNoise(
        inv_noiseps=inverse,
        det_pairs=np.array([(j, j) for j in range(n_det)], dtype=np.uintp),
        lag_zero=inverse.mean(axis=0),
        sample_rate=FS,
        channel_ids=list(range(n_det)),
    )


def _white(level):
    return lambda freqs: np.full(freqs.size, level)


def _pink(freqs):
    return 1e-3 * (1 + 5 / np.maximum(freqs, freqs[1]))


def test_noise_tod_has_the_spectra_of_the_model():
    # In both chunks, whose length is not the one of the blocks of the model.
    noise = _noise_model(_white(2e-3), _pink)

    tod = _noise_tod(noise, CHUNKS, np.random.default_rng(1), 1)

    assert tod.shape == (80000, 2)
    for part in (tod[:30000], tod[30000:]):
        _, psd = welch(part, fs=FS, nperseg=512, axis=0)
        ratio = psd[3:-1] * noise.inv_noiseps[3:-1]
        np.testing.assert_allclose(np.median(ratio, axis=0), 1, atol=0.05)
    # white noise: the variance is the PSD times f_s / 2
    assert np.std(tod[:, 0]) == pytest.approx(np.sqrt(2e-3 * FS / 2), rel=0.02)


def test_noise_tod_realizations_are_independent():
    # Between the detectors, between the chunks and from a call to the next.
    noise = _noise_model(_white(1.0), _white(1.0))
    rng = np.random.default_rng(2)

    first = _noise_tod(noise, CHUNKS, rng, 1)
    second = _noise_tod(noise, CHUNKS, rng, 1)

    pairs = [
        (first[:, 0], first[:, 1]),
        (first[:30000, 0], first[30000:60000, 0]),
        (first[:, 0], second[:, 0]),
    ]
    for a, b in pairs:
        assert abs(np.corrcoef(a, b)[0, 1]) < 5 / np.sqrt(len(a))


def test_noise_tod_does_not_depend_on_the_workers():
    noise = _noise_model(*[_pink] * 5)

    one = _noise_tod(noise, CHUNKS, np.random.default_rng(3), 1)
    three = _noise_tod(noise, CHUNKS, np.random.default_rng(3), 3)

    np.testing.assert_array_equal(one, three)
