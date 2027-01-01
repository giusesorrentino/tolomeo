from itertools import pairwise

import numpy as np
import pytest

from tests.common import DEC0, PIXEL_SIZE, RA0, make_scan
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import InverseNoise
from tolomeo.mapmaking._gls._error import _error_map, _noise_rhs
from tolomeo.mapmaking._gls._operators import _normal_equations
from tolomeo.mapmaking._gls._two_level import TwoLevelOperator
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


def _errors(operator, sample_rate, n_sims, seed=1, **options):
    error, n_failed = _error_map(
        operator, sample_rate, n_sims, tol=1e-6, maxiter=300, seed=seed, **options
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


def test_error_map_of_the_noise_of_the_data():
    # With flat weights the map is the mean of the samples. The sum of a subscan over the
    # detectors keeps its size, and only its sign is random: the squares of the sums add.
    operator, hits, sample_rate = _operator(np.ones_like)
    scan = make_scan()
    segments = scan.tod.segments
    rng = np.random.default_rng(8)
    noise = scan.tod.signal + rng.normal(size=(scan.tod.n_samples, 1))  # a common part
    pixels, valid = _pointing_matrix(scan.pointing, scan.offsets, GEOMETRY)
    sums = [
        np.bincount(
            pixels[start:stop][valid[start:stop]],
            weights=noise[start:stop][valid[start:stop]],
            minlength=N_PIXELS,
        )
        for start, stop in pairwise(segments)
    ]
    observed = np.flatnonzero(hits)
    expected = np.sqrt(np.sum(np.square(sums), axis=0))[observed] / hits[observed]

    error = _errors(operator, sample_rate, 300, noise=noise, segments=segments)

    ratio = error[observed] / expected
    assert np.mean(ratio) == pytest.approx(1, abs=0.02)
    assert np.std(ratio) < 0.06


@pytest.mark.parametrize("from_data", [False, True])
def test_error_map_finds_the_slowest_maps_once(monkeypatch, from_data):
    operator, _, sample_rate = _operator(np.ones_like)
    scan = make_scan()
    options = {"noise": scan.tod.signal, "segments": scan.tod.segments}
    made = []

    def counted(*args):
        made.append(args)
        return TwoLevelOperator(*args)

    monkeypatch.setattr("tolomeo.mapmaking._gls._error.TwoLevelOperator", counted)
    _errors(operator, sample_rate, 3, **(options if from_data else {}))

    assert len(made) == 1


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
