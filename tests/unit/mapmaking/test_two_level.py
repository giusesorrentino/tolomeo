import numpy as np
import pytest

from tests.unit.mapmaking.test_error import _operator
from tolomeo.mapmaking._gls._error import _error_map
from tolomeo.mapmaking._gls._two_level import TwoLevelOperator, _slowest_maps
from tolomeo.mapmaking._solver import _conjugate_gradient

N = 200
N_EMPTY = 10  # pixels without samples, at the end
SLOW = np.array([3e-4, 0.02, 0.03, 0.05])  # like the ones of a map of the Crab


class _DenseOperator:
    """
    An ``A`` with known eigenvalues of ``M^-1 A``: ``SLOW``, and the others in 0.5 - 2.

    ``maps`` are the eigenvectors, one per column, in the order of ``values``.
    """

    def __init__(self):
        rng = np.random.default_rng(1)
        n_used = N - N_EMPTY
        diag = rng.uniform(1.0, 100.0, n_used)
        self.values = np.append(SLOW, np.linspace(0.5, 2.0, n_used - SLOW.size))
        basis = np.linalg.qr(rng.standard_normal((n_used, n_used)))[0]

        self.inv_diag = np.append(1 / diag, np.zeros(N_EMPTY))
        self.maps = np.zeros((N, n_used))
        self.maps[:n_used] = basis / np.sqrt(diag)[:, None]
        half = np.sqrt(diag)[:, None] * basis
        self.matrix = np.zeros((N, N))
        self.matrix[:n_used, :n_used] = (half * self.values) @ half.T

    def project(self, x):
        return self.matrix @ x

    def precondition(self, r):
        return r * self.inv_diag


@pytest.fixture(scope="module")
def operator():
    return _DenseOperator()


def _rhs(operator, seed):
    """A right-hand side: zero in the pixels without samples."""
    b = np.random.default_rng(seed).standard_normal(N)
    b[operator.inv_diag == 0] = 0.0
    return b


def test_slowest_maps_are_the_slow_eigenvectors(operator):
    slow = _slowest_maps(operator, _rhs(operator, 3), SLOW.size)

    assert slow.shape == (N, SLOW.size)
    np.testing.assert_array_equal(slow[operator.inv_diag == 0], 0.0)
    # the eigenvalues z . A z / z . M z
    used = operator.inv_diag > 0
    found = [
        z @ operator.project(z) / np.sum(z[used] ** 2 / operator.inv_diag[used])
        for z in slow.T
    ]
    np.testing.assert_allclose(np.sort(found), SLOW, atol=5e-3)


def test_two_level_project_is_that_of_the_operator(operator):
    two_level = TwoLevelOperator(operator, operator.maps[:, : SLOW.size])
    x = _rhs(operator, 3)

    np.testing.assert_array_equal(two_level.project(x), operator.project(x))


@pytest.mark.parametrize("k", [0, SLOW.size - 1, SLOW.size, N - N_EMPTY - 1])
def test_two_level_adds_one_to_the_slow_eigenvalues(operator, k):
    # M2^-1 A z is (1 + lambda) z for the maps of Z, and lambda z for the others.
    two_level = TwoLevelOperator(operator, operator.maps[:, : SLOW.size])
    z = operator.maps[:, k]

    result = two_level.precondition(two_level.project(z))

    expected = operator.values[k] + (1 if k < SLOW.size else 0)
    np.testing.assert_allclose(result, expected * z, atol=1e-8)


def test_two_level_is_symmetric_and_positive(operator):
    # The conjugate gradient needs both.
    two_level = TwoLevelOperator(operator, operator.maps[:, : SLOW.size])
    u, v = _rhs(operator, 3), _rhs(operator, 4)

    left = u @ two_level.precondition(v)
    assert left == pytest.approx(v @ two_level.precondition(u), rel=1e-8)
    assert u @ two_level.precondition(u) > 0


def test_two_level_gives_the_same_map_in_fewer_iterations(operator):
    slow = _slowest_maps(operator, _rhs(operator, 3), SLOW.size)
    two_level = TwoLevelOperator(operator, slow)
    b = _rhs(operator, 5)

    x_diagonal, x_two_level = np.zeros(N), np.zeros(N)
    n_diagonal, _ = _conjugate_gradient(b, x_diagonal, operator, "plain", 1e-9, 300)
    n_two_level, _ = _conjugate_gradient(b, x_two_level, two_level, "plain", 1e-9, 300)

    assert n_two_level < 0.8 * n_diagonal
    np.testing.assert_allclose(x_two_level, x_diagonal, atol=1e-6)


def test_error_map_does_not_depend_on_the_preconditioner():
    operator, _, sample_rate = _operator(lambda freqs: 1 + 1 / np.maximum(freqs, 0.1))
    options = {"tol": 1e-7, "maxiter": 300, "seed": 1}

    diagonal, _ = _error_map(operator, sample_rate, 3, **options)
    two_level, n_failed = _error_map(operator, sample_rate, 3, **options, n_slow=6)

    assert n_failed == 0
    np.testing.assert_allclose(two_level, diagonal, rtol=1e-3, atol=1e-6)
