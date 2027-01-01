r"""
Two-level preconditioner of the GLS map, for many systems with the same matrix.

The diagonal preconditioner :math:`M` corrects every pixel on its own, but some maps that
involve many pixels keep a small eigenvalue :math:`\lambda` of :math:`M^{-1} A`, and the
conjugate gradient needs many iterations to find them. The second level solves the system
exactly on the few slowest ones, the columns of :math:`Z`:

.. math::

    M_2^{-1} = M^{-1} + Z E^{-1} Z^T, \qquad E = Z^T A Z.

If :math:`A z = \lambda M z`, then :math:`M_2^{-1} A z = (1 + \lambda) z`; the other
eigenvectors do not change. The solution of the system does not change either, only the
number of iterations. Finding :math:`Z` costs about a hundred products by :math:`A`, so it
is worth it only when :math:`A` stays the same, as in the simulations of the error map.

References
----------
Puglisi, G. et al. 2018, arXiv:1801.08937 (section 3; here the additive form of their
two-level preconditioner, which is symmetric).
"""

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, eigsh

from ._operators import NormalOperator


def _slowest_maps(
    operator: NormalOperator, b: NDArray[np.float64], n_vectors: int
) -> NDArray[np.float64]:
    r"""
    The maps that the conjugate gradient finds last with the diagonal preconditioner.

    They are the eigenvectors of :math:`M^{-1} A` with the smallest eigenvalues. That
    matrix is not symmetric; with :math:`s = \sqrt{\mathrm{diag}(M^{-1})}`
    (``operator.inv_diag``) the symmetric matrix

    .. math::

        S = \mathrm{diag}(s)\, A\, \mathrm{diag}(s), \qquad S u = \lambda u, \qquad
        z = s\, u

    has the same eigenvalues. :func:`scipy.sparse.linalg.eigsh` finds the smallest of
    :math:`1 + S`, which has the same eigenvectors: its tolerance is relative to the
    eigenvalue, and some :math:`\lambda` are about 1e-4.

    Parameters
    ----------
    operator : NormalOperator
        The operator :math:`A`, with its diagonal preconditioner.
    b : :class:`~numpy.ndarray` of float64
        A right-hand side: ``s * b`` is the starting vector of the search. It is zero in
        the pixels without samples, whose eigenvalue 0 would be found otherwise. Shape
        ``(n_unknowns,)``.
    n_vectors : int
        Number of maps, :math:`K`.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        :math:`Z`, one map per column. Shape ``(n_unknowns, n_vectors)``.
    """
    s = np.sqrt(operator.inv_diag)
    one_plus_s = LinearOperator(
        shape=(b.size, b.size),
        matvec=lambda v: v + s * operator.project(s * v),
        dtype=np.float64,
    )
    _, U = eigsh(
        one_plus_s, k=n_vectors, which="SA", ncv=4 * n_vectors, tol=3e-2, v0=s * b
    )
    return U * s[:, None]


class TwoLevelOperator:
    """
    ``A`` with the two-level preconditioner.

    It has the methods the solvers need (see ``_solver.CGOperator``), so it takes the
    place of a ``NormalOperator`` in ``_conjugate_gradient``.
    """

    def __init__(
        self, operator: NormalOperator, slow_maps: NDArray[np.float64]
    ) -> None:
        """
        Compute ``E = Z^T A Z`` and factorize it, once.

        ``operator`` is ``A`` with its diagonal preconditioner and ``slow_maps`` is ``Z``,
        of shape ``(n_unknowns, K)``, from ``_slowest_maps``. It costs one product by ``A``
        per column. ``E``, ``(K, K)``, is made symmetric, ``(E + E^T) / 2``: ``A`` is
        symmetric only up to the edges of the blocks.
        """
        az = np.empty_like(slow_maps)
        for k in range(az.shape[1]):
            az[:, k] = operator.project(slow_maps[:, k])
        E = slow_maps.T @ az
        self.c_and_lower = cho_factor((E + E.T) / 2)
        self.operator = operator
        self.slow_maps = slow_maps

    def project(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """``A x``, the one of ``operator``, for ``x`` of shape ``(n_unknowns,)``."""
        return self.operator.project(x)

    def precondition(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        ``M^-1 r + Z E^-1 Z^T r``, for ``r`` of shape ``(n_unknowns,)``.

        The first term is the diagonal preconditioner of ``operator``. The second one, from
        the right: ``c = Z^T r`` (``K`` numbers), the solution ``y`` of ``E y = c``, and the
        map ``Z y``.
        """
        b = self.slow_maps.T @ r
        y = cho_solve(self.c_and_lower, b)
        return self.operator.precondition(r) + self.slow_maps @ y
