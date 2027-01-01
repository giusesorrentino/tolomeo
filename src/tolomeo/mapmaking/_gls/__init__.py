r"""
Generalized least squares (GLS) map maker: every sample is weighted with the inverse of
the covariance of the noise, which is correlated in time.

The TOD is :math:`d = P m + n`: :math:`P` the pointing, :math:`m` the map and :math:`n`
noise of covariance :math:`N`. The map solves the normal equations (Tegmark 1997, ApJ,
480, L87)

.. math::

    (P^T N^{-1} P)\, m = P^T N^{-1} d,

built in ``_operators.py`` and solved with the iterative solvers of
``mapmaking/_solver.py``. ``_error.py`` gives the error of every pixel, with the
preconditioner of ``_two_level.py``.
"""

from ._map import gls_map

__all__ = ["gls_map"]
