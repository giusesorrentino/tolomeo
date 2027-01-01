r"""
Error of every pixel of the GLS map, from simulations of the noise.

The covariance of the GLS map is :math:`C = (P^T N^{-1} P)^{-1}` (Tegmark 1997) and the
error of pixel :math:`p` is :math:`\sqrt{C_{pp}}`. The matrix is too large to invert, so
the errors come from maps of noise only: each one has covariance :math:`C`, and their rms
in a pixel is its error. The noise is drawn from the spectra of the detectors, or is the
one of the data with a random sign in every subscan: then it is also correlated between
the detectors, which :math:`N` does not have.

References
----------
Tegmark, M. 1997, ApJ, 480, L87.
Wandelt, B. D., Larson, D. L. & Lakshminarayanan, A. 2004, Phys. Rev. D, 70, 083511.
"""

import logging
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from ..._lib.messages import _log_progress, _warn
from ..._signal.noise_filter import InverseNoiseFilter
from .._solver import _conjugate_gradient
from ._operators import NormalOperator, _build_rhs
from ._two_level import TwoLevelOperator, _slowest_maps

logger = logging.getLogger(__name__)


def _noise_rhs(
    operator: NormalOperator, rng: np.random.Generator
) -> NDArray[np.float64]:
    r"""
    Right-hand side of a map of noise only, without drawing the noise itself.

    .. math::

        b = P^T N^{-1/2} w, \qquad w \sim \mathcal{N}(0, 1),

    whose covariance is :math:`P^T N^{-1/2} N^{-1/2} P = A`, the one of
    :math:`P^T N^{-1} n` with :math:`n` a noise of covariance :math:`N` (Wandelt et al.
    2004, section III.B). :math:`N^{-1/2}` is the filter of :math:`N^{-1}` with the square
    root of its weights: where the weights are zero nothing is divided by zero.

    Parameters
    ----------
    operator : NormalOperator
        The operator of the map: its pointing, its layout, the weights of its noise
        filter and its threads.
    rng : :class:`~numpy.random.Generator`
        Source of the random numbers.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        :math:`b`. Shape ``(n_unknowns,)``.
    """
    inv_noise_filt = InverseNoiseFilter(
        operator.layout, np.sqrt(operator.noise_filter.weights)
    )
    w = rng.standard_normal((operator.layout.n_samples, operator.layout.n_det))
    return _build_rhs(
        w,
        operator.pointing,
        inv_noise_filt,
        operator.layout,
        operator.inv_diag.size,
        operator.workers,
    )


def _error_map(
    operator: NormalOperator,
    sample_rate: float,
    n_sims: int,
    *,
    noise: NDArray[np.float64] | None = None,
    segments: NDArray[np.int64] | None = None,
    tol: float,
    maxiter: int,
    seed: int | None,
    n_slow: int = 10,
) -> tuple[NDArray[np.float64], int]:
    r"""
    Error of every pixel, from ``n_sims`` maps of noise only.

    For every simulation :math:`i` it makes the right-hand side :math:`b_i` of a TOD of
    noise and solves :math:`A x_i = b_i` with the conjugate gradient, starting from zero.
    Then

    .. math::

        \sigma_p = \sqrt{\frac{c}{n_\mathrm{sims}} \sum_i x_{i,p}^2}.

    The mean is not subtracted: the maps of noise have mean zero.

    Without ``noise``, :math:`b_i` is drawn from the spectra of the detectors
    (:func:`_noise_rhs`), independent of each other, and :math:`c = f_s/2`: the weights
    of ``operator`` are the inverse of the one-sided PSD :math:`P(f)`, while the variance
    per frequency is :math:`(f_s/2)\,P(f)` (see ``_signal/realization.py``). The relative
    error of :math:`\sigma_p` is :math:`1/\sqrt{2 n_\mathrm{sims}}`: 13% with 30
    simulations.

    With ``noise``, :math:`r_{tj}` for the sample :math:`t` of the detector :math:`j`,
    every subscan :math:`k` takes a random sign :math:`s_k = \pm 1`, the same for all the
    detectors:

    .. math::

        b_i = P^T N^{-1} n_i, \qquad n_{i,tj} = s_{k(t)}\, r_{tj},

    and :math:`c = 1`, because :math:`r` is already in the units of the map. The noise is
    independent only between the subscans: its correlation in time and between the
    detectors is the one of the data. More simulations do not bring the relative error of
    :math:`\sigma_p` below about :math:`1/\sqrt{2 n}`, with :math:`n` the number of
    subscans that see the pixel.

    Parameters
    ----------
    operator : NormalOperator
        The operator :math:`A` of the map, with its preconditioner.
    sample_rate : float
        Sampling frequency :math:`f_s`, in Hz.
    n_sims : int
        Number of simulations.
    noise : :class:`~numpy.ndarray` of float64, optional
        Noise of the data: the signal without its map. Its signs are changed in place at
        every simulation. Shape ``(n_samples, n_det)``. Defaults to ``None``: the noise
        is drawn from the spectra.
    segments : :class:`~numpy.ndarray` of int64, optional
        Boundaries of the subscans, used only with ``noise``. Shape
        ``(n_subscans + 1,)``. Defaults to ``None``.
    tol, maxiter : float, int
        Tolerance and maximum number of iterations of the conjugate gradient, with the
        norm ``"plain"``.
    seed : int or None
        Seed of the random numbers. None gives different ones at every call.
    n_slow : int
        Slowest maps that the two-level preconditioner solves exactly (see
        ``_two_level.py``): about half the iterations, for the cost of two or three
        simulations at the start. 0 is only the diagonal one. Defaults to 10.

    Returns
    -------
    error : :class:`~numpy.ndarray` of float64
        :math:`\sigma_p`, in the units of the map; the last element is the virtual pixel.
        With ``noise`` it is too small where few subscans see the pixel:
        :func:`~tolomeo.mapmaking._binning._unbias_error` corrects it. Shape
        ``(n_unknowns,)``.
    n_failed : int
        Number of simulations that did not converge.

    Warns
    -----
    RuntimeWarning
        If the conjugate gradient of some simulations did not reach ``tol``.
    """
    rng = np.random.default_rng(seed)
    solver_operator = operator
    squares = []
    n_failed = 0  # simulations that did not converge

    for i in range(n_sims):
        _log_progress(logger, "Simulation", i, n_sims)

        if noise is None:
            b = _noise_rhs(operator, rng)
        else:
            n_subscans = len(segments) - 1
            sign = rng.choice([-1, 1], size=(n_subscans,))
            # in place: a random sign times a random sign is still a random sign
            for j, (start, stop) in enumerate(pairwise(segments)):
                noise[start:stop] *= sign[j, None]
            b = _build_rhs(
                noise,
                operator.pointing,
                operator.noise_filter,
                operator.layout,
                operator.inv_diag.size,
                operator.workers,
            )

        # the matrix is the same in every simulation: its slowest maps are found once
        if i == 0 and n_slow > 0:
            solver_operator = TwoLevelOperator(
                operator, _slowest_maps(operator, b, n_slow)
            )
        x = np.zeros_like(b)
        # the messages of the CG only at DEBUG: here the progress is that of the loop
        _, res = _conjugate_gradient(
            b, x, solver_operator, "plain", tol, maxiter, log_level=logging.DEBUG
        )
        n_failed += res > tol
        squares.append(x**2)
    _log_progress(logger, "Simulation", n_sims, n_sims)

    if n_failed > 0:
        _warn(
            f"{n_failed} of the {n_sims} simulations of the error map did not converge "
            f"to tol {tol:.1e}: their errors can be wrong. Increase `maxiter`.",
            RuntimeWarning,
        )

    scale = sample_rate / 2 if noise is None else 1.0
    sigma_pixel = np.sqrt(scale / n_sims * np.sum(squares, axis=0))
    return sigma_pixel, n_failed
