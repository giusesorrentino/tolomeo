r"""
Error of every pixel of the GLS map, from simulations of the noise, and the noise of the
simulations of the destriped map (:func:`~tolomeo.mapmaking.destriped_map`).

The covariance of the GLS map is :math:`C = (P^T N^{-1} P)^{-1}` (Tegmark 1997) and the
error of pixel :math:`p` is :math:`\sqrt{C_{pp}}`. The matrix is too large to invert, so
the errors come from maps of noise only: each one has covariance :math:`C`, and their rms
in a pixel is its error.

References
----------
Tegmark, M. 1997, ApJ, 480, L87.
Wandelt, B. D., Larson, D. L. & Lakshminarayanan, A. 2004, Phys. Rev. D, 70, 083511.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from .._lib.messages import _log_progress, _warn
from .._signal.noise_filter import InverseNoiseFilter
from .._signal.realization import draw_noise, rfft_variances
from ._noise import InverseNoise
from ._operators import NormalOperator, _build_rhs
from ._solver import _conjugate_gradient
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
    tol: float,
    maxiter: int,
    seed: int | None,
    n_slow: int = 10,
) -> tuple[NDArray[np.float64], int]:
    r"""
    Error of every pixel, from ``n_sims`` maps of noise only.

    For every simulation :math:`i` it draws :math:`b_i` (:func:`_noise_rhs`) and solves
    :math:`A x_i = b_i` with the conjugate gradient, starting from zero. Then

    .. math::

        \sigma_p = \sqrt{\frac{f_s}{2}\,\frac{1}{n_\mathrm{sims}}
        \sum_i x_{i,p}^2}.

    The mean is not subtracted: the maps of noise have mean zero. The factor
    :math:`f_s/2` is there because the weights of ``operator`` are the inverse of the
    one-sided PSD :math:`P(f)`, while the variance per frequency is
    :math:`(f_s/2)\,P(f)` (see ``_signal/realization.py``). The relative error of
    :math:`\sigma_p` is :math:`1/\sqrt{2 n_\mathrm{sims}}`: 13% with 30 simulations.

    Parameters
    ----------
    operator : NormalOperator
        The operator :math:`A` of the map, with its preconditioner.
    sample_rate : float
        Sampling frequency :math:`f_s`, in Hz.
    n_sims : int
        Number of simulations.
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
        Shape ``(n_unknowns,)``.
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
        b = _noise_rhs(operator, rng)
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

    sigma_pixel = np.sqrt(sample_rate / (2 * n_sims) * np.sum(squares, axis=0))
    return sigma_pixel, n_failed


def _noise_tod(
    noise: InverseNoise,
    chunks: NDArray[np.int64],
    rng: np.random.Generator,
    workers: int,
) -> NDArray[np.float64]:
    r"""
    A TOD of noise only, with the spectra of ``noise``.

    Every detector and every chunk is a free realization
    (:func:`~tolomeo._signal.realization.draw_noise`) of the one-sided PSD
    :math:`P_j(f) = 1 / N_j^{-1}(f)`, independent of the others.

    Parameters
    ----------
    noise : :class:`~tolomeo.mapmaking.InverseNoise`
        The noise model: its ``inv_noiseps`` is :math:`N_j^{-1}(f)`, shape
        ``(n_freqs, n_det)``, at the frequencies ``freqs``.
    chunks : :class:`~numpy.ndarray` of int64
        Boundaries of the chunks, as in ``scan.tod.chunks``: a realization does not go
        from a chunk to the next. Shape ``(n_chunks + 1,)``.
    rng : :class:`~numpy.random.Generator`
        Source of the random numbers. Every detector has a generator of its own, spawned
        from it: the noise does not depend on ``workers``.
    workers : int
        Number of threads, one detector each at a time.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The noise, in the unit of the scan of ``noise``. Shape ``(n_samples, n_det)``.
    """
    n_det = len(noise.channel_ids)
    sample_rate = noise.sample_rate

    rngs = rng.spawn(n_det)

    # bin 0 has no weight: infinite variance, which rfft_variances does not use
    psd = np.divide(
        1,
        noise.inv_noiseps,
        where=noise.inv_noiseps > 0,
        out=np.full_like(noise.inv_noiseps, np.inf),
    )

    tod = np.zeros((chunks[-1], n_det))

    def draw_detector(idet: int) -> None:
        """Fill the column of detector ``idet``."""
        for start, stop in pairwise(chunks):
            n = stop - start
            variances = rfft_variances(noise.freqs, psd[:, idet], n, sample_rate)
            tod[start:stop, idet] = draw_noise(variances, n, rngs[idet])

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # list: the exception of a thread is raised only when its result is read
        list(executor.map(draw_detector, range(n_det)))

    return tod
