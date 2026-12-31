from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array

from .._maps import _bin
from ._baselines import _expand, _sum_baselines

# samples of a block of CommonModeOperator, at least: with some hundreds of detectors
# the arrays of a block are a few MB
_BLOCK = 2048


def _baseline_blocks(starts: NDArray[np.int64]) -> list[tuple[int, int, slice]]:
    """
    The TOD cut into blocks of whole baselines, of at least ``_BLOCK`` samples each.

    Parameters
    ----------
    starts : :class:`~numpy.ndarray` of int64
        Boundaries of the baselines (:func:`_baseline_starts`). Shape
        ``(n_baselines + 1,)``.

    Returns
    -------
    list of tuple
        ``(first, last, rows)`` for every block: it holds the baselines
        ``first .. last - 1``, which are the samples ``rows`` of the TOD.
    """
    blocks = []
    first = 0
    for last in range(1, len(starts)):
        long_enough = starts[last] - starts[first] >= _BLOCK
        if long_enough or last == len(starts) - 1:
            blocks.append((first, last, slice(int(starts[first]), int(starts[last]))))
            first = last
    return blocks


def _inverse_or_zero(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """``1 / values``, and 0 where ``values`` is 0."""
    return np.divide(1.0, values, out=np.zeros_like(values), where=values > 0)


class DestripingOperator:
    r"""
    The matrix of the offsets, :math:`A = F^T C_n^{-1} Z F`, for the solvers of
    ``mapmaking/_solver.py`` (a ``CGOperator``).

    The unknowns are the offsets flattened, ``amplitudes.ravel()``: shape
    ``(n_baselines * n_det,)``. :math:`A` is singular: an offset common to every
    baseline of every detector is taken by the map, and :math:`Z` removes it
    (Keihänen et al. 2010), so :math:`A\,\mathbf{1} = 0`: :func:`destripe` sets the
    mean of the solution to 0.

    The solver never goes back to the TOD. With :math:`B = P^T C_n^{-1} F`, sparse of
    shape ``(n_pixels, n_baselines * n_det)``, and the diagonal
    :math:`M = P^T C_n^{-1} P` and :math:`D = F^T C_n^{-1} F`,

    .. math::

        A = D - B^T M^{-1} B.

    :math:`B_{p,(k,j)} = w_j N_{p,kj}`, with :math:`N_{p,kj}` the used samples of
    baseline :math:`k` of detector :math:`j` in pixel :math:`p`: every used sample is
    in one baseline and one pixel, so :math:`M` is the sum of the rows of :math:`B`
    and :math:`D` the sum of its columns.

    Parameters
    ----------
    pixels, used : :class:`~numpy.ndarray`
        Pixel of every sample, and whether it is used. Shape ``(n_samples, n_det)``.
    starts : :class:`~numpy.ndarray` of int64
        Boundaries of the baselines. Shape ``(n_baselines + 1,)``.
    weights : :class:`~numpy.ndarray` of float64
        :math:`C_n^{-1}` of every detector. Shape ``(n_det,)``.
    n_pixels : int
        Pixels of the map.
    """

    def __init__(
        self,
        pixels: NDArray[np.integer],
        used: NDArray[np.bool_],
        starts: NDArray[np.int64],
        weights: NDArray[np.float64],
        n_pixels: int,
    ) -> None:
        self.pixels = pixels
        self.used = used
        self.starts = starts
        self.weights = weights
        self.n_pixels = n_pixels

        n_used = _sum_baselines(used.astype(float), starts)
        diagonal = n_used * self.weights
        self._shape = diagonal.shape  # (n_baselines, n_det)
        self._diagonal = diagonal.ravel()
        self._inverse_diagonal = np.divide(
            1.0, diagonal, out=np.zeros_like(diagonal), where=diagonal > 0
        )

        # B: the column of (k, j) is k * n_det + j, as in amplitudes.ravel(), and the
        # samples of a baseline in the same pixel are summed into w_j N_{p,kj}
        n_baselines, n_det = self._shape
        sample_baseline = np.repeat(np.arange(n_baselines), np.diff(starts))
        sample_column = sample_baseline[:, None] * n_det + np.arange(n_det)

        values = np.broadcast_to(self.weights, used.shape)[used]
        rows = self.pixels[used]
        columns = sample_column[used]
        self._coupling = csr_array(
            (values, (rows, columns)), shape=(n_pixels, n_baselines * n_det)
        )

        pixel_weights = self._coupling.sum(axis=1)  # M
        self._inverse_pixel_weights = np.divide(
            1.0,
            pixel_weights,
            out=np.zeros_like(pixel_weights),
            where=pixel_weights > 0,
        )

    def project(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""
        :math:`A x = D x - B^T M^{-1} B\,x`, on vectors of the pixels and of the offsets
        only: :math:`B x` is the numerator of the binned map of the offsets,
        :math:`M^{-1} B x` that map, and :math:`B^T` sums it, weighted, over every
        baseline.

        Parameters
        ----------
        x : :class:`~numpy.ndarray` of float64
            Offsets, flattened. Shape ``(n_baselines * n_det,)``.

        Returns
        -------
        :class:`~numpy.ndarray` of float64
            Shape ``(n_baselines * n_det,)``.
        """
        offsets_map = self._inverse_pixel_weights * (self._coupling @ x)
        return self._diagonal * x - self._coupling.T @ offsets_map

    def right_hand_side(self, signal: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""
        The right-hand side of the system, :math:`b = F^T C_n^{-1} Z\,y`.

        Computed as :math:`F^T C_n^{-1} y - B^T M^{-1} P^T C_n^{-1} y`, with
        :math:`B = P^T C_n^{-1} F` and :math:`M = P^T C_n^{-1} P` of the operator: the
        same :math:`Z` as in :meth:`project`, without a TOD in between.

        Parameters
        ----------
        signal : :class:`~numpy.ndarray` of float64
            The TOD :math:`y`. Shape ``(n_samples, n_det)``.

        Returns
        -------
        :class:`~numpy.ndarray` of float64
            Flattened as the offsets. Shape ``(n_baselines * n_det,)``.
        """
        # P^T C_n^-1 y: the numerator of the binned map of the data
        binned = _bin(
            self.pixels,
            self.used,
            self.n_pixels,
            values=signal,
            det_weights=self.weights,
        )
        # F^T C_n^-1 y: the used samples, weighted, summed over every baseline; the
        # others set to 0 and not multiplied by it, since a NaN times 0 is NaN
        weighted = np.where(self.used, signal, 0.0)
        weighted *= self.weights
        summed = _sum_baselines(weighted, self.starts).ravel()

        return summed - self._coupling.T @ (self._inverse_pixel_weights * binned)

    def precondition(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""
        :math:`D^{-1} r`, with :math:`D = F^T C_n^{-1} F` diagonal: for a baseline of
        detector :math:`j`, its used samples times :math:`w_j`.

        Parameters
        ----------
        r : :class:`~numpy.ndarray` of float64
            Shape ``(n_baselines * n_det,)``.

        Returns
        -------
        :class:`~numpy.ndarray` of float64
            Shape ``(n_baselines * n_det,)``; 0 for a baseline without used samples.
        """
        return r * self._inverse_diagonal.ravel()


class CommonModeOperator:
    r"""
    The matrix of the offsets and of the common modes, :math:`A = F^T C_n^{-1} Z F`, for
    the solvers of ``mapmaking/_solver.py`` (a ``CGOperator``).

    A common mode is a noise that the detectors share: one unknown per sample,
    :math:`c_{tq}`, that detector :math:`j` sees with the coefficient :math:`G_{jq}`,

    .. math::

        (F x)_{tj} = a_{kj} + \sum_q c_{tq}\, G_{jq}.

    With one mode and :math:`G = 1` it is the same for all the detectors.

    The unknowns are the offsets flattened, ``amplitudes.ravel()``, followed by the
    common modes flattened, ``common_mode.ravel()`` with ``common_mode`` of shape
    ``(n_samples, n_modes)``: shape ``(n_baselines * n_det + n_samples * n_modes,)``.

    :class:`DestripingOperator` never goes back to the TOD, but here that does not pay:
    an unknown per sample makes :math:`P^T C_n^{-1} F` as large as the TOD, and
    :math:`F^T C_n^{-1} F` is no longer diagonal, since a sample has both an offset and
    a common mode. So :math:`F^T C_n^{-1} Z x` is computed as it is written, in two
    passes over the TOD :math:`x`:

    1. the binned map of :math:`x`, with all the detectors;
    2. :math:`x` without that map read back along the pointing, weighted, and summed
       twice: over the samples of every baseline of every detector, :math:`F^T` of the
       offsets, and over the detectors at every sample, times their coefficients,
       :math:`F^T` of the common modes.

    With :math:`x = y` it is the right-hand side, with :math:`x = F a` the matrix
    applied to the unknowns. The passes go through blocks of whole baselines, shared
    among the threads: no array as large as the TOD is created. The result changes at
    rounding level with ``workers``.

    :math:`A` is singular. Its kernel holds the unknowns that the map can take:

    * a constant, on the offsets or on the common mode;
    * a gradient of the sky :math:`\mathbf g`: a detector at :math:`\mathbf r_j` from
      the boresight :math:`\mathbf r(t)` sees
      :math:`\mathbf g \cdot \mathbf r(t) + \mathbf g \cdot \mathbf r_j`, a common mode
      plus an offset. This holds up to the size of a pixel, and if the field does not
      rotate during the scan;

    and a constant moved from the offsets of a baseline to its common mode, which does
    not change :math:`F a`. The system is consistent and the conjugate gradient
    converges.

    Parameters
    ----------
    pixels, used : :class:`~numpy.ndarray`
        Pixel of every sample, and whether it is used. Shape ``(n_samples, n_det)``.
    starts : :class:`~numpy.ndarray` of int64
        Boundaries of the baselines. Shape ``(n_baselines + 1,)``.
    weights : :class:`~numpy.ndarray` of float64
        :math:`C_n^{-1}` of every detector. Shape ``(n_det,)``.
    n_pixels : int
        Pixels of the map.
    workers : int
        Threads, already resolved by ``_resolve_workers``. Defaults to ``1``.
    coefficients : :class:`~numpy.ndarray` of float64, optional
        :math:`G`, how much every detector sees every common mode. Any unit: only
        :math:`c_{tq} G_{jq}` has to be in the unit of the TOD. No column can be a
        combination of the others: the modes would be the same unknown. Shape
        ``(n_det, n_modes)``. Defaults to ``None``: one mode, 1 for all of them.
    """

    def __init__(
        self,
        pixels: NDArray[np.integer],
        used: NDArray[np.bool_],
        starts: NDArray[np.int64],
        weights: NDArray[np.float64],
        n_pixels: int,
        workers: int = 1,
        coefficients: NDArray[np.float64] | None = None,
    ) -> None:
        self.used = used
        self.starts = starts
        self.weights = weights
        self.n_pixels = n_pixels
        self.coefficients = (
            np.ones((pixels.shape[1], 1)) if coefficients is None else coefficients
        )

        self._n_modes = self.coefficients.shape[1]

        # the samples that are not used go to a virtual pixel after the last one, as in
        # gls_map: the binning needs no mask. int32 is half the memory of the pixels
        self.pixels = pixels.astype(np.int32)
        self.pixels[~used] = n_pixels

        self._shape = (len(starts) - 1, used.shape[1])  # (n_baselines, n_det)
        self._n_offsets = self._shape[0] * self._shape[1]

        # contiguous blocks for every thread; never more threads than blocks
        blocks = _baseline_blocks(starts)
        edges = np.linspace(0, len(blocks), min(workers, len(blocks)) + 1, dtype=int)
        self._ranges = [blocks[i:j] for i, j in pairwise(edges)]

        # M = P^T C_n^-1 P, and the diagonal of F^T C_n^-1 F: the weights of the used
        # samples summed over every pixel, every baseline and every sample
        pixel_weights = np.zeros(n_pixels + 1)
        diagonal = np.empty(self._n_offsets + len(used) * self._n_modes)
        offsets, common_mode = self._split(diagonal)
        for first, last, rows in blocks:
            block = np.where(used[rows], weights, 0.0)
            pixel_weights += self._bin_block(block, rows)
            offsets[first:last] = _sum_baselines(
                block, starts[first : last + 1] - rows.start
            )
            common_mode[rows] = block @ self.coefficients**2

        pixel_weights[n_pixels] = 0.0  # the map read back in the virtual pixel is 0
        self._inverse_pixel_weights = _inverse_or_zero(pixel_weights)
        self._inverse_diagonal = _inverse_or_zero(diagonal)

    def _split(
        self, x: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        The offsets ``(n_baselines, n_det)`` and the common modes
        ``(n_samples, n_modes)`` of a vector of the unknowns. They are views: writing in
        them writes in ``x``.
        """
        offsets = x[: self._n_offsets].reshape(self._shape)
        common_mode = x[self._n_offsets :].reshape(-1, self._n_modes)
        return offsets, common_mode

    def _bin_block(
        self, values: NDArray[np.float64], rows: slice
    ) -> NDArray[np.float64]:
        """Sum of ``values``, the samples ``rows`` of a TOD, in every pixel."""
        return np.bincount(
            self.pixels[rows].ravel(),
            weights=values.ravel(),
            minlength=self.n_pixels + 1,
        )

    def _template_sums(
        self, tod_block: Callable[[int, int, slice], NDArray[np.float64]]
    ) -> NDArray[np.float64]:
        r"""
        :math:`F^T C_n^{-1} Z x`, in the two passes of the class.

        Parameters
        ----------
        tod_block : callable
            ``tod_block(first, last, rows)`` gives the samples ``rows`` of :math:`x`,
            those of the baselines ``first .. last - 1``, for every detector. It is
            called from several threads. What it gives for a sample that is not used
            does not matter, NaN included.

        Returns
        -------
        :class:`~numpy.ndarray` of float64
            The sums over the baselines, flattened as the offsets, followed by the sums
            over the detectors of every mode. Shape
            ``(n_baselines * n_det + n_samples * n_modes,)``.
        """
        out = np.empty(self._n_offsets + len(self.used) * self._n_modes)
        offsets, common_mode = self._split(out)

        def bin_blocks(blocks: list) -> NDArray[np.float64]:
            """First pass: numerator of the binned map, from some of the blocks."""
            total = np.zeros(self.n_pixels + 1)
            for first, last, rows in blocks:
                block = self.weights * tod_block(first, last, rows)
                total += self._bin_block(block, rows)
            return total

        def sum_blocks(blocks: list) -> None:
            """Second pass: every thread writes the rows of its own blocks."""
            for first, last, rows in blocks:
                rest = tod_block(first, last, rows) - binned[self.pixels[rows]]
                rest *= self.weights
                rest[~self.used[rows]] = 0.0
                offsets[first:last] = _sum_baselines(
                    rest, self.starts[first : last + 1] - rows.start
                )
                common_mode[rows] = rest @ self.coefficients

        with ThreadPoolExecutor(max_workers=len(self._ranges)) as executor:
            binned = sum(executor.map(bin_blocks, self._ranges))
            # a sample that is not used can be NaN, and 0 * NaN is NaN
            binned[self.n_pixels] = 0.0
            binned *= self._inverse_pixel_weights
            # list() waits for the threads, and raises here what they raised
            list(executor.map(sum_blocks, self._ranges))

        return out

    def project(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""
        :math:`A x = F^T C_n^{-1} Z F\,x`.

        Parameters
        ----------
        x : :class:`~numpy.ndarray` of float64
            Offsets and common modes, flattened. Shape
            ``(n_baselines * n_det + n_samples * n_modes,)``.

        Returns
        -------
        :class:`~numpy.ndarray` of float64
            Shape ``(n_baselines * n_det + n_samples * n_modes,)``.
        """
        offsets, common_mode = self._split(x)

        def model(first: int, last: int, rows: slice) -> NDArray[np.float64]:
            """``F x`` of a block: the offset of every sample plus its common mode."""
            block = _expand(offsets[first:last], self.starts[first : last + 1])
            block += common_mode[rows] @ self.coefficients.T
            return block

        return self._template_sums(model)

    def right_hand_side(self, signal: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""
        The right-hand side of the system, :math:`b = F^T C_n^{-1} Z\,y`.

        Parameters
        ----------
        signal : :class:`~numpy.ndarray` of float64
            The TOD :math:`y`. Shape ``(n_samples, n_det)``.

        Returns
        -------
        :class:`~numpy.ndarray` of float64
            As the unknowns. Shape ``(n_baselines * n_det + n_samples * n_modes,)``.
        """
        return self._template_sums(lambda first, last, rows: signal[rows])

    def precondition(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        r"""
        ``r`` divided by the diagonal of :math:`F^T C_n^{-1} F`: the weights of the used
        samples summed over every baseline and, for the common mode, over the detectors
        at every sample.

        Parameters
        ----------
        r : :class:`~numpy.ndarray` of float64
            Shape ``(n_baselines * n_det + n_samples * n_modes,)``.

        Returns
        -------
        :class:`~numpy.ndarray` of float64
            Shape ``(n_baselines * n_det + n_samples * n_modes,)``; 0 for an unknown
            without used samples, which therefore stays 0 in the solver.
        """
        return r * self._inverse_diagonal
