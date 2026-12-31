r"""
Destriping map maker: the correlated noise as offsets constant over baselines, one per
detector, and a common mode of all the detectors, found together with the map.

The method of Madam (Keihänen et al. 2010, A&A 510, A57). The TOD is
:math:`y = P m + F a + n`: :math:`P` the pointing, :math:`m` the map, :math:`F a` the
correlated noise and :math:`n` white noise of covariance :math:`C_n`. For the sample
:math:`t` of detector :math:`j`, in the baseline :math:`k`,

.. math::

    y_{tj} = m_{p(t, j)} + a_{kj} + c_t + n_{tj},

with :math:`a_{kj}` the offset of the baseline and :math:`c_t` the common mode, one
unknown per sample and the same for every detector: the atmosphere, which changes
faster than the baselines. The common mode in the model, with one offset per subscan,
is the default of the destriper of G. de Gasperis for MISTRAL (2026). It is optional
here; without it :math:`F` holds the offsets only. The unknowns :math:`a`, offsets and
common mode, solve (eq. 7 of Keihänen et al., without the noise prior)

.. math::

    F^T C_n^{-1} Z F\,a = F^T C_n^{-1} Z\,y, \qquad
    Z = I - P\,(P^T C_n^{-1} P)^{-1} P^T C_n^{-1},

where :math:`Z` removes from a TOD its binned map read back along the pointing; the
map is the binned map of the TOD without them (their eq. 10),
:math:`m = (P^T C_n^{-1} P)^{-1} P^T C_n^{-1} (y - F a)`.

Whatever is in the model comes back: with :math:`y \to y - F b` the solution is
:math:`a - b` and the map does not change. What is not in it (a common mode removed
before with one gain per detector, a slope per subscan) is lost for the map: the TOD
goes to the destriper calibrated and not cleaned.
"""

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.sparse import coo_array, csr_array
from scipy.sparse.csgraph import connected_components
from scipy.stats import median_abs_deviation

from .._lib.messages import _log_progress, _warn
from .._lib.parallel import _resolve_workers
from .._lib.seeds import _resolve_seed
from .._lib.units import _ARCSEC_PER_RAD
from .._typing import ResidualNorm
from ..coordinates._transforms import radec2xy, rot
from ..map import MapGeometry
from ..masks import RadiusMask
from ..scan import Scan, TimeOrderedData
from ._error import _noise_tod
from ._maps import _bin
from ._noise import InverseNoise, estimate_inverse_noise
from ._pointing import _pointing_matrix
from ._results import FillSeeds, MapResult, NoiseSims, Observation, SolverInfo
from ._solver import _conjugate_gradient

__all__ = ["Baselines", "destripe", "destriped_map", "remove_baselines"]

logger = logging.getLogger(__name__)

# samples of a block of CommonModeOperator, at least: with some hundreds of detectors
# the arrays of a block are a few MB
_BLOCK = 2048

# the fit of the plane of the map in destripe without a mask: the pixels farther than
# _PLANE_CLIP standard deviations from the plane are the source, and are left out; the
# fit is repeated until they do not change, _PLANE_MAXITER times at most
_PLANE_CLIP = 3.0
_PLANE_MAXITER = 100


class Baselines(BaseModel):
    """
    Correlated noise found by the destriper: the offsets, one per baseline and per
    detector, and the common mode, one value per sample.

    Attributes
    ----------
    amplitudes : :class:`~numpy.ndarray` of float64
        Offset of every baseline of every detector, in the unit of the TOD: the
        correlated noise of the detector as a constant over the baseline. Shape
        ``(n_baselines, n_det)``.
    starts : :class:`~numpy.ndarray` of int64
        First sample of every baseline, followed by ``n_samples``: baseline ``k`` is
        ``signal[starts[k]:starts[k + 1]]``, as ``segments`` of
        :class:`~tolomeo.scan.TimeOrderedData`. Shape ``(n_baselines + 1,)``.
    n_iter : int
        Iterations of the solver.
    residual : float
        Relative residual at which the solver stopped.
    converged : bool
        Whether the solver reached its tolerance, as the ``converged`` of
        :class:`~tolomeo.mapmaking.MapResult`.
    common_mode : :class:`~numpy.ndarray` of float64, optional
        Common mode of all the detectors at every sample, in the unit of the TOD; the
        offsets of every baseline then have zero mean over the detectors. Shape
        ``(n_samples,)``. Defaults to ``None``: a model without common mode.
    baseline_length : float, optional
        The ``baseline_length`` given to :func:`destripe`, in seconds. Defaults to
        ``None``: one baseline per subscan.
    mask : :class:`~tolomeo.masks.RadiusMask`, optional
        The ``mask`` given to :func:`destripe`. Defaults to ``None``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    amplitudes: NDArray[np.float64]  # shape (n_baselines, n_det)
    starts: NDArray[np.int64]  # shape (n_baselines + 1,)
    n_iter: int
    residual: float
    converged: bool
    common_mode: NDArray[np.float64] | None = None  # shape (n_samples,)
    baseline_length: float | None = None  # s
    mask: RadiusMask | None = None


def baseline_starts(
    tod: TimeOrderedData, length: float | None = None
) -> NDArray[np.int64]:
    """
    Boundaries of the baselines: every subscan cut into baselines of about ``length``.

    No baseline crosses the end of a subscan (``tod.segments``), where the telescope
    turns. A subscan of ``n`` samples is cut into
    ``max(1, round(n / (length * tod.sample_rate)))`` baselines of equal length, to
    one sample: none is much shorter than the others.

    Parameters
    ----------
    tod : :class:`~tolomeo.scan.TimeOrderedData`
        The TOD, with its subscans (``segments``) and its ``sample_rate``.
    length : float, optional
        Length of a baseline, in seconds. Positive. Defaults to ``None``: one baseline
        per subscan, the starting point that Madam suggests without the noise prior
        (Keihänen et al. 2010, Sect. 9).

    Returns
    -------
    :class:`~numpy.ndarray` of int64
        First sample of every baseline, followed by ``n_samples``. Shape
        ``(n_baselines + 1,)``.

    Raises
    ------
    ValueError
        If ``length`` is not positive, or shorter than one sample.
    """
    if length is None:
        return tod.segments.copy()

    if length <= 0:
        raise ValueError(f"`length` must be positive, got {length}.")
    if length < 1 / tod.sample_rate:
        raise ValueError(
            f"`length` must be at least one sample, {1 / tod.sample_rate:.3g} s, got "
            f"{length} s."
        )

    n_baselines = np.maximum(
        1, np.round(np.diff(tod.segments) / (length * tod.sample_rate))
    ).astype(np.int64)

    firsts = []
    for (start, stop), count in zip(pairwise(tod.segments), n_baselines, strict=True):
        samples = np.arange(start, stop)
        pieces = np.array_split(samples, count)
        firsts.append([piece[0] for piece in pieces])

    return np.concatenate(firsts + [[tod.n_samples]])


def _expand(
    amplitudes: NDArray[np.float64], starts: NDArray[np.int64]
) -> NDArray[np.float64]:
    """
    :math:`F a`: the offset of every baseline on each of its samples.

    Parameters
    ----------
    amplitudes : :class:`~numpy.ndarray` of float64
        One offset per baseline and per detector. Shape ``(n_baselines, n_det)``.
    starts : :class:`~numpy.ndarray` of int64
        Boundaries of the baselines (:func:`baseline_starts`). Shape
        ``(n_baselines + 1,)``.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        A TOD. Shape ``(n_samples, n_det)``.
    """
    return np.repeat(amplitudes, np.diff(starts), axis=0)


def _sum_baselines(
    values: NDArray[np.float64], starts: NDArray[np.int64]
) -> NDArray[np.float64]:
    """
    :math:`F^T x`: the sum of the samples of every baseline, detector by detector.

    Parameters
    ----------
    values : :class:`~numpy.ndarray` of float64
        A TOD. Shape ``(n_samples, n_det)``.
    starts : :class:`~numpy.ndarray` of int64
        Boundaries of the baselines (:func:`baseline_starts`). Shape
        ``(n_baselines + 1,)``.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        Shape ``(n_baselines, n_det)``.
    """
    return np.add.reduceat(values, starts[:-1], axis=0)


def _linked_baselines(
    pixels: NDArray[np.uintp],
    used: NDArray[np.bool_],
    starts: NDArray[np.int64],
    n_pixels: int,
) -> NDArray[np.bool_]:
    """
    Which offsets the destriper can determine.

    Two offsets are linked if they have a pixel in common: the sky there is the same, so
    the difference of their samples is the difference of the offsets. The links are
    followed from one offset to the next, and split the offsets into groups. Between two
    groups there is no comparison: their relative level is unknown. The largest group is
    the map; the others are a few baselines at its edge, seen by one or two detectors.

    Parameters
    ----------
    pixels : :class:`~numpy.ndarray` of uintp
        Flat pixel of every sample. Shape ``(n_samples, n_det)``.
    used : :class:`~numpy.ndarray` of bool
        True for the samples in the map and not flagged: the others link nothing, and
        their pixel has no meaning. Shape ``(n_samples, n_det)``.
    starts : :class:`~numpy.ndarray` of int64
        Boundaries of the baselines (:func:`baseline_starts`). Shape
        ``(n_baselines + 1,)``.
    n_pixels : int
        Pixels of the map.

    Returns
    -------
    :class:`~numpy.ndarray` of bool
        True for the offsets of the largest group, False for the others and for the
        baselines without used samples. Shape ``(n_baselines, n_det)``.
    """
    n_baselines, n_det = len(starts) - 1, pixels.shape[1]
    n_offsets = n_baselines * n_det

    # one link for every run of samples on the same pixel, not for every sample: a
    # detector stays on a pixel for several samples, and the links would be 10 times more
    first = used.copy()
    first[1:] &= (pixels[1:] != pixels[:-1]) | ~used[:-1]
    first[starts[:-1]] = used[starts[:-1]]
    rows, dets = np.nonzero(first)

    # the offset of every link: baseline k of detector j is k * n_det + j
    baseline = np.repeat(np.arange(n_baselines), np.diff(starts))
    offsets = baseline[rows] * n_det + dets

    # a graph whose nodes are the pixels, then the offsets: a link joins an offset to a
    # pixel that it observes, and two offsets on the same pixel are in the same group
    n_nodes = n_pixels + n_offsets
    links = coo_array(
        (np.ones(len(rows)), (pixels[rows, dets], n_pixels + offsets)),
        shape=(n_nodes, n_nodes),
    )
    _, groups = connected_components(links, directed=False)
    groups = groups[n_pixels:].reshape(n_baselines, n_det)

    observed = _sum_baselines(used, starts) > 0
    largest = np.bincount(groups[observed]).argmax()
    return observed & (groups == largest)


def _baseline_blocks(starts: NDArray[np.int64]) -> list[tuple[int, int, slice]]:
    """
    The TOD cut into blocks of whole baselines, of at least ``_BLOCK`` samples each.

    Parameters
    ----------
    starts : :class:`~numpy.ndarray` of int64
        Boundaries of the baselines (:func:`baseline_starts`). Shape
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
    The matrix of the offsets and of the common mode, :math:`A = F^T C_n^{-1} Z F`, for
    the solvers of ``mapmaking/_solver.py`` (a ``CGOperator``).

    The unknowns are the offsets flattened, ``amplitudes.ravel()``, followed by the
    common mode: shape ``(n_baselines * n_det + n_samples,)``.

    :class:`DestripingOperator` never goes back to the TOD, but here that does not pay:
    an unknown per sample makes :math:`P^T C_n^{-1} F` as large as the TOD, and
    :math:`F^T C_n^{-1} F` is no longer diagonal, since a sample has both an offset and
    a common mode. So :math:`F^T C_n^{-1} Z x` is computed as it is written, in two
    passes over the TOD :math:`x`:

    1. the binned map of :math:`x`, with all the detectors;
    2. :math:`x` without that map read back along the pointing, weighted, and summed
       twice: over the samples of every baseline of every detector, :math:`F^T` of the
       offsets, and over the detectors at every sample, :math:`F^T` of the common mode.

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
    """

    def __init__(
        self,
        pixels: NDArray[np.integer],
        used: NDArray[np.bool_],
        starts: NDArray[np.int64],
        weights: NDArray[np.float64],
        n_pixels: int,
        workers: int = 1,
    ) -> None:
        self.used = used
        self.starts = starts
        self.weights = weights
        self.n_pixels = n_pixels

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
        diagonal = np.empty(self._n_offsets + len(used))
        offsets, common_mode = self._split(diagonal)
        for first, last, rows in blocks:
            block = np.where(used[rows], weights, 0.0)
            pixel_weights += self._bin_block(block, rows)
            offsets[first:last] = _sum_baselines(
                block, starts[first : last + 1] - rows.start
            )
            common_mode[rows] = block.sum(axis=1)

        pixel_weights[n_pixels] = 0.0  # the map read back in the virtual pixel is 0
        self._inverse_pixel_weights = _inverse_or_zero(pixel_weights)
        self._inverse_diagonal = _inverse_or_zero(diagonal)

    def _split(
        self, x: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        The offsets ``(n_baselines, n_det)`` and the common mode ``(n_samples,)`` of a
        vector of the unknowns. They are views: writing in them writes in ``x``.
        """
        return x[: self._n_offsets].reshape(self._shape), x[self._n_offsets :]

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
            over the detectors. Shape ``(n_baselines * n_det + n_samples,)``.
        """
        out = np.empty(self._n_offsets + len(self.used))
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
                common_mode[rows] = rest.sum(axis=1)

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
            Offsets, flattened, and common mode. Shape
            ``(n_baselines * n_det + n_samples,)``.

        Returns
        -------
        :class:`~numpy.ndarray` of float64
            Shape ``(n_baselines * n_det + n_samples,)``.
        """
        offsets, common_mode = self._split(x)

        def model(first: int, last: int, rows: slice) -> NDArray[np.float64]:
            """``F x`` of a block: the offset of every sample plus its common mode."""
            block = _expand(offsets[first:last], self.starts[first : last + 1])
            block += common_mode[rows, None]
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
            As the unknowns. Shape ``(n_baselines * n_det + n_samples,)``.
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
            Shape ``(n_baselines * n_det + n_samples,)``.

        Returns
        -------
        :class:`~numpy.ndarray` of float64
            Shape ``(n_baselines * n_det + n_samples,)``; 0 for an unknown without used
            samples, which therefore stays 0 in the solver.
        """
        return r * self._inverse_diagonal


def _pointing_and_weights(
    scan: Scan,
    geometry: MapGeometry,
    inv_noise: InverseNoise | None,
    workers: int,
) -> tuple[NDArray[np.uintp], NDArray[np.bool_], NDArray[np.float64]]:
    """
    Pixel of every sample, whether it is used, and the weight of every detector: what
    :func:`destripe` and :func:`destriped_map` both need.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        The scan, with its pointing, its detector offsets and its flags.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.
    inv_noise : :class:`~tolomeo.mapmaking.InverseNoise` or None
        Noise model of ``scan``, whose ``lag_zero`` are the weights; None gives the
        same weight, 1, to every detector.
    workers : int
        Threads of the pointing, already resolved by ``_resolve_workers``.

    Returns
    -------
    pixels : :class:`~numpy.ndarray` of uintp
        Flat pixel of every sample (``_pointing_matrix``). Shape ``(n_samples, n_det)``.
    used : :class:`~numpy.ndarray` of bool
        True for the samples inside the map and not flagged in ``scan.tod.flags``.
        Shape ``(n_samples, n_det)``.
    weights : :class:`~numpy.ndarray` of float64
        :math:`C_n^{-1}` of every detector, up to a common factor. Shape ``(n_det,)``.

    Raises
    ------
    ValueError
        If ``inv_noise`` is not of the detectors of ``scan``.
    """
    pixels, valid = _pointing_matrix(
        coords=scan.pointing, offsets=scan.offsets, geometry=geometry, workers=workers
    )
    used = valid & scan.tod.flags[:, None]

    if inv_noise is None:
        weights = np.ones(scan.tod.n_det)
    else:
        inv_noise.check_scan(scan)
        weights = inv_noise.lag_zero

    return pixels, used, weights


def _weighted_map(
    signal: NDArray[np.float64],
    pixels: NDArray[np.uintp],
    used: NDArray[np.bool_],
    weights: NDArray[np.float64],
    geometry: MapGeometry,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Binned map of a TOD, with the weights of the detectors.

    Parameters
    ----------
    signal : :class:`~numpy.ndarray` of float64
        The TOD. Shape ``(n_samples, n_det)``.
    pixels, used, weights : :class:`~numpy.ndarray`
        From :func:`_pointing_and_weights`.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.

    Returns
    -------
    image : :class:`~numpy.ndarray` of float64
        The map, NaN in the pixels without samples. Shape ``(ny, nx)``.
    den : :class:`~numpy.ndarray` of float64
        Weight map, 0 in the pixels without samples. Shape ``(ny, nx)``.
    """
    num = _bin(pixels, used, geometry.n_pixels, values=signal, det_weights=weights)
    den = _bin(pixels, used, geometry.n_pixels, det_weights=weights)
    image = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

    shape = (geometry.ny, geometry.nx)
    return image.reshape(shape), den.reshape(shape)


def _plane_as_baselines(
    plane: NDArray[np.float64],
    scan: Scan,
    geometry: MapGeometry,
    starts: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""
    A plane of the map read along the pointing, as offsets and common mode.

    On the plane :math:`c_0 + \mathbf g \cdot \mathbf r` the detector :math:`j`, at
    :math:`\mathbf o_j` from the boresight :math:`\mathbf r_t`, reads

    .. math::

        \big[c_0 + \mathbf g \cdot (\mathbf r_t + \bar{\mathbf o})\big]
        + \mathbf g \cdot (\mathbf o_j - \bar{\mathbf o}),

    with :math:`\bar{\mathbf o}` the mean of :math:`\mathbf o_j` over the detectors.
    The first term is the same for all of them, a common mode; the second does not
    depend on the boresight, an offset. With ``frame="radec"`` :math:`\mathbf o_j`
    turns with the parallactic angle, which hardly changes in a subscan: the offset is
    the mean over the baseline.

    Parameters
    ----------
    plane : :class:`~numpy.ndarray` of float64
        The plane in every pixel, from :func:`_fit_plane`. Shape ``(ny, nx)``.
    scan : :class:`~tolomeo.scan.Scan`
        The scan, with its pointing and its detector offsets.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid of ``plane``.
    starts : :class:`~numpy.ndarray` of int64
        Boundaries of the baselines (:func:`baseline_starts`). Shape
        ``(n_baselines + 1,)``.

    Returns
    -------
    amplitudes : :class:`~numpy.ndarray` of float64
        The offsets, with zero mean over the detectors. Shape ``(n_baselines, n_det)``.
    common_mode : :class:`~numpy.ndarray` of float64
        The common mode, 0 in the samples without pointing (NaN). Shape
        ``(n_samples,)``.
    """
    ny, nx = plane.shape
    pixel_size = geometry.pixel_size / _ARCSEC_PER_RAD  # arcsec -> radians
    slope_x = (plane[0, -1] - plane[0, 0]) / ((nx - 1) * pixel_size)
    slope_y = (plane[-1, 0] - plane[0, 0]) / ((ny - 1) * pixel_size)

    # boresight on the map, and the slopes along the offsets lon and lat, as the
    # positions of the detectors in _pointing_matrix
    coords = scan.pointing
    x, y = radec2xy(
        coords.ra, coords.dec, *geometry.center, projection=geometry.projection
    )
    if geometry.frame == "azel":
        x, y = rot(-x, y, -coords.par_angle)
        slope_lon = np.full_like(x, slope_x)
        slope_lat = np.full_like(x, slope_y)
    else:
        x = -x
        slope_lon, slope_lat = rot(slope_x, slope_y, -coords.par_angle)

    lon, lat = scan.offsets["lon"], scan.offsets["lat"]

    # the center of the map, x = y = 0, is where the plane has its mean
    common_mode = plane.mean() + slope_x * x + slope_y * y
    common_mode += slope_lon * lon.mean() + slope_lat * lat.mean()

    slopes = np.stack([slope_lon, slope_lat], axis=1)  # (n_samples, 2)
    known = np.isfinite(slopes)
    n_known = np.maximum(_sum_baselines(known.astype(np.float64), starts), 1.0)
    means = _sum_baselines(np.where(known, slopes, 0.0), starts) / n_known
    amplitudes = means @ np.stack([lon - lon.mean(), lat - lat.mean()])

    return amplitudes, np.where(np.isfinite(common_mode), common_mode, 0.0)


def destripe(
    scan: Scan,
    geometry: MapGeometry,
    inv_noise: InverseNoise | None = None,
    *,
    common_mode: bool = True,
    baseline_length: float | None = None,
    mask: RadiusMask | None = None,
    residual_norm: ResidualNorm = "plain",
    tol: float = 1e-6,
    maxiter: int = 300,
    workers: int | None = -1,
    log_level: int = logging.INFO,
) -> Baselines:
    r"""
    Correlated noise of a scan, as the offsets of its baselines and a common mode: the
    solution of :math:`F^T C_n^{-1} Z F\,a = F^T C_n^{-1} Z\,y` with the conjugate
    gradient.

    The samples outside the map or flagged in ``scan.tod.flags`` are not used, as in
    :func:`~tolomeo.mapmaking.gls_map`.

    The data do not determine everything, and the map keeps what is left:

    * without the common mode its mean is arbitrary: the offsets are given zero mean
      after the solver;
    * with the common mode a gradient of the sky over the whole map is arbitrary too
      (see :class:`CommonModeOperator`), and what the solver leaves there is not a
      measurement. A plane, fitted on the pixels without the source, is moved from the
      map to the offsets and the common mode: every map of the scan without them has
      the background at 0. A real gradient of the sky as large as the field is lost;
    * without subscans in two crossed directions, a sky that changes only across the
      subscans is the same as an offset per subscan: stripes stay in the map;
    * a baseline with no pixel in common with the rest of the map, even through other
      baselines, has no level: a few at the edge, seen by one or two detectors
      (:func:`_linked_baselines`). The solver leaves them out, and then their samples
      get the median of the map as their mean, so that the raw level of the detector is
      neither in the map nor in the noise spectra. In the pixels that only they observe
      the mean along the baseline is not a measurement.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        Calibrated scan, not cleaned: a common mode or a slope removed before takes some
        sky with it, which the destriper can give back only if it is in its model.
        ``scan.tod.signal`` is ``(n_samples, n_det)`` float64 without NaN,
        ``scan.tod.flags`` is ``(n_samples,)`` bool with ``True`` for a good sample.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid of :math:`Z`, the resolution of the destriping.
    inv_noise : :class:`~tolomeo.mapmaking.InverseNoise`, optional
        Noise model of ``scan``: its ``lag_zero`` is :math:`C_n^{-1}`, up to a factor
        common to the detectors, which without the noise prior does not change the
        offsets. Defaults to ``None``: the same weight for every detector.
    common_mode : bool
        Whether the model has a common mode: one unknown per sample, the same for all
        the detectors, as the atmosphere. It assumes that the detectors have the same
        response to it, so the scan must be calibrated. Without it the noise that
        changes faster than the baselines stays in the map. Defaults to ``True``.
    baseline_length : float, optional
        Length of a baseline, in seconds (see :func:`baseline_starts`). Defaults to
        ``None``: one baseline per subscan.
    mask : :class:`~tolomeo.masks.RadiusMask`, optional
        Where the source is: the pixels inside its radius are not used to fit the plane.
        It is needed when the source fills a large part of the map. Not used without the
        common mode. Defaults to ``None``: the source is found by its amplitude.
    residual_norm : :class:`~tolomeo._typing.ResidualNorm`
        Norm of the relative residual that stops the solver, as in
        :func:`~tolomeo.mapmaking.gls_map`. Defaults to ``"plain"``.
    tol : float
        Relative residual at which the solver stops. Defaults to ``1e-6``.
    maxiter : int
        Maximum number of iterations of the solver. Defaults to ``300``.
    workers : int or None, optional
        Threads of the pointing and, with the common mode, of the solver, with the
        convention of :func:`~tolomeo.mapmaking.gls_map`. Defaults to ``-1``: all the
        cores.
    log_level : int
        Level of the messages: ``logging.DEBUG`` hides them, for a loop that has its own.
        Defaults to ``logging.INFO``.

    Returns
    -------
    :class:`Baselines`
        The offsets, their boundaries, the common mode and the convergence of the
        solver.

    Raises
    ------
    ValueError
        If ``inv_noise`` is not of the detectors of ``scan``, if ``baseline_length`` is
        not positive, if ``common_mode`` is True with a single detector, whose common
        mode would be its whole TOD, sky included, or if ``mask`` leaves fewer than 3
        pixels to fit the plane.
    """
    if common_mode and scan.tod.n_det == 1:
        raise ValueError(
            "The common mode needs more than one detector: with one it is the whole "
            "TOD. Use `common_mode=False`."
        )

    workers = _resolve_workers(workers)
    starts = baseline_starts(scan.tod, baseline_length)
    pixels, in_map, weights = _pointing_and_weights(scan, geometry, inv_noise, workers)
    n_pixels = geometry.n_pixels

    # the solver works only on the offsets that the data determine
    linked = _linked_baselines(pixels, in_map, starts, n_pixels)
    used = in_map & _expand(linked, starts)

    if common_mode:
        operator = CommonModeOperator(pixels, used, starts, weights, n_pixels, workers)
    else:
        operator = DestripingOperator(pixels, used, starts, weights, n_pixels)

    # b = F^T C_n^-1 Z y: the data without their binned map, weighted, per baseline
    b = operator.right_hand_side(scan.tod.signal)

    x = np.zeros_like(b)

    n_iter, residual = _conjugate_gradient(
        b, x, operator, residual_norm, tol, maxiter, log_level
    )
    n_offsets = (len(starts) - 1) * scan.tod.n_det
    amplitudes = x[:n_offsets].reshape(len(starts) - 1, scan.tod.n_det)
    common = None

    # what is not determined is fixed here: it changes the map by a plane at most
    if common_mode:
        common = x[n_offsets:]

        # a plane of the sky is the same as offsets and a common mode: the background of
        # the map goes to 0
        cleaned = scan.tod.signal - _expand(amplitudes, starts)
        cleaned -= common[:, None]
        image, den = _weighted_map(cleaned, pixels, used, weights, geometry)
        background = None
        if mask is not None:
            # a pixel is of the background if none of its samples is on the source
            on_source = used & ~mask.build(scan, geometry)
            background = _bin(pixels, on_source, n_pixels).reshape(image.shape) == 0
        plane = _fit_plane(image, den, background)
        plane_offsets, plane_common = _plane_as_baselines(plane, scan, geometry, starts)
        amplitudes += plane_offsets
        common += plane_common
        logger.log(
            log_level,
            "[DESTRIPER] Removed a plane: from one side of the map to the other it "
            f"changes by {plane[0, -1] - plane[0, 0]:.3g} along x and "
            f"{plane[-1, 0] - plane[0, 0]:.3g} along y ({scan.tod.unit})",
        )

    # the offsets left out of the solver: the mean of their samples goes to the level of
    # the map
    unlinked = (_sum_baselines(in_map, starts) > 0) & ~linked
    if unlinked.any():
        cleaned = scan.tod.signal - _expand(amplitudes, starts)
        if common is not None:
            cleaned -= common[:, None]
        image, _ = _weighted_map(cleaned, pixels, used, weights, geometry)
        level = np.nanmedian(image)
        for k, j in zip(*np.nonzero(unlinked), strict=True):
            rows = slice(starts[k], starts[k + 1])
            amplitudes[k, j] += cleaned[rows, j][in_map[rows, j]].mean() - level
        logger.log(
            log_level,
            f"[DESTRIPER] {unlinked.sum()} of {unlinked.size} offsets have no pixel in "
            "common with the rest of the map: their samples get its median level",
        )

    if common is None:
        amplitudes -= amplitudes.mean()
    else:
        # an offset common to all the detectors of a baseline is a common mode too
        shared = amplitudes.mean(axis=1, keepdims=True)
        amplitudes -= shared
        common += _expand(shared, starts)[:, 0]

    return Baselines(
        amplitudes=amplitudes,
        starts=starts,
        n_iter=n_iter,
        residual=residual,
        converged=bool(residual <= tol),
        common_mode=common,
        baseline_length=baseline_length,
        mask=mask,
    )


def _fit_plane(
    image: NDArray[np.float64],
    weights: NDArray[np.float64],
    background: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    r"""
    Plane :math:`c_0 + c_x x + c_y y` of a map, from the pixels without the source.

    The coefficients minimize :math:`\sum_p w_p (m_p - c_0 - c_x x_p - c_y y_p)^2`, with
    :math:`w_p` the weight map: the pixels of the edge, seen a few times, count less.

    Without ``background`` the source is found by its amplitude. The fit starts from all
    the pixels; those whose residual, times :math:`\sqrt{w_p}`, is farther than
    ``_PLANE_CLIP`` standard deviations from the median are left out, and the fit is
    repeated until they do not change. The standard deviation comes from the median
    absolute deviation, which the source hardly changes.

    Parameters
    ----------
    image : :class:`~numpy.ndarray` of float64
        The map, NaN in the pixels without samples. Shape ``(ny, nx)``.
    weights : :class:`~numpy.ndarray` of float64
        Weight map, 0 in the pixels without samples. Shape ``(ny, nx)``.
    background : :class:`~numpy.ndarray` of bool, optional
        True for the pixels without the source, the only ones used. Shape ``(ny, nx)``.
        Defaults to ``None``: found by their amplitude.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The plane in every pixel, also in those without samples. Shape ``(ny, nx)``.

    Raises
    ------
    ValueError
        If fewer than 3 pixels are left for the fit.
    """
    ny, nx = image.shape
    # from -1 to 1 over the map, so that the three columns have the same size
    y, x = np.meshgrid(np.linspace(-1, 1, ny), np.linspace(-1, 1, nx), indexing="ij")
    columns = np.stack([np.ones_like(image), x, y], axis=-1)  # (ny, nx, 3)
    root = np.sqrt(weights)

    seen = weights > 0
    used = seen if background is None else seen & background
    for _ in range(_PLANE_MAXITER):
        if used.sum() < 3:
            raise ValueError(
                f"Only {used.sum()} pixels to fit the plane of the map: it needs at "
                "least 3 outside the source. Use a smaller mask."
            )
        coefficients, *_ = np.linalg.lstsq(
            columns[used] * root[used, None], image[used] * root[used]
        )
        plane = columns @ coefficients
        if background is not None:
            break

        residual = np.where(seen, (image - plane) * root, np.nan)
        center = np.median(residual[used])
        sigma = median_abs_deviation(residual[used], scale="normal")
        # NaN is not <= : the pixels without samples stay out. A map without noise has
        # sigma = 0, and keeps the pixels on the plane
        kept = np.abs(residual - center) <= _PLANE_CLIP * sigma
        if np.array_equal(kept, used) or kept.sum() < 3:
            break
        used = kept

    return plane


def remove_baselines(scan: Scan, baselines: Baselines) -> Scan:
    r"""
    The scan without the correlated noise found by the destriper: :math:`y - F a`, the
    signal minus the offset of every baseline and, if any, the common mode.

    For the sample :math:`t` of detector :math:`j`, in the baseline :math:`k`,

    .. math::

        y'_{tj} = y_{tj} - a_{kj} - c_t.

    What is left is the sky plus the noise that is not in the model, as the :math:`1/f`
    of the single detector inside a baseline: the input of
    :func:`~tolomeo.mapmaking.gls_map`, which weights it by its spectrum.

    In the flagged samples the common mode is not measured, so the noise stays there and
    the signal jumps at their edges: fill them after this function, not before, with
    :meth:`Scan.patch <tolomeo.scan.Scan.patch>`.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        The scan given to :func:`destripe`. It is not changed.
    baselines : :class:`Baselines`
        The offsets, and the common mode if any, of :func:`destripe`.

    Returns
    -------
    :class:`~tolomeo.scan.Scan`
        A copy of ``scan`` with the new ``tod.signal``, in the same unit and of shape
        ``(n_samples, n_det)``. Everything else (flags, pointing, offsets) is the same.

    Raises
    ------
    ValueError
        If ``baselines`` is not of ``scan`` (another number of samples or of
        detectors).
    """
    if baselines.starts[-1] != scan.tod.n_samples:
        raise ValueError(
            f"The baselines end at sample {baselines.starts[-1]}, but the scan has "
            f"{scan.tod.n_samples}: they are not of this scan."
        )
    if baselines.amplitudes.shape[1] != scan.tod.n_det:
        raise ValueError(
            f"The baselines have {baselines.amplitudes.shape[1]} detectors, the scan "
            f"{scan.tod.n_det}: they are not of this scan."
        )

    cleaned = scan.tod.signal - _expand(baselines.amplitudes, baselines.starts)
    if baselines.common_mode is not None:
        cleaned -= baselines.common_mode[:, None]

    tod = scan.tod.model_copy(update={"signal": cleaned})
    new_scan = scan.model_copy(update={"tod": tod})

    return new_scan


def _destriped_error(
    scan: Scan,
    geometry: MapGeometry,
    baselines: Baselines,
    inv_noise: InverseNoise | None,
    noise: InverseNoise,
    n_sims: int,
    *,
    seed: int | None,
    workers: int,
) -> tuple[NDArray[np.float64], int]:
    r"""
    Error of every pixel of a destriped map, from ``n_sims`` maps of noise only.

    The destriper is linear: on :math:`P m + F a + n` the error of the map is what it
    makes of the noise :math:`n` alone. For every simulation :math:`i` a TOD of noise is
    drawn (:func:`~tolomeo.mapmaking._error._noise_tod`), destriped and mapped as the
    data. Then

    .. math::

        \sigma_p = \sqrt{\frac{1}{n_\mathrm{sims}} \sum_i x_{i,p}^2},

    with :math:`x_i` the map of the simulation. The mean is not subtracted: the maps of
    noise have mean zero. For the GLS map, :func:`~tolomeo.mapmaking._error._error_map`
    draws the right-hand side of the map instead of a TOD: here it cannot be done, because
    the weights of the destriper are those of white noise, and not the inverse of the
    spectra.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        The scan of the data: its pointing, flags and chunks are those of the
        simulations. It is not modified.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.
    baselines : :class:`Baselines`
        From :func:`destripe` on ``scan``: the simulations use its settings (common mode,
        length of the baselines and mask).
    inv_noise : :class:`~tolomeo.mapmaking.InverseNoise` or None
        The weights of the detectors, as for the data.
    noise : :class:`~tolomeo.mapmaking.InverseNoise`
        Noise model of the simulations, estimated on the destriped scan.
    n_sims : int
        Number of simulations.
    seed : int or None
        Seed of the random numbers. None gives different ones at every call.
    workers : int
        Number of threads, already resolved by ``_resolve_workers``.

    Returns
    -------
    error : :class:`~numpy.ndarray` of float64
        :math:`\sigma_p`, in the unit of the map, NaN in the pixels never observed.
        Shape ``(ny, nx)``.
    n_failed : int
        Number of simulations that did not converge.

    Warns
    -----
    RuntimeWarning
        If some simulations did not converge.
    """
    rng = np.random.default_rng(seed)
    squares = []
    n_failed = 0  # simulations that did not converge

    for i in range(n_sims):
        _log_progress(logger, "Simulation", i, n_sims)
        signal = _noise_tod(noise, scan.tod.chunks, rng, workers)
        tod = scan.tod.model_copy(update={"signal": signal})
        simulated = scan.model_copy(update={"tod": tod})

        # as the data: the offsets and the common mode are fitted again
        found = destripe(
            simulated,
            geometry,
            inv_noise,
            common_mode=baselines.common_mode is not None,
            baseline_length=baselines.baseline_length,
            mask=baselines.mask,
            workers=workers,
            log_level=logging.DEBUG,  # the progress is that of the simulations
        )
        x = destriped_map(simulated, geometry, found, inv_noise, workers=workers).image

        n_failed += not found.converged
        squares.append(x**2)
    _log_progress(logger, "Simulation", n_sims, n_sims)

    if n_failed > 0:
        _warn(
            f"{n_failed} of the {n_sims} simulations of the error map did not "
            "converge: the errors can be wrong.",
            RuntimeWarning,
        )

    sigma_pixel = np.sqrt(np.sum(squares, axis=0) / n_sims)
    return sigma_pixel, n_failed


def destriped_map(
    scan: Scan,
    geometry: MapGeometry,
    baselines: Baselines,
    inv_noise: InverseNoise | None = None,
    *,
    min_hits_frac: float | None = None,
    error_sims: int | None = None,
    seed: int | None = 1,
    workers: int | None = -1,
) -> MapResult:
    r"""
    Map of a scan without the offsets of its baselines and its common mode: the binned
    map of :math:`y - F a`, weighted by :math:`C_n^{-1}` (Keihänen et al. 2010, eq. 10).

    With the common mode the background of the map is at 0: :func:`destripe` leaves no
    plane.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        The scan given to :func:`destripe`.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid; the map has shape ``(ny, nx)``. It may be finer than the one of
        :func:`destripe`.
    baselines : :class:`Baselines`
        The offsets, and the common mode if any, of :func:`destripe`.
    inv_noise : :class:`~tolomeo.mapmaking.InverseNoise`, optional
        The noise model given to :func:`destripe`, for the weights of the detectors.
        Defaults to ``None``: the same weight for every detector.
    min_hits_frac : float, optional
        Use only the samples that fall in the pixels with at least ``min_hits_frac`` times
        the hits of the most observed pixel, as in :func:`~tolomeo.mapmaking.gls_map`: the
        others stay empty (hits 0). At the edge of the map few detectors, in one subscan,
        see a pixel: what an offset does not remove from their TOD stays in it. Between 0
        (included) and 1 (excluded). None means every pixel. Defaults to ``None``.
    error_sims : int, optional
        Number of simulations of the noise, at least 2, for the ``error`` of every pixel:
        each one costs as much as another :func:`destripe`. The noise is the one of the
        detectors, with the spectra of the scan without ``baselines``. The offsets and
        the common mode are fitted again in every simulation, on ``geometry``, so their
        error is in the map too. The noise is independent between the detectors: the
        atmosphere that is not a common mode and the errors of the gains are not in it,
        and the error is a lower limit when they matter, most on the large scales.
        Compare it with half the difference of the maps of two halves of the detectors.
        Defaults to ``None``: no error map.
    seed : int or None, optional
        Seed of the simulations. None draws a new one at every call. The one used is in
        ``noise_sims.seed`` of the result. Defaults to ``1``.
    workers : int or None, optional
        Threads of the pointing and of the simulations, with the convention of
        :func:`~tolomeo.mapmaking.gls_map`. Defaults to ``-1``: all the cores.

    Returns
    -------
    :class:`~tolomeo.mapmaking.MapResult`
        The map, with the hits, the weight map, ``n_iter`` and ``residual`` of
        ``baselines`` and the metadata of the scan (unit, frequency, gain, source,
        MJD), as from :func:`~tolomeo.mapmaking.gls_map`. With ``error_sims``, also
        ``error``.

    Raises
    ------
    ValueError
        If ``baselines`` is not of ``scan`` (another number of samples or of
        detectors), if ``min_hits_frac`` is not in [0, 1), or if ``error_sims`` is less
        than 2.
    """
    if min_hits_frac is not None and not 0.0 <= min_hits_frac < 1.0:
        raise ValueError(f"`min_hits_frac` must be in [0, 1), got {min_hits_frac}.")
    if error_sims is not None and error_sims < 2:
        raise ValueError(f"`error_sims` must be at least 2, got {error_sims}.")

    destriped = remove_baselines(scan, baselines)
    cleaned = destriped.tod.signal

    workers = _resolve_workers(workers)

    pixels, used, weights = _pointing_and_weights(scan, geometry, inv_noise, workers)

    hits = _bin(pixels, used, geometry.n_pixels).astype(np.int64)

    # pixels with too few hits: their samples are not used, and the pixels stay empty
    if min_hits_frac is not None:
        keep = hits >= min_hits_frac * hits.max()
        n_pix_drop = int(((hits > 0) & ~keep).sum())
        n_samp_drop = int(hits[~keep].sum())
        # pixels is 0 where used is False, so keep[pixels] is always a valid index
        used &= keep[pixels]
        logger.info(
            f"[POINTING] min_hits_frac = {min_hits_frac}: {n_samp_drop} samples in "
            f"{n_pix_drop} pixels with fewer than {min_hits_frac * hits.max():.0f} hits "
            "are not used"
        )
        hits[~keep] = 0

    image, den = _weighted_map(cleaned, pixels, used, weights, geometry)

    error, noise_sims = None, None
    if error_sims is not None:
        logger.info(f"[DESTRIPER] Error map from {error_sims} simulations of the noise")
        seed = _resolve_seed(seed)
        # the spectra of the detectors, now without the atmosphere
        noise = estimate_inverse_noise(
            destriped, mask=baselines.mask, geometry=geometry, workers=workers
        )
        error, n_failed = _destriped_error(
            scan,
            geometry,
            baselines,
            inv_noise,
            noise,
            error_sims,
            seed=seed,
            workers=workers,
        )
        error[den == 0] = np.nan  # the simulations have all the pixels
        noise_sims = NoiseSims(n_sims=error_sims, n_failed=n_failed, seed=seed)

    el = np.rad2deg(scan.pointing.el)
    mean_el = np.nanmean(el[used.any(axis=1)])

    return MapResult(
        image=image,
        hits=hits.reshape(image.shape),
        weights=den,
        error=error,
        geometry=geometry,
        unit=scan.tod.unit,
        temperature_type=scan.tod.temperature_type,
        frequency=scan.tod.frequency,
        gain=scan.tod.gain,
        solver=SolverInfo(
            name="cg",
            n_iter=baselines.n_iter,
            residual=baselines.residual,
            converged=baselines.converged,
        ),
        noise_sims=noise_sims,
        fill_seeds=FillSeeds(patch=scan.tod.patch_seeds),
        observation=Observation(
            source_name=scan.pointing.source_name,
            mjd=float(np.nanmin(scan.tod.time)),
            mean_elevation=float(mean_el),
        ),
    )
