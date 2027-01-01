from itertools import pairwise

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from ...masks import RadiusMask
from ...scan import Scan, TimeOrderedData
from .._results import DestriperInfo

__all__ = ["Baselines", "remove_baselines"]


class Baselines(BaseModel):
    r"""
    Correlated noise found by the destriper: the offsets, one per baseline and per
    detector, and the common modes, one value per sample and per mode.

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
        Common modes :math:`c_{tq}` at every sample: detector :math:`j` sees
        :math:`\sum_q c_{tq} G_{jq}`, in the unit of the TOD, with :math:`G` the
        ``coefficients``. The first one is the same for all the detectors, in the unit
        of the TOD; the offsets of every baseline then have zero mean over the
        detectors. The others have no unit: it is in their coefficients. Shape
        ``(n_samples, n_modes)``. Defaults to ``None``: a model without common mode.
    coefficients : :class:`~numpy.ndarray` of float64, optional
        :math:`G_{jq}`, how much every detector sees every common mode. The first column
        is 1, without unit; the others are in the unit of the TOD. Shape
        ``(n_det, n_modes)``. Defaults to ``None``: a model without common mode.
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
    common_mode: NDArray[np.float64] | None = None  # shape (n_samples, n_modes)
    coefficients: NDArray[np.float64] | None = None  # shape (n_det, n_modes)
    baseline_length: float | None = None  # s
    mask: RadiusMask | None = None


def _baseline_starts(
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
        Boundaries of the baselines (:func:`_baseline_starts`). Shape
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
        Boundaries of the baselines (:func:`_baseline_starts`). Shape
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
        Boundaries of the baselines (:func:`_baseline_starts`). Shape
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


def remove_baselines(scan: Scan, baselines: Baselines) -> Scan:
    r"""
    The scan without the correlated noise found by the destriper: :math:`y - F a`, the
    signal minus the offset of every baseline and, if any, the common modes.

    For the sample :math:`t` of detector :math:`j`, in the baseline :math:`k`,

    .. math::

        y'_{tj} = y_{tj} - a_{kj} - \sum_q c_{tq}\, G_{jq},

    with :math:`G` the ``coefficients`` of ``baselines``.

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
        Its maps say how ``baselines`` were found, in
        :attr:`MapResult.destriper <tolomeo.mapmaking.MapResult.destriper>`.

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
        cleaned -= baselines.common_mode @ baselines.coefficients.T

    modes = baselines.common_mode
    tod = scan.tod.model_copy(update={"signal": cleaned})
    tod._destriper = DestriperInfo(
        n_modes=0 if modes is None else modes.shape[1],
        n_iter=baselines.n_iter,
        residual=baselines.residual,
        converged=baselines.converged,
        baseline_length=baselines.baseline_length,
    )
    new_scan = scan.model_copy(update={"tod": tod})

    return new_scan
