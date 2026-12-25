r"""
Gaussian noise with a given power spectrum: free realizations, and constrained ones that
fill the gaps of a TOD.

A free realization of stationary noise with ``n`` samples is drawn in Fourier space:
white noise, times the square root of the variance per frequency
:math:`S_k = (f_s/2)\,P(f_k)` of a one-sided PSD :math:`P` (:func:`rfft_variances`,
:func:`draw_noise`). A constrained realization keeps the good samples of a TOD and
fills its gaps with noise consistent with them and with the spectrum
(:func:`fill_gaps`, the method of Hoffman & Ribak 1991); :func:`fill_column` does it with
the spectrum of the column itself.

The covariance of the noise is taken as circulant, diagonal in Fourier space with
eigenvalues :math:`S_k`: the TOD is treated as periodic, so its two ends are
correlated as if they were adjacent.

References
----------
Hoffman, Y. & Ribak, E. 1991, ApJ, 380, L5.
Stompor, R. et al. 2002, Phys. Rev. D, 65, 022003.
"""

from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft, next_fast_len, rfft
from scipy.stats import median_abs_deviation

from .._lib.messages import _warn
from .spectra import _FLOOR_FACTOR, _auto_nperseg, _welch_on_runs


def rfft_variances(
    freqs: NDArray[np.float64],
    psd: NDArray[np.float64],
    n_samples: int,
    sample_rate: float,
) -> NDArray[np.float64]:
    r"""
    Variance per frequency of a TOD of ``n_samples`` samples with a one-sided PSD.

    The PSD estimated at ``freqs`` (for example by :func:`scipy.signal.welch`) is
    interpolated in log-log on the frequencies of ``np.fft.rfft`` of the TOD,
    :math:`f_k = k f_s / n`, and multiplied by :math:`f_s/2`. Below the lowest
    positive frequency of ``freqs`` it keeps its first positive value, and bin 0 gets
    the value of bin 1, since :math:`\log f` does not exist at :math:`f = 0`.

    Parameters
    ----------
    freqs : :class:`~numpy.ndarray` of float64
        Frequencies of the estimate, in Hz, increasing. Shape ``(n_freqs,)``.
    psd : :class:`~numpy.ndarray` of float64
        One-sided PSD at ``freqs``, in units squared per Hz, positive.
        Shape ``(n_freqs,)``.
    n_samples : int
        Length of the TOD to draw or to fill.
    sample_rate : float
        Sampling frequency, in Hz.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        :math:`S_k`, in units squared: for white noise of rms :math:`\sigma`, every
        :math:`S_k` is :math:`\sigma^2`. Shape ``(n_samples // 2 + 1,)``.
    """
    # log-log interpolation, so bin 0 of both is left out: np.interp keeps the first
    # value below freqs[1] and the last one above freqs[-1]
    fk = np.fft.rfftfreq(n_samples, 1 / sample_rate)
    pfk = np.interp(np.log(fk[1:]), np.log(freqs[1:]), np.log(psd[1:]))

    # bin 0 gets the value of bin 1
    pfk = np.insert(pfk, 0, pfk[0])
    return sample_rate * np.exp(pfk) / 2


def draw_noise(
    variances: NDArray[np.float64],
    n_samples: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    r"""
    Free realization of stationary Gaussian noise with variances ``variances``.

    ``n_samples`` white samples :math:`w_j \sim \mathcal{N}(0, 1)`, their ``rfft``
    multiplied by :math:`\sqrt{S_k}`, and the ``irfft`` of length ``n_samples``. With a
    constant :math:`S_k = S` the result is white noise of rms :math:`\sqrt{S}`.

    Parameters
    ----------
    variances : :class:`~numpy.ndarray` of float64
        :math:`S_k`, from :func:`rfft_variances`. Shape ``(n_samples // 2 + 1,)``.
    n_samples : int
        Length of the realization.
    rng : :class:`~numpy.random.Generator`
        Source of the random numbers.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The realization. Shape ``(n_samples,)``.
    """
    # the FFTs run on one thread: the callers already work on the detectors in parallel
    wk = rng.standard_normal(n_samples)
    Wk = rfft(wk) * np.sqrt(variances)
    return irfft(Wk, n=n_samples)


def fill_gaps(
    tod: NDArray[np.float64],
    good: NDArray[np.bool_],
    variances: NDArray[np.float64],
    rng: np.random.Generator,
    *,
    tol: float = 1e-5,
    maxiter: int | None = None,
) -> NDArray[np.float64]:
    r"""
    Constrained realization: ``tod`` on the good samples, consistent noise in the gaps.

    With :math:`\tilde{\mathbf{n}}` a free realization (:func:`draw_noise`) and
    :math:`Q = C^{-1}` the inverse covariance, applied with :func:`_apply_precision`:

    1. :math:`\boldsymbol{\delta}` is :math:`\mathbf{d} - \tilde{\mathbf{n}}` on the
       good samples and 0 in the gaps;
    2. :math:`Q_{gg}\,\mathbf{y} = -(Q\boldsymbol{\delta})_g` is solved with the
       conjugate gradient on the gaps only (:math:`Q_{gg}` is symmetric positive
       definite);
    3. the result is :math:`\mathbf{d}` on the good samples and
       :math:`\tilde{\mathbf{n}} + \mathbf{y}` in the gaps.

    Parameters
    ----------
    tod : :class:`~numpy.ndarray` of float64
        TOD of one detector, with its mean removed; the values in the gaps are not
        used. Shape ``(n_samples,)``.
    good : :class:`~numpy.ndarray` of bool
        True for the samples kept as they are. Shape ``(n_samples,)``.
    variances : :class:`~numpy.ndarray` of float64
        :math:`S_k` of the noise, from :func:`rfft_variances` with the same
        ``n_samples``; all positive. Shape ``(n_samples // 2 + 1,)``.
    rng : :class:`~numpy.random.Generator`
        Source of the random numbers of :math:`\tilde{\mathbf{n}}`.
    tol : float, optional
        Relative residual at which the conjugate gradient stops. Defaults to ``1e-5``.
    maxiter : int, optional
        Maximum iterations of the conjugate gradient. Defaults to ``None``: ten times
        the number of samples in the gaps, as :func:`scipy.sparse.linalg.cg`.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The filled TOD, a new array (``tod`` is not modified). Shape ``(n_samples,)``.

    Warns
    -----
    RuntimeWarning
        If the conjugate gradient does not reach ``tol`` in ``maxiter`` iterations.
    """
    gaps = ~good
    n_samples = len(tod)
    if not gaps.any():
        return tod.copy()

    noise = draw_noise(variances, n_samples, rng)

    # the mismatch between the data and the free realization, zero in the gaps: then the
    # gap entries of Q delta are Q_go delta_o, and b = -Q_go delta_o
    delta = tod - noise
    delta[gaps] = 0
    qv = _apply_precision(delta, variances)
    b = -qv[gaps]

    def gap_precision(y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Q_gg y: ``y`` in the gaps of a vector of zeros, Q, and the gaps again."""
        v = np.zeros(n_samples)
        v[gaps] = y
        return _apply_precision(v, variances)[gaps]

    y = _conjugate_gradient(gap_precision, b, tol, maxiter)

    out = tod.copy()
    out[gaps] = noise[gaps] + y
    return out


def fill_column(
    column: NDArray[np.float64],
    known: NDArray[np.bool_],
    good: NDArray[np.bool_],
    time: NDArray[np.float64],
    sample_rate: float,
    rng: np.random.Generator,
) -> NDArray[np.float64] | None:
    """
    Fill the holes of one detector with noise that has its own spectrum.

    The spectrum is estimated with Welch's method on the runs of ``good`` samples only,
    with blocks chosen on those same runs, and it has a floor (``_FLOOR_FACTOR`` times
    its median) so that every variance is positive. The holes are then drawn as a
    constrained realization (:func:`fill_gaps`): they join the known samples on both
    sides, and they contain noise, not only a smooth curve.

    ``known`` and ``good`` are two different things. ``known`` says which samples are
    kept as they are; ``good`` which ones enter the spectrum. For a hole in time next
    to a source, the samples on the source are known but not good.

    Parameters
    ----------
    column : :class:`~numpy.ndarray` of float64
        TOD of one detector, in one chunk. The values in the holes are not used.
        Shape ``(n_samples,)``.
    known : :class:`~numpy.ndarray` of bool
        True for the samples kept as they are, False in the holes; at least one True.
        Shape ``(n_samples,)``.
    good : :class:`~numpy.ndarray` of bool
        True for the samples used for the spectrum: known, and without source.
        Shape ``(n_samples,)``.
    time : :class:`~numpy.ndarray` of float64
        Time of every sample, in MJD. Shape ``(n_samples,)``.
    sample_rate : float
        Sampling frequency, in Hz.
    rng : :class:`~numpy.random.Generator`
        Source of the random numbers.

    Returns
    -------
    :class:`~numpy.ndarray` of float64 or None
        The filled column, a new array: the known samples are identical to those of
        ``column``. None if there is no spectrum, because no run of good samples is as
        long as a block: the caller chooses what to do.

    Notes
    -----
    The runs end at the samples that are not good, not at the jumps in time: a block
    can cross a jump of a TOD that is not patched.
    """
    if known.all():
        return column.copy()
    if not good.any():
        return None

    nperseg = _auto_nperseg(time, good, sample_rate)
    freqs, psd = _welch_on_runs(column, good, sample_rate, nperseg)
    if not np.isfinite(psd).all():
        return None

    psd = np.maximum(psd, np.median(psd, axis=0) * _FLOOR_FACTOR)
    return _constrained_fill(column, known, freqs, psd, sample_rate, rng)


def linear_fill(
    column: NDArray[np.float64],
    good: NDArray[np.bool_],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """
    Fill the holes of one detector with a straight line plus white noise.

    In every hole, the line joins the good samples on its two sides, and the white noise
    has the standard deviation of the noise of the good samples. It needs no spectrum,
    so it works where :func:`fill_column` cannot.

    Parameters
    ----------
    column : :class:`~numpy.ndarray` of float64
        TOD of one detector, in one chunk. The values in the holes are not used.
        Shape ``(n_samples,)``.
    good : :class:`~numpy.ndarray` of bool
        True for the samples kept as they are, False in the holes; at least one True.
        Shape ``(n_samples,)``.
    rng : :class:`~numpy.random.Generator`
        Source of the random numbers.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The filled column, a new array: the good samples are identical to those of
        ``column``. Shape ``(n_samples,)``.
    """
    t = np.arange(len(column))
    fill = np.interp(t[~good], t[good], column[good])
    sigma = np.diff(column[good]) / np.sqrt(2)

    out = column.copy()
    out[~good] = fill + median_abs_deviation(
        sigma, scale="normal"
    ) * rng.standard_normal(fill.size)
    return out


def fill_source(
    column: NDArray[np.float64],
    good: NDArray[np.bool_],
    time: NDArray[np.float64],
    sample_rate: float,
    source_fill: Literal["constrained", "linear"],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """
    Replace the samples of one detector that a spectrum must not see, as the source.

    ``source_fill`` chooses how: ``"constrained"`` is :func:`fill_column`, with ``good``
    both as the known samples and as those of the spectrum; ``"linear"`` is
    :func:`linear_fill`. When :func:`fill_column` has no spectrum (it returns None),
    :func:`linear_fill` takes its place, with a warning.

    Parameters
    ----------
    column : :class:`~numpy.ndarray` of float64
        TOD of one detector, in one chunk. Shape ``(n_samples,)``.
    good : :class:`~numpy.ndarray` of bool
        True for the samples kept as they are, False for the ones to replace; at least
        one True. Shape ``(n_samples,)``.
    time : :class:`~numpy.ndarray` of float64
        Time of every sample, in MJD. Shape ``(n_samples,)``.
    sample_rate : float
        Sampling frequency, in Hz.
    source_fill : {"constrained", "linear"}
        A constrained realization of the noise, or a straight line plus white noise.
    rng : :class:`~numpy.random.Generator`
        Source of the random numbers.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The filled column, a new array: the good samples are identical to those of
        ``column``. Shape ``(n_samples,)``.

    Warns
    -----
    RuntimeWarning
        With ``source_fill="constrained"``, if there is no spectrum and the samples are
        replaced with :func:`linear_fill`.
    """
    if source_fill == "linear":
        return linear_fill(column, good, rng)
    else:
        fill = fill_column(column, good, good, time, sample_rate, rng)
        if fill is None:
            _warn(
                "No run of good samples is as long as a Welch block, so there is no "
                "spectrum for the constrained realization: the source is replaced with "
                "a straight line plus white noise.",
                RuntimeWarning,
            )
            return linear_fill(column, good, rng)
        else:
            return fill


def _constrained_fill(
    column: NDArray[np.float64],
    known: NDArray[np.bool_],
    freqs: NDArray[np.float64],
    psd: NDArray[np.float64],
    sample_rate: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """
    ``column`` with its holes (``known`` False) drawn as a constrained realization.

    ``psd`` at ``freqs`` is the one-sided spectrum of the detector, from
    :func:`~tolomeo._signal.spectra._welch_on_runs`. :func:`fill_gaps` keeps the known samples and draws
    the others.
    """
    # the FFTs of fill_gaps are fast only for lengths with small prime factors: the
    # column is padded to the next such length with samples that are gaps too (drawn
    # and then dropped), which also keep the two ends of the column apart in the
    # circulant covariance
    n = len(column)
    pad = next_fast_len(n, real=True) - n
    padded = np.concatenate((column, np.zeros(pad)))
    good = np.concatenate((known, np.zeros(pad, dtype=bool)))

    # fill_gaps wants a TOD with zero mean
    mean = column[known].mean()
    variances = rfft_variances(freqs, psd, n + pad, sample_rate)
    filled = fill_gaps(padded - mean, good, variances, rng)[:n]

    # only the holes are written: adding the mean back to the whole column would move
    # the known samples by a rounding error
    out = column.copy()
    out[~known] = filled[~known] + mean
    return out


def _conjugate_gradient(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    b: NDArray[np.float64],
    tol: float,
    maxiter: int | None,
) -> NDArray[np.float64]:
    r"""
    Solve :math:`A\mathbf{y} = \mathbf{b}` for a symmetric positive definite
    :math:`A`, given only as ``matvec``, the product with a vector.

    The plain conjugate gradient, as :func:`scipy.sparse.linalg.cg`, from
    :math:`\mathbf{y} = 0`, and stopped when
    :math:`\|\mathbf{r}\| \le` ``tol`` :math:`\|\mathbf{b}\|`. It is written
    out because the dot products of SciPy go through BLAS, whose own threads compete
    with the threads of the callers (:meth:`~tolomeo.scan.Scan.patch` fills the
    detectors in parallel); the sums of numpy here stay on the calling thread. With
    ``maxiter`` None, ten times the size of ``b``, as SciPy. A ``RuntimeWarning`` if
    ``tol`` is not reached: then ``y`` is the last iterate. A ``ValueError`` as soon
    as the residual is not finite (NaN or inf in ``b`` or in the operator, as a
    spectrum with no Welch block): the iterations could never stop on it.
    """
    maxiter = 10 * b.size if maxiter is None else maxiter
    stop = tol**2 * (b * b).sum()

    y = np.zeros_like(b)
    r = b.copy()  # the residual b - A y, with y = 0
    p = r.copy()  # the search direction
    rr = (r * r).sum()
    for _ in range(maxiter):
        if not np.isfinite(rr):
            raise ValueError(
                "The conjugate gradient of the gap filling has a residual that is not "
                "finite: the TOD or the spectrum of the fill has NaN or inf."
            )
        if rr <= stop:
            break
        ap = matvec(p)
        alpha = rr / (p * ap).sum()
        y += alpha * p
        r -= alpha * ap
        rr_new = (r * r).sum()
        p = r + (rr_new / rr) * p
        rr = rr_new

    if rr > stop:
        _warn(
            f"The conjugate gradient of the gap filling did not reach rtol = {tol} in "
            f"{maxiter} iterations: the gaps are filled with its last iterate.",
            RuntimeWarning,
        )
    return y


def _apply_precision(
    v: NDArray[np.float64], variances: NDArray[np.float64]
) -> NDArray[np.float64]:
    r"""
    :math:`Q\mathbf{v}` with :math:`Q = C^{-1}`: ``irfft(rfft(v) / variances)``.

    Parameters
    ----------
    v : :class:`~numpy.ndarray` of float64
        A vector of the length of the TOD. Shape ``(n_samples,)``.
    variances : :class:`~numpy.ndarray` of float64
        :math:`S_k`, the eigenvalues of :math:`C`. Shape ``(n_samples // 2 + 1,)``.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        Shape ``(n_samples,)``.
    """
    return irfft(rfft(v) / variances, n=len(v))
