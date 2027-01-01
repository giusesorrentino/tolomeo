"""
The noise filter ``N^-1`` on blocks of samples: a product in the frequency domain.

It works on time series only, one per row, and it knows nothing about maps: the map maker
applies it to the detectors, and the fit of a source on the TOD to the derivatives of its
model. The blocks are those of ``blocks.py``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft, rfft

from .blocks import BlockLayout


class InverseNoiseFilter:
    """
    ``N^-1`` as an operator on blocks.

    A block holds ``nperseg`` samples of every detector, shape ``(n_det, nperseg)``;
    the same length is used by the Welch estimate of the spectra:

    1. real FFT of every detector -> ``n_freqs = nperseg // 2 + 1`` complex bins;
    2. multiplication of every detector's spectrum by its own inverse spectrum;
    3. inverse real FFT back to ``nperseg`` samples per detector.

    With cross-spectra step 2 would mix the detectors: for every column ``i`` (the pair
    ``(f, r)``) and every frequency ``k``,
    ``out[f, k] += spectrum[r, k] * inv_noiseps[k, i]`` and, if ``f != r``,
    ``out[r, k] += spectrum[f, k] * inv_noiseps[k, i]``.
    """

    def __init__(
        self,
        layout: BlockLayout,
        weights: NDArray[np.float64],
    ) -> None:
        """
        Keep the block layout and the weights.

        Parameters
        ----------
        layout : :class:`~tolomeo._signal.blocks.BlockLayout`
            Sizes of the TOD and of the blocks.
        weights : :class:`~numpy.ndarray` of float64
            Inverse noise spectrum of every detector (see :meth:`from_inv_noiseps`).
            Shape ``(n_det, n_freqs)``.
        """
        self.layout = layout
        self.weights = weights  # (n_det, n_freqs)

    @classmethod
    def from_inv_noiseps(
        cls,
        inv_noiseps: NDArray[np.float64],
        det_pairs: NDArray[np.integer],
        layout: BlockLayout,
    ) -> InverseNoiseFilter:
        """
        Build the filter from the arrays that ``gls_map`` passes to the kernel.

        ``inv_noiseps`` is ``(n_freqs, n_cols)`` and ``det_pairs`` is
        ``(n_cols, 2)``; only auto spectra are supported.
        """
        n_det = layout.n_det
        n_freqs = inv_noiseps.shape[0]
        weights = np.empty((n_det, n_freqs))
        n_seen = np.zeros(n_det, dtype=int)  # how many columns claim each detector

        # every column of inv_noiseps is the spectrum of the pair (f, r) = det_pairs[i]
        for i, (f, r) in enumerate(det_pairs):
            if f != r:
                raise NotImplementedError(
                    f"column {i} is a cross spectrum (detectors {f} and {r}): "
                    "only auto spectra (j, j) are supported"
                )
            if f >= n_det:
                raise ValueError(
                    f"column {i} refers to detector {f}, but n_det = {n_det}"
                )
            weights[f] = inv_noiseps[:, i]
            n_seen[f] += 1

        # np.empty left the rows uninitialised: every detector must have been written
        # once, otherwise a row would hold garbage (missing) or the last column wins
        # (repeated)
        if not np.all(n_seen == 1):
            missing = np.flatnonzero(n_seen == 0).tolist()
            repeated = np.flatnonzero(n_seen > 1).tolist()
            raise ValueError(
                f"Every detector needs exactly one auto spectrum: "
                f"missing = {missing}, repeated = {repeated}"
            )

        return cls(
            layout=layout,
            weights=weights,
        )

    def filter_block(self, time_buf: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Apply ``N^-1`` to one block, shape ``(n_det, block_len)`` -> same shape.

        Steps: ``scipy.fft.rfft`` along the time axis, multiplication by the weights,
        ``scipy.fft.irfft(..., n=block_len)``.

        * **Normalisation.** ``scipy.fft.irfft`` already divides by ``n``, so the
          weights are used as they are. With all the weights equal to 1 the filter
          returns its input.
        * **The input buffer is overwritten** (``overwrite_x=True``, to save memory):
          give a buffer that you own and do not use it afterwards.
        * **One FFT worker.** The parallelism is across blocks (threads in
          ``_filter_and_bin``, in ``mapmaking/_gls/_operators.py``); if every FFT also
          asked for all the cores, the threads would compete for them.
        """
        n_det, block_len = self.layout.n_det, self.layout.block_len
        if time_buf.shape != (n_det, block_len):
            raise ValueError(
                f"`time_buf` must have shape (n_det, block_len) = ({n_det}, {block_len}), "
                f"got {time_buf.shape}."
            )

        # spectrum of every detector: (n_det, block_len) -> (n_det, n_freqs), complex
        freq_buf = rfft(time_buf, axis=-1, workers=1, overwrite_x=True)

        # multiply each detector's spectrum by its own weights
        freq_buf *= self.weights

        # back to time: (n_det, n_freqs) -> (n_det, block_len). The length is given
        # explicitly, so that it never depends on how irfft guesses it from n_freqs
        return irfft(
            freq_buf, n=time_buf.shape[1], axis=-1, workers=1, overwrite_x=True
        )
