from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator

from .._lib.units import _SECONDS_PER_DAY
from .._typing import TemperatureType
from ..instrument import Bandpass

# mapmaking imports scan: here the destriper is only an annotation
if TYPE_CHECKING:
    from ..mapmaking import DestriperInfo

__all__ = ["TimeOrderedData"]

# a jump in time longer than this many sampling steps is a gap
_JUMP_FACTOR = 1.5


class TimeOrderedData(BaseModel):
    """
    Time-ordered data (TOD) of all the detectors of one observation.

    Attributes
    ----------
    signal : :class:`~numpy.ndarray` of float64
        One row per time sample, one column per detector, in ``unit``.
        Shape ``(n_samples, n_det)``.
    time : :class:`~numpy.ndarray` of float64
        Time of every sample, modified Julian date (days). Shape ``(n_samples,)``.
    flags : :class:`~numpy.ndarray` of bool
        True for a good sample, the same for all the detectors. Shape ``(n_samples,)``.
    segments : :class:`~numpy.ndarray` of int64
        First row of every subscan, followed by ``n_samples``: subscan ``k`` is
        ``signal[segments[k]:segments[k + 1]]``. Shape ``(n_subscans + 1,)``.
    chunks : :class:`~numpy.ndarray` of int64, optional
        First row of every chunk, followed by ``n_samples``: chunk ``k`` is
        ``signal[chunks[k]:chunks[k + 1]]``, made of whole subscans. A chunk is a part
        of the TOD with its own noise, independent of the others, as one directory of
        the ``tods`` of :func:`~tolomeo.io.read_scan`: nothing is filled across
        its boundaries. Shape ``(n_chunks + 1,)``. Defaults to ``[0, n_samples]``:
        the whole TOD is one chunk.
    unit : str, optional
        Unit of ``signal``, as a FITS unit string: ``"rad"`` for the raw TOD of
        MISTRAL, the phase shift of the KIDs, and ``"K"`` after
        :func:`~tolomeo.calibration.antenna_temperature`. For another instrument give the unit
        of its signal, or None if it is not known. Defaults to ``"rad"``.
    temperature_type : {"antenna", "brightness", "cmb"} or None, optional
        Temperature scale of ``signal`` when ``unit`` is a temperature: ``"antenna"``,
        :math:`T_A^*` (from :func:`~tolomeo.calibration.antenna_temperature`);
        ``"brightness"``, the Rayleigh-Jeans brightness temperature of a source that
        fills the beam; ``"cmb"``, the thermodynamic temperature of the CMB. None
        when ``unit`` is not a temperature. Defaults to ``None``.
    frequency : float or :class:`~tolomeo.instrument.Bandpass`, optional
        Frequency of the observation, in GHz, or the band of the instrument: not the
        sampling rate (:attr:`sample_rate`). The maps of the TOD take it, for their
        conversion to a brightness temperature
        (:meth:`MapResult.to <tolomeo.mapmaking.MapResult.to>`). Defaults to ``None``: not
        known.
    """

    # numpy arrays are not pydantic types: they are only checked with isinstance
    model_config = ConfigDict(arbitrary_types_allowed=True)

    signal: NDArray[np.float64]  # shape (n_samples, n_det)
    time: NDArray[np.float64]  # shape (n_samples,)
    flags: NDArray[np.bool_]  # shape (n_samples,)
    segments: NDArray[np.int64]
    chunks: NDArray[np.int64] | None = None  # None: one chunk, see _one_chunk
    unit: str | None = "rad"
    temperature_type: TemperatureType | None = None
    frequency: float | Bandpass | None = None  # in GHz

    # what was done to the signal, for the functions of the package. Pydantic does not take
    # them in the constructor nor in the update of model_copy, which keeps them: they are
    # set on the copy
    # True for a sample written by Scan.patch: it is flagged, but the noise spectra use it
    # (see spectrum_flags). Shape (n_samples,), None if there is none
    _patched: NDArray[np.bool_] | None = None
    # seed of the noise of every Scan.patch done, in order, for the maps of the TOD
    _patch_seeds: tuple[int, ...] = ()
    # the destriper whose offsets remove_baselines removed, for the maps of the TOD
    _destriper: DestriperInfo | None = None
    # band, in Hz, left by the filters of process_tod, for estimate_inverse_noise
    _passband: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _one_chunk(self) -> TimeOrderedData:
        """Without ``chunks`` the whole TOD is one chunk: ``[0, n_samples]``."""
        if self.chunks is None:
            self.chunks = np.array([0, self.n_samples], dtype=np.int64)
        return self

    def select(
        self, mask: NDArray[np.bool_]
    ) -> TimeOrderedData:  # mask has shape (n_samples,)
        """
        Keep only the samples where ``mask`` is True.

        Parameters
        ----------
        mask : :class:`~numpy.ndarray` of bool
            True for the samples to keep. Shape ``(n_samples,)``.

        Returns
        -------
        :class:`~tolomeo.scan.TimeOrderedData`
            A new object with ``n_samples = mask.sum()``; ``segments`` and ``chunks``
            are moved to the positions of the kept samples. The arrays are copies.

        Raises
        ------
        TypeError
            If ``mask`` is not boolean.
        ValueError
            If ``mask`` does not have shape ``(n_samples,)``.
        """
        if mask.dtype != bool:
            raise TypeError(f"`mask` must be boolean, got dtype {mask.dtype}.")
        if mask.shape != (self.n_samples,):
            raise ValueError(
                f"`mask` must have shape ({self.n_samples},), got {mask.shape}."
            )

        # for every original row i, the number of kept rows before it: a boundary at
        # row i (of a subscan or of a chunk) moves to new_index[i]
        new_index = np.concatenate(([0], np.cumsum(mask)))
        selected = self.model_copy(
            update={
                "signal": self.signal[mask, :],
                "time": self.time[mask],
                "flags": self.flags[mask],
                "segments": new_index[self.segments],
                "chunks": new_index[self.chunks],
            }
        )
        if self._patched is not None:
            selected._patched = self._patched[mask]
        return selected

    @property
    def sample_rate(self) -> float:
        """
        Sampling frequency in Hz: the number of regular time steps over the time they
        span.

        A regular step is positive and shorter than ``_JUMP_FACTOR`` times the median
        one: the gaps between subscans, the samples missing inside a subscan and the
        boundaries of the chunks are left out. Unlike the median, this mean is not
        limited by the resolution of ``time`` (a MJD in float64 resolves about 0.6
        microseconds), because the steps of a stretch add up to its last time minus its
        first.
        """
        dt = np.diff(self.time * _SECONDS_PER_DAY, axis=0)  # time is a MJD, in days
        regular = (dt > 0) & (dt < _JUMP_FACTOR * np.median(dt))
        return regular.sum() / dt[regular].sum()

    @property
    def spectrum_flags(self) -> NDArray[np.bool_]:
        """
        True for the samples that the noise spectra can use: the good ones and those
        filled by :meth:`Scan.patch <tolomeo.scan.Scan.patch>`.

        ``flags`` says which samples enter a map. A filled sample is flagged there,
        but its signal is synthetic noise with no sky, so the spectra use it.
        Shape ``(n_samples,)``.
        """
        if self._patched is None:
            return self.flags
        return self.flags | self._patched

    @property
    def n_samples(self) -> int:
        """Number of time samples: the rows of ``signal``."""
        return self.signal.shape[0]

    @property
    def n_det(self) -> int:
        """Number of detectors: the columns of ``signal``."""
        return self.signal.shape[1]
