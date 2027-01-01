from __future__ import annotations

import astropy.units as u
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator

from .._lib.units import (
    _SECONDS_PER_DAY,
    _conversion_factor,
    _target_temperature_type,
)
from .._typing import TemperatureType
from ..calibration._gain import AntennaGain, _resolve_frequency, _resolve_gain
from ..instrument import Bandpass

__all__ = ["DestriperInfo", "TimeOrderedData"]

# a jump in time longer than this many sampling steps is a gap
_JUMP_FACTOR = 1.5


class DestriperInfo(BaseModel):
    """
    The destriper whose offsets and common modes were removed from a TOD, and how it
    ended: the ``DESTRIPE`` and ``DS...`` keywords of the ``"MAPMAKING"`` extension of the
    FITS file of its maps.

    Attributes
    ----------
    n_modes : int
        Number of common modes; 0 without them.
    n_iter : int
        Iterations done by its solver.
    residual : float
        Final relative residual of its solver.
    converged : bool
        True if its solver reached the tolerance.
    baseline_length : float, optional
        Length of a baseline, in seconds. Defaults to ``None``: one baseline per subscan.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_modes: int
    n_iter: int
    residual: float
    converged: bool
    baseline_length: float | None = None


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
    patched : :class:`~numpy.ndarray` of bool, optional
        True for a sample whose signal is synthetic, written by
        :meth:`Scan.patch <tolomeo.scan.Scan.patch>`, the same for all the detectors.
        A patched sample is flagged, so that the map leaves it out, but the noise
        spectra use it (see :attr:`spectrum_flags`). Shape ``(n_samples,)``.
        Defaults to ``None``: no sample is patched.
    patch_seeds : tuple of int
        Seed of the noise of every :meth:`Scan.patch <tolomeo.scan.Scan.patch>` done, in
        order: with it the same samples can be written again. Defaults to an empty one.
    destriper : :class:`~tolomeo.scan.DestriperInfo`, optional
        The destriper whose offsets :func:`~tolomeo.mapmaking.remove_baselines` removed
        from ``signal``: every map of the TOD keeps it. Defaults to ``None``: none
        removed.
    passband : 2-tuple of float, optional
        Band, in Hz, left by the frequency filters already applied to ``signal`` by
        :func:`~tolomeo.processing.process_tod`: the intersection of their bands.
        :func:`~tolomeo.mapmaking.estimate_inverse_noise` uses it for the
        marginalization. Defaults to ``None``: no filter applied yet.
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
        sampling rate (:attr:`sample_rate`). The brightness temperature needs it (see
        :meth:`to`, which takes the one of the gain when it is not known). Defaults to
        ``None``: not known.
    gain : :class:`~tolomeo.calibration.AntennaGain`, optional
        Antenna gain of the last conversion between a temperature and ``Jy/beam`` by
        :meth:`to`, with its errors and its calibrator. Defaults to ``None``: no such
        conversion.
    """

    # numpy arrays are not pydantic types: they are only checked with isinstance
    model_config = ConfigDict(arbitrary_types_allowed=True)

    signal: NDArray[np.float64]  # shape (n_samples, n_det)
    time: NDArray[np.float64]  # shape (n_samples,)
    flags: NDArray[np.bool_]  # shape (n_samples,)
    segments: NDArray[np.int64]
    chunks: NDArray[np.int64] | None = None  # None: one chunk, see _one_chunk
    patched: NDArray[np.bool_] | None = None  # shape (n_samples,)
    patch_seeds: tuple[int, ...] = ()
    destriper: DestriperInfo | None = None
    passband: tuple[float, float] | None = None
    unit: str | None = "rad"
    temperature_type: TemperatureType | None = None
    frequency: float | Bandpass | None = None  # in GHz
    gain: AntennaGain | None = None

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
        return self.model_copy(
            update={
                "signal": self.signal[mask, :],
                "time": self.time[mask],
                "flags": self.flags[mask],
                "segments": new_index[self.segments],
                "chunks": new_index[self.chunks],
                "patched": None if self.patched is None else self.patched[mask],
            }
        )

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
        True for the samples that the noise spectra can use: the good and the patched.

        ``flags`` says which samples enter a map. A patched sample is flagged there,
        but its signal is synthetic noise with no sky, so the spectra use it.
        Shape ``(n_samples,)``.
        """
        if self.patched is None:
            return self.flags
        return self.flags | self.patched

    @property
    def n_samples(self) -> int:
        """Number of time samples: the rows of ``signal``."""
        return self.signal.shape[0]

    @property
    def n_det(self) -> int:
        """Number of detectors: the columns of ``signal``."""
        return self.signal.shape[1]

    def to(
        self,
        unit: str | u.UnitBase,
        *,
        gain: float | str | u.Quantity | AntennaGain | None = None,
        temperature_type: TemperatureType | None = None,
    ) -> TimeOrderedData:
        r"""
        The same TOD in another unit.

        ``signal`` is multiplied by the conversion factor, ``gain`` keeps the gain of
        the conversion and ``temperature_type`` the new temperature scale; the other
        fields do not change. Between a temperature and a flux density per beam
        (``"Jy/beam"``), or between two temperature scales, the conversion goes
        through ``Jy/beam``: :math:`S = T_A^* / G` for the antenna temperature, with
        :math:`G` the antenna ``gain`` in ``K/Jy``, and
        :math:`S = 2 k \nu^2 \Omega_B T_b / c^2` for the brightness temperature,
        with :math:`\Omega_B` the solid angle of the beam of the gain
        (``gain.beam.area``) and :math:`\nu` the
        ``frequency`` of the TOD or, when it is not known, of the gain, which the
        copy keeps (see :func:`~tolomeo._lib.units._conversion_factor`).
        A surface brightness (``Jy/sr``) is :math:`S / \Omega_B`; a TOD has no
        pixels, so no ``Jy/pixel``. Within one scale only the prefix changes, without
        the gain. A TOD in
        ``rad``, the phase of the KIDs, becomes a temperature with
        :func:`~tolomeo.calibration.antenna_temperature`, not with this method.

        Parameters
        ----------
        unit : str or :class:`~astropy.units.UnitBase`
            The new unit, for example ``"mK"``, ``"uK"`` or ``"mJy/beam"``. A string
            is read as a FITS unit string.
        gain : float, str, Quantity or AntennaGain, optional
            Antenna gain, :math:`T_A / S`, required when converting between a
            temperature and a flux density per beam. A number is in ``K/Jy``, a
            string or a :class:`~astropy.units.Quantity` is converted to ``K/Jy``. An
            :class:`~tolomeo.calibration.AntennaGain` (of
            :func:`~tolomeo.calibration.antenna_gain`, of a gain file or the ``gain``
            of other data) is used as it is, with its errors, its beam and its
            calibrator. The copy stores it in ``gain``. Defaults to ``None``: the gain
            already in ``gain``, if any.
        temperature_type : {"antenna", "brightness", "cmb"} or None, optional
            Temperature scale of the new unit, only when it is a temperature, in any
            case (``"CMB"`` is ``"cmb"``). None keeps the scale of the TOD, or gives
            ``"antenna"`` from a flux density.
            Defaults to ``None``.

        Returns
        -------
        :class:`~tolomeo.scan.TimeOrderedData`
            A copy with the new ``signal``, ``unit``, ``gain`` and
            ``temperature_type``; the unit is in the FITS syntax (``"Jy beam-1"`` for
            ``"Jy/beam"``).

        Raises
        ------
        ValueError
            If the unit of this TOD is not known (None), if ``unit`` is not a FITS
            unit, if the two units cannot be converted into each other (as ``rad``
            and ``K``), if ``temperature_type`` is given for a unit that is not a
            temperature, if the conversion goes through ``Jy/beam`` without a
            positive ``gain`` (and, for the brightness temperature, without its
            ``beam`` or a ``frequency``).

        Warns
        -----
        RuntimeWarning
            If this TOD already has a ``gain`` and ``gain`` has another value: it
            goes back to :math:`T_A^*` with the first and on with the second (see
            :func:`~tolomeo.calibration._gain._resolve_gain`). If the TOD and the
            gain have different frequencies: the TOD keeps its own.
        """
        before, after = _resolve_gain(self.gain, gain)
        frequency = _resolve_frequency(self.frequency, after)
        target_type = _target_temperature_type(
            unit, temperature_type, self.temperature_type
        )
        factor, unit = _conversion_factor(
            self.unit,
            unit,
            gain=before,
            target_gain=after,
            temperature_type=self.temperature_type,
            target_type=target_type,
            frequency=frequency,
        )

        return self.model_copy(
            update={
                "signal": factor * self.signal,
                "unit": unit,
                "gain": after,
                "frequency": frequency,
                "temperature_type": target_type,
            }
        )
