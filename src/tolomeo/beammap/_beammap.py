from enum import IntFlag
from typing import Self

import numpy as np
from astropy.time import Time
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator

from .._lib.units import _ARCSEC_PER_RAD

__all__ = ["BeamMap", "ChannelFlag"]

# arcsec: channels fitted closer than this form a group, see ChannelFlag.DUPLICATE
# and ChannelFlag.FREQ_COLLISION
_DUPLICATE_RADIUS = 1.0


class ChannelFlag(IntFlag):
    """
    Reasons why a channel of a beammap is flagged.

    The flag of a channel is the sum of its reasons, so that one number holds all
    of them: 0 for a good channel, 10 for ``LOW_SNR | AT_EDGE``. Whether a channel
    has a given reason is tested with ``flags & reason``, nonzero if it has it
    (for example ``flags & ChannelFlag.LOW_SNR``); iterating over the class gives
    the reasons one by one.

    Attributes
    ----------
    FIT_FAILED : int
        1: the Gaussian fit did not converge, or its covariance could not be
        estimated. The channel has no position.
    LOW_SNR : int
        2: the fitted amplitude over its error is below the threshold, the
        ``snr_threshold`` of the :class:`BeamMap`.
    DUPLICATE : int
        4: another channel is less than 1 arcsec away, and their maps share a
        single peak: two tones on the same resonance. One channel of such a group
        is kept, the reference channel if it is in the group, otherwise the one
        with the highest signal-to-noise ratio among those whose own map has a
        single peak; the others have this flag. Their position is right.
    AT_EDGE : int
        8: the centre of the fit is closer than ``fit_radius`` to the edge of the
        maps, where its cutout is cut.
    UNKNOWN : int
        16: flagged in a file that does not say why: in the older MISTRAL files the
        flag is only 0 or 1.
    FREQ_COLLISION : int
        32: another channel is less than 1 arcsec away, and their maps share more
        than one peak: resonances close in frequency, so that every tone reads more
        than one resonator. The fit follows the brightest peak, not necessarily the
        detector, and every channel of the group has this flag.
    """

    FIT_FAILED = 1
    LOW_SNR = 2
    DUPLICATE = 4
    AT_EDGE = 8
    UNKNOWN = 16
    FREQ_COLLISION = 32


class BeamMap(BaseModel):
    r"""
    Positions of the channels on the focal plane, and their flags.

    One entry per channel, in the same order in every array. The offsets are those
    of a beammap file, which :func:`~tolomeo.io.read_scan` reads: the position of
    every channel relative to a reference channel, fixed in the horizontal frame
    (on the plane of the projection: about :math:`\Delta\mathrm{az}\cos\mathrm{el}`
    and :math:`\Delta\mathrm{el}`). What a file may not say (the errors, the
    reference channel, the threshold of the signal-to-noise ratio, the source and
    the time of the scan) is None.

    Attributes
    ----------
    channel_ids : :class:`~numpy.ndarray` of int
        Id of every channel, the number in the name of its column ``chp_XXX`` in
        the FITS files. Every id appears once. Shape ``(n_det,)``.
    flags : :class:`~numpy.ndarray` of int
        0 for a good channel, otherwise the sum of the reasons why it is flagged,
        the :class:`ChannelFlag`: ``flags & reason`` is nonzero for the channels
        flagged for that reason. It is the column 6 of a beammap file.
        Shape ``(n_det,)``.
    lat, lon : :class:`~numpy.ndarray` of float
        Offsets of every channel in elevation and in azimuth, in radians, relative
        to the reference channel. NaN for a channel whose fit failed.
        Shape ``(n_det,)``.
    lat_error, lon_error : :class:`~numpy.ndarray` of float or None
        Errors of the offsets from the fit of every channel, in radians (the error
        of the reference channel is not included); NaN for a channel whose fit
        failed. None if not known: the old files have the Tcal in those columns.
        Shape ``(n_det,)``. Defaults to ``None``.
    ref_channel : int or None
        Channel whose offsets are zero, the reference of all the others.
        Defaults to ``None``.
    ref_lat, ref_lon : float or None
        Offsets of ``ref_channel`` from the boresight, in radians, subtracted from
        all the channels. Defaults to ``None``.
    snr_threshold : float or None
        Signal-to-noise ratio below which a channel is flagged
        :attr:`ChannelFlag.LOW_SNR`. Defaults to ``None``.
    source_name : str or None
        Name of the source of the scan, as in the FITS headers. Defaults to ``None``.
    time_range : tuple of float or None
        Start and end of the scan, in MJD (UTC). Defaults to ``None``.

    Raises
    ------
    ValueError
        If an array does not have the shape of ``channel_ids``, or an id appears
        twice.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    channel_ids: NDArray[np.integer]
    flags: NDArray[np.integer]  # 0 good, otherwise the sum of its ChannelFlag
    lat: NDArray[np.floating]
    lon: NDArray[np.floating]
    lat_error: NDArray[np.floating] | None = None
    lon_error: NDArray[np.floating] | None = None
    ref_channel: int | None = None
    ref_lat: float | None = None
    ref_lon: float | None = None
    snr_threshold: float | None = None
    source_name: str | None = None
    time_range: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        """One entry per channel in every array, and every id once."""
        shape = self.channel_ids.shape
        for name in ("flags", "lat", "lon", "lat_error", "lon_error"):
            value = getattr(self, name)
            if value is not None and value.shape != shape:
                raise ValueError(
                    f"`{name}` has shape {value.shape}, `channel_ids` {shape}."
                )

        if np.unique(self.channel_ids).size != self.channel_ids.size:
            raise ValueError("duplicate detector ids in the beammap.")

        return self

    def __str__(self) -> str:
        """
        Summary of the beammap, one line per fact.

        The source and the time of the scan, when they are known; the number of
        channels and of the good ones; for every reason of :class:`ChannelFlag` that
        some channel has, the number of channels flagged for it; the median error of
        the offsets of the good channels, in arcsec, when the errors are known; the
        reference channel, or that there is none or it is not known (the offsets are
        then from the boresight, or from an unknown channel of an old file). A
        channel can have more than one reason,
        so the counts of the reasons can add up to more than the flagged channels.
        """
        lines = []
        if self.source_name is not None:
            lines.append(f"Source: {self.source_name}")
        if self.time_range is not None:
            times = Time(self.time_range, format="mjd", scale="utc", precision=0)
            lines.append(f"Observed (UTC): {times[0].isot} - {times[1].isot}")

        good = self.flags == 0
        n_good = int(np.count_nonzero(good))
        lines.append(f"Channels: {good.size}, of which {n_good} good")

        # one line per reason that some channel has, in the order of ChannelFlag, with
        # the names and the counts in columns
        if n_good < good.size:
            lines.append(
                f"Flagged: {good.size - n_good} (a channel can have more than one "
                "reason)"
            )
            name_width = max(len(reason.name) for reason in ChannelFlag)
            count_width = len(str(good.size))
            for reason in ChannelFlag:
                count = int(np.count_nonzero(self.flags & reason))
                if count == 0:
                    continue
                line = f"  {reason.name:<{name_width}}  {count:>{count_width}}"
                if reason is ChannelFlag.LOW_SNR and self.snr_threshold is not None:
                    line += f" (SNR < {self.snr_threshold:g})"
                lines.append(line)

        # the old files have no errors, and with no good channel there is no median
        if self.lon_error is not None and self.lat_error is not None and n_good:
            lon = np.median(self.lon_error[good]) * _ARCSEC_PER_RAD
            lat = np.median(self.lat_error[good]) * _ARCSEC_PER_RAD
            lines.append(
                f'Median error of the offsets (good channels): lon {lon:.2f}", '
                f'lat {lat:.2f}"'
            )
        if self.ref_channel is not None:
            lines.append(f"Reference channel: {self.ref_channel}")
        else:
            lines.append("Reference channel: none, or not known")

        return "\n".join(lines)

    def info(self) -> None:
        """Print the summary of the beammap, the same text as ``str(beammap)``."""
        print(self)
