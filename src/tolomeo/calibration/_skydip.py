from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from .._lib.messages import _warn

# io imports calibration (the gain): here SkyDip is only an annotation
if TYPE_CHECKING:
    from ..io._skydip import SkyDip

__all__ = ["Responsivity", "skydip_responsivity"]


class Responsivity(BaseModel):
    """
    Responsivity of every detector, with the ids of the detectors.

    The ids travel with the values, so that
    :func:`~tolomeo.calibration.antenna_temperature` takes the value of each detector
    of a scan by its id, whatever the order and the detectors of the calibration.

    Attributes
    ----------
    channel_ids : :class:`~numpy.ndarray` of int64
        Ids of the detectors, each once. Shape ``(n_det,)``.
    values : :class:`~numpy.ndarray` of float64
        Responsivity of each detector, in signal units per kelvin (for MISTRAL in
        rad/K); it can be negative. Shape ``(n_det,)``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    channel_ids: NDArray[np.int64]
    values: NDArray[np.float64]

    def model_post_init(self, context: Any, /) -> None:
        """Check that the two arrays are 1-D, of the same length, with unique ids."""
        if self.channel_ids.ndim != 1 or self.values.shape != self.channel_ids.shape:
            raise ValueError(
                "`channel_ids` and `values` must be 1-D and of the same length, got "
                f"shapes {self.channel_ids.shape} and {self.values.shape}."
            )
        ids, counts = np.unique(self.channel_ids, return_counts=True)
        if (counts > 1).any():
            raise ValueError(
                f"`channel_ids` has ids more than once: {ids[counts > 1].tolist()}."
            )


def skydip_responsivity(
    skydips: Sequence[SkyDip],
    *,
    T_atm: float,
    tau_atm: float,
) -> Responsivity:
    """
    Responsivity of every detector from skydips.

    In each skydip the signal of a detector is fitted with a straight line against the
    temperature of the sky, ``T_sky = T_atm * (1 - exp(-tau_atm * airmass))`` with
    ``airmass = 1 / sin(el)``. The responsivity is the slope, and the result is its
    median over the skydips.

    Parameters
    ----------
    skydips : sequence of :class:`~tolomeo.io.SkyDip`
        From :func:`~tolomeo.io.read_skydip`. They must have the same
        ``channel_ids``: the median is taken detector by detector.
    T_atm : float
        Physical temperature of the atmosphere during the skydips, in kelvin: the
        temperature of the sky at infinite airmass.
    tau_atm : float
        Zenith opacity of the atmosphere during the skydips. It is not the opacity
        during the scan of the source, which changes during a night: that one is the
        ``tau_atm`` of :func:`~tolomeo.calibration.antenna_temperature`.

    Returns
    -------
    :class:`Responsivity`
        The ids of the skydips and the median of the slopes, in signal units per
        kelvin; it can be negative.

    Raises
    ------
    ValueError
        If the skydips do not have the same ``channel_ids``, or if no skydip can be
        used. A skydip is skipped, with a warning that gives its
        position in ``skydips``, if its ``T_sky`` does not change.
    """
    if not skydips:
        raise ValueError("No skydip given.")

    # the median is taken detector by detector: the skydips need the same detectors
    channel_ids = skydips[0].channel_ids
    others = [skydip.channel_ids for skydip in skydips[1:]]
    if not all(np.array_equal(channel_ids, other) for other in others):
        raise ValueError(
            "The skydips do not have the same `channel_ids`: use the files of one "
            "session."
        )

    slopes = []
    skipped = []

    for k, skydip in enumerate(skydips):
        airmass = 1 / np.sin(skydip.el)
        T_sky = T_atm * (1 - np.exp(-tau_atm * airmass))  # shape (n_samples,)

        # the elevation does not change: there is no line to fit
        if np.ptp(T_sky) < 1e-6:
            skipped.append(k)
            continue

        # slope of the line of every detector at once, shape (n_det,)
        slopes.append(np.polyfit(T_sky, skydip.signal, 1)[0])

    if skipped:
        _warn(
            f"{len(skipped)} of {len(skydips)} skydips skipped (positions {skipped}): "
            "their T_sky does not change.",
            RuntimeWarning,
        )

    if not slopes:
        raise ValueError(f"No usable skydip among the {len(skydips)} given.")

    # (n_skydips, n_det) -> (n_det,)
    values = np.median(slopes, axis=0)
    return Responsivity(channel_ids=channel_ids, values=values)
