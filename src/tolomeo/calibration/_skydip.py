from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict

from .._lib.messages import _warn

__all__ = ["Responsivity", "SkyDip", "skydip_responsivity"]


class SkyDip(NamedTuple):
    """
    Valid samples of one skydip FITS file.

    ``el`` and ``signal`` have the same number of rows, and ``signal`` one column per
    entry of ``channel_ids``.
    """

    el: NDArray[np.float64]  # (n_samples,), radians
    signal: NDArray[np.float64]  # (n_samples, n_det), raw units
    channel_ids: NDArray[np.int64]  # (n_det,), ids of the columns of signal, sorted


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
    skydips: SkyDip | Sequence[SkyDip],
    *,
    T_atm: float | ArrayLike,
    tau_atm: float | ArrayLike,
) -> Responsivity:
    """
    Responsivity of every detector from skydips.

    In each skydip the signal of a detector is fitted with a straight line against the
    temperature of the sky, ``T_sky = T_atm * (1 - exp(-tau_atm * airmass))`` with
    ``airmass = 1 / sin(el)``. The responsivity is the slope, and the result is its
    median over the skydips.

    Parameters
    ----------
    skydips : :class:`~tolomeo.calibration.SkyDip` or sequence of them
        From :func:`~tolomeo.io.read_skydip`, or one of them alone. They must have the
        same ``channel_ids``: the median is taken detector by detector.
    T_atm : float or array_like
        Physical temperature of the atmosphere during the skydips, in kelvin: the
        temperature of the sky at infinite airmass. One value for all the skydips, or
        one per skydip, in the order of ``skydips``.
    tau_atm : float or array_like
        Zenith opacity of the atmosphere during the skydips, one value or one per
        skydip, as ``T_atm``. It is not the opacity during the scan of the source, which
        changes during a night: that one is the ``tau_atm`` of
        :func:`~tolomeo.calibration.antenna_temperature`.

    Returns
    -------
    :class:`Responsivity`
        The ids of the skydips and the median of the slopes, in signal units per
        kelvin; it can be negative.

    Raises
    ------
    ValueError
        If the skydips do not have the same ``channel_ids``, if ``T_atm`` or
        ``tau_atm`` has neither one value nor one per skydip, or if no skydip can be
        used. A skydip is skipped, with a warning that gives its
        position in ``skydips``, if its ``T_sky`` does not change.
    """
    # a SkyDip is a tuple: without this its fields would be taken for skydips
    if isinstance(skydips, SkyDip):
        skydips = [skydips]
    if not skydips:
        raise ValueError("No skydip given.")

    T_atm = _one_per_skydip(T_atm, len(skydips), "T_atm")
    tau_atm = _one_per_skydip(tau_atm, len(skydips), "tau_atm")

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
        T_sky = T_atm[k] * (1 - np.exp(-tau_atm[k] * airmass))  # shape (n_samples,)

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


def _one_per_skydip(
    value: float | ArrayLike, n_skydips: int, name: str
) -> NDArray[np.float64]:
    """
    ``value`` as an array of one number per skydip, shape ``(n_skydips,)``.

    A single number is repeated. ``name`` is the argument in the message of the
    ``ValueError`` for another number of values.
    """
    values = np.atleast_1d(np.asarray(value, dtype=np.float64))

    if values.shape == (1,):
        values = np.repeat(values, n_skydips)
    if values.shape != (n_skydips,):
        raise ValueError(
            f"`{name}` has {values.size} values, but there are {n_skydips} skydips: "
            "give one value, or one per skydip. `read_skydip` skips the truncated "
            "files, with a warning that names them."
        )
    return values
