from __future__ import annotations

import logging
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._lib.units import _is_temperature
from ._skydip import Responsivity

# tod imports calibration (the gain): here Scan is only an annotation
if TYPE_CHECKING:
    from ..map import MapGeometry
    from ..masks import RadiusMask
    from ..scan import Scan

__all__ = ["antenna_temperature", "equalize_gains"]

logger = logging.getLogger(__name__)


def antenna_temperature(
    scan: Scan,
    responsivity: Responsivity,
    *,
    tau_atm: ArrayLike | None = None,
) -> Scan:
    r"""
    Antenna temperature of a scan: its signal divided by the responsivity of every
    detector.

    The TOD must be cleaned first (:func:`~tolomeo.processing.process_tod`) and
    converted after. With the responsivity of
    :func:`~tolomeo.calibration.skydip_responsivity` the result is on the
    :math:`T_A^*` scale (see Notes).

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        Data to convert. It is not modified.
    responsivity : :class:`~tolomeo.calibration.Responsivity`
        For example from :func:`~tolomeo.calibration.skydip_responsivity`: for MISTRAL
        in rad/K. The value of each detector of the scan is taken by its id; the
        detectors of ``responsivity`` that the scan does not have are ignored.
    tau_atm : float or array_like, optional
        Zenith opacity of the atmosphere during the scan, not the one of the skydips:
        the opacity changes during a night. For a long scan, a value that represents
        it, as the mean or the median of the measurements taken during it. A single
        value is used for every sample; a sequence gives one value per chunk of
        ``scan.tod.chunks``, that is one per directory of the ``tods`` of
        :func:`~tolomeo.io.read_scan`, in their order, so that every scan has its own
        opacity. If given, the signal is also divided by ``exp(-tau_atm * airmass)``,
        the transmission of the atmosphere at the elevation of each sample, so that
        the result is the temperature of the source above the atmosphere. A sample
        whose elevation is not valid (not finite or not positive) is only divided by
        the responsivity. Defaults to ``None``: no correction.

    Returns
    -------
    :class:`~tolomeo.scan.Scan`
        A new scan, with the signal in kelvin. A negative responsivity flips the sign.

    Raises
    ------
    ValueError
        If the TOD is already in a temperature unit (converted twice), if a detector
        of the scan has no value in ``responsivity`` (the message gives their ids), if
        the value of a detector of the scan is zero or not finite, or if ``tau_atm``
        is a sequence whose length is not the number of chunks of the scan.

    Notes
    -----
    A skydip fits the signal of a detector against the temperature of the sky,
    :math:`T_\mathrm{sky}`. If a fraction :math:`F_\mathrm{eff}` of the beam (the
    forward efficiency, ohmic losses included) sees the sky and the rest sees warm
    surroundings at :math:`T_\mathrm{gnd}`, the same at every elevation, the signal is

    .. math::

        s = R \left[F_\mathrm{eff}\,T_\mathrm{sky}
            + (1 - F_\mathrm{eff})\,T_\mathrm{gnd}\right] + c,

    with :math:`R` the response of the detector to the temperature it receives and
    :math:`c` an offset. The slope of the fit, the responsivity, is then
    :math:`R\,F_\mathrm{eff}`. A source gives
    :math:`s = R\,F_\mathrm{eff}\,e^{-\tau A}\,T_A^*`, with :math:`T_A^*` the
    antenna temperature corrected for the atmosphere, the ohmic losses and the rear
    spillover (Kutner & Ulich 1981, ApJ 250, 341), :math:`\tau` the zenith opacity
    and :math:`A` the airmass. Dividing by the responsivity gives
    :math:`e^{-\tau A}\,T_A^*`, and dividing also by the transmission
    (``tau_atm``) gives :math:`T_A^*`. If the surroundings seen by the beam change
    with the elevation, they enter the slope and bias the scale. A responsivity
    measured in another way gives the scale of that measurement.
    """
    if _is_temperature(scan.tod.unit):
        raise ValueError(
            f"The TOD is already in {scan.tod.unit!r}: it has been calibrated."
        )

    values, transmission = _response(scan, responsivity, tau_atm)

    signal = scan.tod.signal / values[None, :]
    if transmission is not None:
        signal /= transmission[:, None]

    tod = scan.tod.model_copy(
        update={"signal": signal, "unit": "K", "temperature_type": "antenna"}
    )
    return scan.model_copy(update={"tod": tod})


def equalize_gains(
    scan: Scan, geometry: MapGeometry, *, mask: RadiusMask | None = None
) -> Scan:
    r"""
    The scan with the same response to the atmosphere in all the detectors: its signal
    divided by the gain of every detector relative to their mean.

    After :func:`antenna_temperature` the detectors can still differ, by the errors of
    their responsivities. The first common mode of
    :func:`~tolomeo.mapmaking.destripe` is the same for all of them: with the gain
    :math:`\alpha_j` and the atmosphere :math:`c_t`, it leaves
    :math:`(\alpha_j - 1)\,c_t` in the map. With an atmosphere that changes by 1 K in a
    subscan, an error of 5% is 50 mK.

    The gain of the detector :math:`j` is the slope of its signal :math:`y_{tj}` against
    the mean of the detectors :math:`c_t`, both without the mean of every subscan:

    .. math::

        \alpha_j = \frac{\sum_t c_t\,y_{tj}}{\sum_t c_t^2}, \qquad
        c_t = \frac{1}{n_\mathrm{det}} \sum_j y_{tj}.

    It is a least squares fit, as the one of the GAI model of SCUBA-2 (Chapin et al. 2013,
    MNRAS 430, 2545, section 3.2.1). The mean of the gains is 1: the scale in kelvin of
    the array does not change.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        Calibrated scan, not cleaned: the atmosphere must still be in the signal. It is
        not modified.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Geometry of the map, used only to build ``mask``.
    mask : :class:`~tolomeo.masks.RadiusMask`, optional
        Where the source is: its signal would enter the gains. A sample is used only if
        all the detectors are out of the mask, because the common mode is the mean of all
        of them: a mask as large as the scan leaves none. Defaults to ``None``: all the
        good samples.

    Returns
    -------
    :class:`~tolomeo.scan.Scan`
        A new scan, with the signal in the same unit.

    Raises
    ------
    ValueError
        If no subscan has at least two good samples with all the detectors out of
        ``mask``.
    """
    tod = scan.tod
    good = tod.flags & np.isfinite(scan.pointing.ra)
    if mask is not None:
        good &= mask.build(scan, geometry).all(axis=1)

    numerator, denominator = np.zeros(tod.n_det), 0.0
    for start, stop in pairwise(tod.segments):
        y = tod.signal[start:stop][good[start:stop]]
        if len(y) < 2:
            continue
        y = y - y.mean(axis=0)
        common = y.mean(axis=1)
        numerator += common @ y
        denominator += common @ common

    if denominator == 0:
        raise ValueError(
            "The gains of the detectors cannot be measured: no subscan has two good "
            "samples with all the detectors out of the mask. Use a smaller mask."
        )
    gains = numerator / denominator

    low, high = np.percentile(gains, [5, 95])
    logger.info(
        f"[CALIBRATION] Gains on the atmosphere: 5-95% from {low:.3f} to {high:.3f}, "
        f"from {good.mean():.0%} of the samples"
    )

    equalized = tod.model_copy(update={"signal": tod.signal / gains})
    return scan.model_copy(update={"tod": equalized})


def _response(
    scan: Scan, responsivity: Responsivity, tau_atm: ArrayLike | None
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """
    Signal that 1 K above the atmosphere gives, as two factors: one per detector and one
    per sample.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        The scan, for its detectors, its chunks and its elevation.
    responsivity : :class:`~tolomeo.calibration.Responsivity`
        Responsivity of the detectors, taken by their id.
    tau_atm : float, array_like or None
        Zenith opacity, one or one per chunk, as in :func:`antenna_temperature`.

    Returns
    -------
    values : :class:`~numpy.ndarray` of float64
        Responsivity of the detectors, in the order of the scan. Shape ``(n_det,)``.
    transmission : :class:`~numpy.ndarray` of float64 or None
        Transmission of the atmosphere (:func:`_transmission`), shape ``(n_samples,)``.
        None without ``tau_atm``.

    Raises
    ------
    ValueError
        If a detector of the scan has no value in ``responsivity``, or a value that is
        zero or not finite, or if ``tau_atm`` has not one value per chunk.
    """
    # the position of every id in the responsivity, whose order can differ
    positions = {
        channel_id: k for k, channel_id in enumerate(responsivity.channel_ids.tolist())
    }

    missing = [
        channel_id for channel_id in scan.channel_ids if channel_id not in positions
    ]
    if missing:
        raise ValueError(
            f"{len(missing)} detectors of the scan have no responsivity (ids: "
            f"{missing}): the skydips do not have them."
        )

    n_det = scan.tod.n_det
    values = responsivity.values[
        [positions[channel_id] for channel_id in scan.channel_ids]
    ]

    invalid = ~np.isfinite(values) | (values == 0)
    if invalid.any():
        ids = [scan.channel_ids[i] for i in np.flatnonzero(invalid)]
        raise ValueError(
            f"{invalid.sum()} of {n_det} detectors have a zero or non-finite "
            f"responsivity (ids: {ids[:10]}{'...' if len(ids) > 10 else ''})."
        )

    if tau_atm is None:
        return values, None

    tau_atm = np.asarray(tau_atm, dtype=float)
    if tau_atm.ndim == 1:
        chunk_lengths = np.diff(scan.tod.chunks)
        n_chunks = len(chunk_lengths)
        if len(tau_atm) != n_chunks:
            raise ValueError(
                f"`tau_atm` has {len(tau_atm)} values, but the scan has "
                f"{n_chunks} chunks (one per directory of `tods`): give one "
                "value, or one per chunk."
            )
        tau_atm = np.repeat(tau_atm, chunk_lengths)

    return values, _transmission(scan.pointing.el, tau_atm)


def _transmission(
    el: NDArray[np.float64], tau_atm: float | NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    Transmission of the atmosphere at every sample, ``exp(-tau_atm / sin(el))``.

    ``tau_atm`` is one opacity for all the samples, or one per sample (shape
    ``(n_samples,)``).
    Where the elevation is not valid (not finite, or not positive) it is 1: there is
    nothing to correct. ``el`` is in radians. Shape ``(n_samples,)``.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        transmission = np.exp(-tau_atm / np.sin(el))
    return np.where((el > 0) & (transmission > 0), transmission, 1.0)
