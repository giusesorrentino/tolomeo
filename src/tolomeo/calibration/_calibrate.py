from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._lib.units import _is_temperature
from ._skydip import Responsivity

# tod imports calibration (the gain): here Scan is only an annotation
if TYPE_CHECKING:
    from ..scan import Scan

__all__ = ["antenna_temperature"]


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
