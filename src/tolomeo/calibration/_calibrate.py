from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .._lib.units import _is_temperature

# tod imports calibration (the gain): here Scan is only an annotation
if TYPE_CHECKING:
    from ..tod import Scan

__all__ = ["antenna_temperature"]


def antenna_temperature(
    scan: Scan,
    responsivity: NDArray[np.float64],
    *,
    tau_atm: float | None = None,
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
    scan : :class:`~tolomeo.tod.Scan`
        Data to convert. It is not modified.
    responsivity : :class:`~numpy.ndarray`
        For example from :func:`~tolomeo.calibration.skydip_responsivity`, in the
        order of ``scan.channel_ids``: for MISTRAL in rad/K. Shape ``(n_det,)``.
    tau_atm : float, optional
        If given, the signal is also divided by ``exp(-tau_atm * airmass)``, the
        transmission of the atmosphere at the elevation of each sample, so that the
        result is the temperature of the source above the atmosphere. A sample whose
        elevation is not valid (not finite or not positive) is only divided by the
        responsivity.

    Returns
    -------
    :class:`~tolomeo.tod.Scan`
        A new scan, with the signal in kelvin. A negative responsivity flips the sign.

    Raises
    ------
    ValueError
        If the TOD is already in a temperature unit (converted twice), if
        ``responsivity`` does not have one value per detector, or if one of them is
        zero or not finite.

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

    n_det = scan.tod.n_det
    responsivity = np.asarray(responsivity, dtype=np.float64)

    if responsivity.shape != (n_det,):
        raise ValueError(
            f"`responsivity` has shape {responsivity.shape}, expected ({n_det},)."
        )

    invalid = ~np.isfinite(responsivity) | (responsivity == 0)
    if invalid.any():
        ids = [scan.channel_ids[i] for i in np.flatnonzero(invalid)]
        raise ValueError(
            f"{invalid.sum()} of {n_det} detectors have a zero or non-finite "
            f"responsivity (ids: {ids[:10]}{'...' if len(ids) > 10 else ''})."
        )

    signal = scan.tod.signal / responsivity[None, :]

    if tau_atm is not None:
        signal /= _transmission(scan.pointing.el, tau_atm)[:, None]

    tod = scan.tod.model_copy(
        update={"signal": signal, "unit": "K", "temperature_type": "antenna"}
    )
    return scan.model_copy(update={"tod": tod})


def _transmission(el: NDArray[np.float64], tau_atm: float) -> NDArray[np.float64]:
    """
    Transmission of the atmosphere at every sample, ``exp(-tau_atm / sin(el))``.

    Where the elevation is not valid (not finite, or not positive) it is 1: there is
    nothing to correct. ``el`` is in radians. Shape ``(n_samples,)``.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        transmission = np.exp(-tau_atm / np.sin(el))
    return np.where((el > 0) & (transmission > 0), transmission, 1.0)
