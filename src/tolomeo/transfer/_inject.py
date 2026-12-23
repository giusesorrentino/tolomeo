"""
A sky added to the TOD of a scan.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._lib.parallel import _resolve_workers
from ..calibration import Responsivity
from ..calibration._calibrate import _response
from ..map import MapGeometry
from ..mapmaking._pointing import _pointing_matrix
from ..scan import Scan

__all__ = ["add_sky"]


def add_sky(
    scan: Scan,
    sky: NDArray[np.float64],
    geometry: MapGeometry,
    responsivity: Responsivity | None = None,
    *,
    tau_atm: ArrayLike | None = None,
    workers: int | None = -1,
) -> Scan:
    r"""
    The scan as if ``sky`` were in the sky too.

    Sample :math:`t` of detector :math:`j` gets the value of the pixel :math:`p_j(t)`
    that it looks at, in the unit of the raw TOD:

    .. math::

        d'_{tj} = d_{tj} + R_j\, e^{-\tau / \sin\mathrm{el}_t}\; s_{p_j(t)},

    the inverse of :func:`~tolomeo.calibration.antenna_temperature`. The factor is one
    number per detector times one per sample: it never needs an array of the size of the
    TOD.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        Scan, not cleaned. It is not changed.
    sky : :class:`~numpy.ndarray` of float64
        The sky, in K. Shape ``(ny, nx)``.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid of ``sky``.
    responsivity : :class:`~tolomeo.calibration.Responsivity`, optional
        :math:`R_j`, the one that calibrates the scan after the cleaning. Defaults to
        ``None``: the scan is in K already, and the sky is added as it is.
    tau_atm : array_like, optional
        :math:`\tau`, one zenith opacity or one per chunk of the scan, as in
        :func:`~tolomeo.calibration.antenna_temperature`. Defaults to ``None``: no
        correction of the opacity.
    workers : int or None, optional
        Threads of the pointing, with the convention of
        :func:`~tolomeo.mapmaking.gls_map`. Defaults to ``-1``: all the cores.

    Returns
    -------
    :class:`~tolomeo.scan.Scan`
        A copy of ``scan`` with the new signal. The samples outside the map, or without
        pointing, do not change.

    Raises
    ------
    ValueError
        If ``sky`` has not the shape of ``geometry``; if the scan is in K and
        ``responsivity`` or ``tau_atm`` is given, or is not in K and ``responsivity`` is
        not given; if ``responsivity`` or ``tau_atm`` are not valid for the scan, as in
        :func:`~tolomeo.calibration.antenna_temperature`.
    """
    shape = (geometry.ny, geometry.nx)
    if sky.shape != shape:
        raise ValueError(f"`sky` has shape {sky.shape}, the geometry {shape}.")

    in_kelvin = scan.tod.unit == "K"
    if in_kelvin and (responsivity is not None or tau_atm is not None):
        raise ValueError(
            "The TOD is already in K: it has been calibrated. Give the raw scan, or "
            "leave out `responsivity` and `tau_atm`."
        )
    if not in_kelvin and responsivity is None:
        raise ValueError(
            f"The TOD is in {scan.tod.unit!r} and the sky in K: give `responsivity`."
        )

    pixels, valid = _pointing_matrix(
        scan.pointing, scan.offsets, geometry, _resolve_workers(workers)
    )

    # P s, what every detector reads. From here on the array is changed in place: a
    # second one of the size of the TOD is never needed
    signal = sky.ravel()[pixels]
    signal[~valid] = 0.0

    if responsivity is not None:
        values, transmission = _response(scan, responsivity, tau_atm)
        signal *= values
        if transmission is not None:
            signal *= transmission[:, None]

    signal += scan.tod.signal

    tod = scan.tod.model_copy(update={"signal": signal})
    return scan.model_copy(update={"tod": tod})
