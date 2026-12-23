"""
Projections between the sky and a plane, and the positions of the detectors on it.

All angles are in radians. The plane is tangent to the sphere at a centre
(``ra0``, ``dec0``), with x toward the east and y toward the north. :func:`radec2xy`
and :func:`xy2radec` go from the sky to the plane and back; :func:`xy2latlon` and
:func:`radec2latlon` add the offsets of the detectors; :func:`rot` turns points on the
plane, and :func:`shift_boresight` corrects the pointing by a small offset.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._typing import Frame, Projection

__all__ = ["radec2latlon", "radec2xy", "xy2latlon", "xy2radec"]


def rot(
    x: ArrayLike, y: ArrayLike, theta: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""
    Rotate the points (x, y) counter-clockwise by ``theta``.

    .. math::

        x' = x\cos\theta - y\sin\theta, \qquad y' = x\sin\theta + y\cos\theta .

    Counter-clockwise means from the x axis toward the y axis: on the plane of
    :func:`radec2xy`, from the east toward the north.

    Parameters
    ----------
    x, y : array_like
        Coordinates of the points; any shapes that broadcast with ``theta``.
    theta : array_like
        Rotation angle, in radians.

    Returns
    -------
    x_rot, y_rot : :class:`~numpy.ndarray` of float64
        The rotated coordinates, with the broadcast shape of the inputs.
    """
    c = np.cos(theta)
    s = np.sin(theta)
    return x * c - y * s, x * s + y * c


def shift_boresight(
    ra: NDArray[np.float64], dec: NDArray[np.float64], dra: float, ddec: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""
    Shift the boresight by a small offset measured on the sky.

    .. math::

        \alpha' = \alpha + \frac{\Delta_\alpha}{\cos\delta}, \qquad
        \delta' = \delta + \Delta_\delta ,

    with :math:`\Delta_\alpha` the offset along the direction of RA as an angle on the
    sky: a step :math:`\Delta\alpha` in RA is an arc :math:`\Delta\alpha\cos\delta`.
    It is the first order in the offsets: right for offsets much smaller than a
    radian, and away from the poles, where :math:`1 / \cos\delta` diverges.

    Parameters
    ----------
    ra, dec : :class:`~numpy.ndarray` of float64
        Boresight coordinates, in radians. Shape ``(n_samples,)``.
    dra : float
        Offset :math:`\Delta_\alpha` along the direction of RA, as an angle on the
        sky, in radians.
    ddec : float
        Offset :math:`\Delta_\delta` in Dec, in radians.

    Returns
    -------
    ra, dec : :class:`~numpy.ndarray` of float64
        The shifted coordinates, in radians (new arrays). Shape ``(n_samples,)``.
    """
    return ra + dra / np.cos(dec), dec + ddec


def radec2xy(
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
    ra0: ArrayLike,
    dec0: ArrayLike,
    *,
    projection: Projection,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""
    Project celestial coordinates onto the plane tangent to the sphere at a centre.

    Parameters
    ----------
    ra, dec : array_like
        Coordinates to project, in radians.
    ra0, dec0 : array_like
        Centre of the projection, in radians: scalars, or arrays that broadcast with
        ``ra`` and ``dec``, as the position of a moving source at every sample.
    projection : {"sin", "tan", "zea"}
        The projection (see Notes), in upper or lower case:

        * ``"sin"``: orthographic; defined on the hemisphere centred on the centre.
        * ``"tan"``: gnomonic; defined on the same hemisphere, without its edge.
        * ``"zea"``: Lambert azimuthal equal-area; defined on the whole sphere but the
          antipode of the centre.

    Returns
    -------
    x, y : :class:`~numpy.ndarray` of float64
        Coordinates on the plane, in radians, with x growing toward the east and y
        toward the north. NaN where the projection is not defined. The broadcast
        shape of the inputs.

    Raises
    ------
    ValueError
        If ``projection`` is not one of the three.

    Notes
    -----
    With :math:`c` the angular distance of a point from the centre and :math:`A` its
    position angle, from the north toward the east,

    .. math::

        \cos c = \sin\delta_0\sin\delta + \cos\delta_0\cos\delta\cos(\alpha - \alpha_0),
        \qquad
        x = \rho(c)\sin A, \quad y = \rho(c)\cos A ,

    where the radius on the plane is :math:`\rho = \sin c` (``"sin"``),
    :math:`\tan c` (``"tan"``) or :math:`2\sin(c/2)` (``"zea"``). By spherical
    trigonometry

    .. math::

        \sin c\sin A = \cos\delta\sin(\alpha - \alpha_0), \qquad
        \sin c\cos A = \cos\delta_0\sin\delta
            - \sin\delta_0\cos\delta\cos(\alpha - \alpha_0),

    so ``"sin"`` gives these two directly, ``"tan"`` divides them by :math:`\cos c`
    and ``"zea"`` multiplies them by :math:`\sqrt{2 / (1 + \cos c)}`. Near the
    centre the three agree, :math:`x \simeq (\alpha - \alpha_0)\cos\delta_0` and
    :math:`y \simeq \delta - \delta_0`, and differ by a fraction of order
    :math:`c^2` (some :math:`10^{-6}` at 10 arcmin from the centre).

    References: Calabretta & Greisen 2002, A&A 395, 1077 (the FITS projections SIN,
    TAN and ZEA); Snyder 1987, *Map Projections: A Working Manual*, USGS Professional
    Paper 1395 (the azimuthal projections).
    """
    ra0 = np.asarray(ra0)
    dec0 = np.asarray(dec0)

    dra = np.asarray(ra) - ra0
    dec = np.asarray(dec)

    sin_dec0 = np.sin(dec0)
    cos_dec0 = np.cos(dec0)
    sin_dec = np.sin(dec)
    cos_dec = np.cos(dec)
    cos_dra = np.cos(dra)

    x = cos_dec * np.sin(dra)
    y = cos_dec0 * sin_dec - sin_dec0 * cos_dec * cos_dra

    projection = projection.lower()

    if projection not in ["sin", "tan", "zea"]:
        raise ValueError(f"Unknown projection '{projection}'. ")

    if projection == "sin":
        # Only the visible hemisphere projects onto the SIN plane.
        c = sin_dec0 * sin_dec + cos_dec0 * cos_dec * cos_dra
        c = np.clip(c, -1.0, 1.0)
        invalid = c < 0

        x = np.where(invalid, np.nan, x)
        y = np.where(invalid, np.nan, y)

    elif projection == "tan":
        c = sin_dec0 * sin_dec + cos_dec0 * cos_dec * cos_dra
        c = np.clip(c, -1.0, 1.0)

        with np.errstate(divide="ignore", invalid="ignore"):
            x = x / c
            y = y / c

        # The gnomonic projection is only defined in the forward hemisphere.
        invalid = c <= 0
        x = np.where(invalid, np.nan, x)
        y = np.where(invalid, np.nan, y)

    elif projection == "zea":
        c = sin_dec0 * sin_dec + cos_dec0 * cos_dec * cos_dra
        c = np.clip(c, -1.0, 1.0)

        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.sqrt(2 / (1 + c))
            x *= k
            y *= k

        invalid = c <= -1

        x = np.where(invalid, np.nan, x)
        y = np.where(invalid, np.nan, y)

    return x, y


def xy2radec(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    ra0: float,
    dec0: float,
    *,
    projection: Projection,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""
    Celestial coordinates of points on the plane of :func:`radec2xy`: its inverse.

    Parameters
    ----------
    x, y : array_like
        Coordinates on the plane, in radians, with x growing toward the east and y
        toward the north; any shapes that broadcast together.
    ra0, dec0 : float
        Centre of the projection, in radians.
    projection : {"sin", "tan", "zea"}
        The projection of :func:`radec2xy`, in upper or lower case. With
        :math:`\rho = \sqrt{x^2 + y^2}`, the inverse is defined for
        :math:`\rho \le 1` (``"sin"``), any finite :math:`\rho` (``"tan"``) and
        :math:`\rho \le 2` (``"zea"``).

    Returns
    -------
    ra, dec : :class:`~numpy.ndarray` of float64
        Celestial coordinates, in radians, with ``ra`` in :math:`[0, 2\pi)`. NaN where
        the inverse is not defined. The broadcast shape of ``x`` and ``y``.

    Raises
    ------
    ValueError
        If ``projection`` is not one of the three.

    Notes
    -----
    The angular distance :math:`c` from the centre comes from :math:`\rho`, inverting
    :math:`\rho = \sin c`, :math:`\tan c` or :math:`2\sin(c/2)`; then

    .. math::

        \sin\delta = \cos c\sin\delta_0 + \frac{y\sin c\cos\delta_0}{\rho}, \qquad
        \alpha = \alpha_0 + \operatorname{atan2}\left(x\sin c,\
            \rho\cos\delta_0\cos c - y\sin\delta_0\sin c\right),

    and :math:`\rho = 0` is the centre itself (Snyder 1987, the inverse formulas of
    the azimuthal projections).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    rho = np.hypot(x, y)
    projection = projection.lower()

    if projection not in ["sin", "tan", "zea"]:
        raise ValueError(f"Unknown projection '{projection}'. ")

    if projection == "sin":
        invalid = rho > 1.0
        rho_safe = np.where(invalid, np.nan, rho)
        sin_c = rho_safe
        cos_c = np.sqrt(np.maximum(0.0, 1.0 - rho_safe**2))

    elif projection == "tan":
        invalid = ~np.isfinite(rho)
        c = np.arctan(rho)
        sin_c = np.sin(c)
        cos_c = np.cos(c)

    elif projection == "zea":
        invalid = rho > 2.0
        rho_safe = np.where(invalid, np.nan, rho)
        c = 2.0 * np.arcsin(np.clip(rho_safe / 2.0, 0.0, 1.0))
        sin_c = np.sin(c)
        cos_c = np.cos(c)

    sin_dec0 = np.sin(dec0)
    cos_dec0 = np.cos(dec0)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(rho == 0.0, 0.0, sin_c / rho)

    sin_dec = cos_c * sin_dec0 + y * ratio * cos_dec0
    dec = np.arcsin(np.clip(sin_dec, -1.0, 1.0))

    num = x * sin_c
    den = rho * cos_dec0 * cos_c - y * sin_dec0 * sin_c
    ra = (ra0 + np.arctan2(num, den)) % (2.0 * np.pi)

    ra = np.where(invalid, np.nan, ra)
    dec = np.where(invalid, np.nan, dec)

    return ra, dec


def xy2latlon(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    par_angle: NDArray[np.float64],
    x_offset: NDArray[np.float64],
    y_offset: NDArray[np.float64],
    frame: Frame,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""
    Positions of the detectors on the plane, from the boresight and their offsets.

    Parameters
    ----------
    x, y : :class:`~numpy.ndarray` of float64
        Boresight on the plane of :func:`radec2xy`, in radians, with x growing toward
        the east and y toward the north. Shape ``(n_samples,)``.
    par_angle : :class:`~numpy.ndarray` of float64
        Parallactic angle :math:`q`, in radians: the angle, at the boresight, between
        the direction of the zenith and the north. Shape ``(n_samples,)``.
    x_offset, y_offset : :class:`~numpy.ndarray` of float64
        Offset of every detector from the boresight in the focal plane, in radians:
        along the azimuth and along the elevation, as ``offsets["lon"]`` and
        ``offsets["lat"]`` of :class:`~tolomeo.scan.Scan`. Shape ``(n_detectors,)``.
    frame : {"radec", "azel"}
        Axes of the result (see Notes).

    Returns
    -------
    lat, lon : :class:`~numpy.ndarray` of float64
        Position of every detector, in radians, in this order: ``lat`` along y, the
        north (``"radec"``) or the elevation (``"azel"``), and ``lon`` along x, the
        east or the opposite of the azimuth. Shape ``(n_detectors, n_samples)``.

    Raises
    ------
    NotImplementedError
        If ``frame`` is neither ``"radec"`` nor ``"azel"``.

    Notes
    -----
    With :math:`(\Delta x, \Delta y)` the offset of a detector and :math:`R(q)` the
    counter-clockwise rotation by :math:`q`, from the x axis toward the y axis,
    :math:`R(q)\,(a, b) = (a\cos q - b\sin q,\ a\sin q + b\cos q)`:

    * ``"radec"``: the offset is fixed in the focal plane, and the sky turns around
      the boresight by the parallactic angle, so the offset on the plane is
      :math:`(\Delta x', \Delta y') = R(q)\,(\Delta x, \Delta y)`; then
      ``lon`` :math:`= x - \Delta x'` and ``lat`` :math:`= y + \Delta y'`. The minus
      sign: with :math:`q = 0`, on the meridian toward the south, the azimuth grows
      toward the west and x toward the east.
    * ``"azel"``: the boresight is turned into the horizontal axes,
      :math:`(x', y') = R(q)\,(x, y)`, and the offsets are added without rotation:
      ``lon`` :math:`= x' - \Delta x` and ``lat`` :math:`= y' + \Delta y`.

    In both frames ``lon`` is the opposite of the x of the pixels of a map, which
    grows toward the west (``"radec"``) or with the azimuth (``"azel"``; see
    :class:`~tolomeo.map.MapGeometry`). The distance from the centre,
    :math:`\sqrt{\mathrm{lat}^2 + \mathrm{lon}^2}`, does not depend on this sign.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    par_angle = np.asarray(par_angle)
    x_offset = np.asarray(x_offset)
    y_offset = np.asarray(y_offset)

    xO = x_offset[:, None]
    yO = y_offset[:, None]
    theta = par_angle[None, :]

    if frame == "radec":
        xoff_rot, yoff_rot = rot(xO, yO, theta)
        lat = y[None, :] + yoff_rot
        lon = x[None, :] - xoff_rot
        return lat, lon

    if frame == "azel":
        x_rot, y_rot = rot(x, y, par_angle)
        lat = y_rot[None, :] + yO
        lon = x_rot[None, :] - xO
        return lat, lon

    raise NotImplementedError(f"Frame '{frame!r}' is not available.")


def radec2latlon(
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
    center_ra: float,
    center_dec: float,
    projection: Projection,
    par_angle: NDArray[np.float64],
    x_offset: NDArray[np.float64],
    y_offset: NDArray[np.float64],
    frame: Frame,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""
    Positions of the detectors on the plane, from the boresight RA and Dec.

    :func:`radec2xy` of the boresight, followed by :func:`xy2latlon`.

    Parameters
    ----------
    ra, dec : :class:`~numpy.ndarray` of float64
        Boresight coordinates, in radians. Shape ``(n_samples,)``.
    center_ra, center_dec : float
        Centre of the projection, in radians.
    projection : {"sin", "tan", "zea"}
        Projection of the plane, as in :func:`radec2xy`.
    par_angle : :class:`~numpy.ndarray` of float64
        Parallactic angle, in radians. Shape ``(n_samples,)``.
    x_offset, y_offset : :class:`~numpy.ndarray` of float64
        Offset of every detector from the boresight in the focal plane, in radians,
        along the azimuth and the elevation. Shape ``(n_detectors,)``.
    frame : {"radec", "azel"}
        Axes of the result, as in :func:`xy2latlon`.

    Returns
    -------
    lat, lon : :class:`~numpy.ndarray` of float64
        Position of every detector on the plane, in radians, as in
        :func:`xy2latlon`. Shape ``(n_detectors, n_samples)``.

    Raises
    ------
    ValueError
        If ``projection`` is not one of the three of :func:`radec2xy`.
    NotImplementedError
        If ``frame`` is neither ``"radec"`` nor ``"azel"``.
    """
    x, y = radec2xy(
        ra,
        dec,
        center_ra,
        center_dec,
        projection=projection,
    )

    return xy2latlon(
        x,
        y,
        par_angle,
        x_offset,
        y_offset,
        frame,
    )
