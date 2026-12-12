from typing import NamedTuple

import astropy.units as u
import numpy as np
from astropy.coordinates import (
    FK5,
    EarthLocation,
    get_body,
    get_body_barycentric,
    solar_system_ephemeris,
)
from astropy.time import Time
from numpy.typing import ArrayLike, NDArray

from .._lib.units import _SECONDS_PER_DAY
from .._typing import EphemeridesType, SolarSystemBody

# Sardinia Radio Telescope, WGS84 (SRT documentation, "Antenna"), written out so that
# no registry of the sites is downloaded from astropy
_SRT_LOCATION = EarthLocation.from_geodetic(
    lon=9.2451601 * u.deg, lat=39.4930382 * u.deg, height=650 * u.m
)

# seconds between the times at which body_ephemeris calls the ephemeris, interpolated
# linearly in between: on the Moon over an hour the error is below 0.01 arcsec
_EPHEMERIS_STEP = 10.0

# equatorial and polar radius of every body, in km: IAU WGCCRE 2015 (Archinal et al.
# 2018, Celest. Mech. Dyn. Astr. 130, 22), where the Sun, the Moon and Pluto are
# spheres. Venus is the exception: at mm wavelengths its surface is hidden and the disc
# that emits is its atmosphere, so it has the radius of 6120 km (the surface, 6051.8 km,
# plus the atmosphere) with which Dahal et al. 2021 and 2023 (PSJ 4, 154) define the
# brightness temperature of calibration._planetary. The flux is Omega(R) B(T_B): R and
# T_B must come from the same source
_RADII_KM = {
    "sun": (695700.0, 695700.0),
    "mercury": (2440.53, 2438.26),
    "venus": (6120.0, 6120.0),
    "moon": (1737.4, 1737.4),
    "mars": (3396.19, 3376.20),
    "jupiter": (71492.0, 66854.0),
    "saturn": (60268.0, 54364.0),
    "uranus": (25559.0, 24973.0),
    "neptune": (24764.0, 24341.0),
    "pluto": (1188.3, 1188.3),
}
_KM_PER_AU = u.au.to(u.km)


class BodyEphemeris(NamedTuple):
    """
    Position and distances of a Solar System body seen from a site.

    One value per time, with the shape of the times given to :func:`body_ephemeris`.

    Attributes
    ----------
    ra, dec : :class:`~numpy.ndarray` of float
        Direction of the body from the site, in radians, in FK5 (J2000) without
        aberration, as the coordinates of a scan.
    distance : :class:`~numpy.ndarray` of float
        Distance of the body from the site (topocentric), in au.
    sun_distance : :class:`~numpy.ndarray` of float
        Distance of the body from the Sun (heliocentric), in au.
    diameter : :class:`~numpy.ndarray` of float
        Angular diameter of the body seen from the site, in radians:
        :math:`2\\arcsin(R/\\Delta)`, with :math:`\\Delta` the ``distance`` and
        :math:`R = \\sqrt{R_\\mathrm{eq} R_\\mathrm{pol}}`, the radius of the disc
        with the area of the body when its pole is in the plane of the sky. The
        orientation of the pole is not known here: when it points to the observer the
        area is larger, by at most the flattening (0.6% for Mars, 2.3% for Uranus,
        6.5% for Jupiter, 9.8% for Saturn, whose rings are not included).
    """

    ra: NDArray[np.float64]
    dec: NDArray[np.float64]
    distance: NDArray[np.float64]
    sun_distance: NDArray[np.float64]
    diameter: NDArray[np.float64]


def body_ephemeris(
    body: SolarSystemBody,
    mjd: ArrayLike,
    *,
    location: EarthLocation | None = None,
    ephemeris: EphemeridesType = "builtin",
) -> BodyEphemeris:
    r"""
    Position and distances of a Solar System body seen from a site, at given times.

    The ephemeris is called every 10 s over the times and interpolated linearly to
    each of them: the direction on unit vectors, so that the RA does not jump at 0 and
    :math:`2\pi`, and the distances as they are. The direction is the one seen from
    ``location`` (with the parallax, about 57 arcmin for the Moon), in FK5 (J2000)
    without aberration, as the coordinates of a scan.

    Parameters
    ----------
    body : :class:`~tolomeo._typing.SolarSystemBody`
        Solar System body, e.g. ``"mars"`` or ``"moon"``.
    mjd : float or array_like of float
        Times, MJD (UTC). A NaN time gives NaN.
    location : :class:`~astropy.coordinates.EarthLocation`, optional
        Location of the observer. Defaults to the Sardinia Radio Telescope (SRT).
    ephemeris : :class:`~tolomeo._typing.EphemeridesType`, optional
        Solar System ephemeris. ``"builtin"`` needs no download; the JPL ones need
        ``jplephem`` and download their kernel, and ``"pluto"`` is only in them.
        Defaults to ``"builtin"``.

    Returns
    -------
    BodyEphemeris
        ``ra``, ``dec`` and ``diameter`` in radians, ``distance`` and
        ``sun_distance`` in au, with the shape of ``mjd``.

    Raises
    ------
    ValueError
        If no time is finite.
    """
    mjd = np.asarray(mjd, dtype=np.float64)
    finite = mjd[np.isfinite(mjd)]
    if finite.size == 0:
        raise ValueError("No finite time: the ephemeris cannot be computed.")
    if location is None:
        location = _SRT_LOCATION

    # a grid of _EPHEMERIS_STEP seconds over the times: get_body on every sample of a
    # scan takes tens of seconds, and the motion is smooth
    start, stop = finite.min(), finite.max()
    n_grid = int(np.ceil((stop - start) * _SECONDS_PER_DAY / _EPHEMERIS_STEP)) + 1
    times = Time(np.linspace(start, stop, max(n_grid, 2)), format="mjd", scale="utc")
    with solar_system_ephemeris.set(ephemeris):
        apparent = get_body(body, times, location=location)
        from_sun = get_body_barycentric(body, times) - get_body_barycentric(
            "sun", times
        )

    # get_body gives the apparent position seen from location, in GCRS. Only the
    # direction goes to FK5: with the distance, astropy would move the origin to the
    # barycentre of the Solar System (some 20 degrees for the Moon). Without it the
    # observer stays, and the aberration (about 20 arcsec) is removed, as in the RA
    # and Dec J2000 of a scan
    direction = apparent.frame.realize_frame(apparent.represent_as("unitspherical"))
    xyz = direction.transform_to(FK5()).cartesian.xyz.value  # (3, n_grid)

    grid = times.mjd
    v = np.array([np.interp(mjd, grid, component) for component in xyz])
    v /= np.linalg.norm(v, axis=0)
    ra = np.arctan2(v[1], v[0]) % (2 * np.pi)
    dec = np.arcsin(np.clip(v[2], -1, 1))

    distance = np.interp(mjd, grid, apparent.distance.to_value(u.au))
    sun_distance = np.interp(mjd, grid, from_sun.norm().to_value(u.au))

    radius = np.sqrt(np.prod(_RADII_KM[body.lower()]))  # km
    diameter = 2 * np.arcsin(radius / (distance * _KM_PER_AU))
    return BodyEphemeris(ra, dec, distance, sun_distance, diameter)
