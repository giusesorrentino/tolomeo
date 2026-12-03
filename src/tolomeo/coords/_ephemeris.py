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
    """

    ra: NDArray[np.float64]
    dec: NDArray[np.float64]
    distance: NDArray[np.float64]
    sun_distance: NDArray[np.float64]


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
        ``ra`` and ``dec`` in radians, ``distance`` and ``sun_distance`` in au, with
        the shape of ``mjd``.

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
    return BodyEphemeris(ra, dec, distance, sun_distance)
