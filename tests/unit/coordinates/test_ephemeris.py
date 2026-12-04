from typing import get_args

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import FK5, SkyCoord, get_body, get_body_barycentric
from astropy.time import Time

from tolomeo._lib.units import _ARCSEC_PER_RAD
from tolomeo._typing import SolarSystemBody
from tolomeo.coordinates._ephemeris import _RADII_KM, _SRT_LOCATION, body_ephemeris

MJD = 60600.9 + np.linspace(0, 1, 400) / 24  # an hour


def test_body_ephemeris_matches_astropy_at_every_time():
    # Check the interpolation against get_body at every time: the direction, in FK5
    # without aberration, to 0.01 arcsec, and the distance to a few metres.
    track = body_ephemeris("moon", MJD)

    moon = get_body("moon", Time(MJD, format="mjd"), location=_SRT_LOCATION)
    direction = moon.frame.realize_frame(moon.represent_as("unitspherical"))
    expected = SkyCoord(direction.transform_to(FK5()))
    computed = SkyCoord(track.ra * u.rad, track.dec * u.rad, frame="fk5")

    assert computed.separation(expected).arcsec.max() < 0.01
    np.testing.assert_allclose(track.distance, moon.distance.to_value(u.au), rtol=1e-8)


def test_body_ephemeris_of_a_single_time():
    # Check that a single time gives single values, and that the distance of Mars
    # from the Sun is the one of the barycentric positions, between its perihelion and
    # aphelion.
    track = body_ephemeris("mars", MJD[0])

    t = Time(MJD[0], format="mjd")
    expected = (get_body_barycentric("mars", t) - get_body_barycentric("sun", t)).norm()
    assert np.ndim(track.ra) == 0
    assert track.sun_distance == pytest.approx(expected.to_value(u.au), rel=1e-12)
    assert 1.38 < track.sun_distance < 1.67


def test_body_ephemeris_without_finite_time_raises():
    with pytest.raises(ValueError, match="No finite time"):
        body_ephemeris("mars", [np.nan, np.nan])


def test_every_body_has_its_radii():
    assert set(_RADII_KM) == set(get_args(SolarSystemBody))


@pytest.mark.parametrize(
    ("body", "smallest", "largest"),
    [("mars", 3.5, 25.1), ("jupiter", 29.8, 50.1), ("uranus", 3.3, 4.1)],
)
def test_body_ephemeris_diameter_within_its_known_range(body, smallest, largest):
    # Check the apparent diameter, in arcsec, against the range between conjunction
    # and opposition.
    diameter = body_ephemeris(body, MJD[0]).diameter * _ARCSEC_PER_RAD

    assert smallest < diameter < largest
