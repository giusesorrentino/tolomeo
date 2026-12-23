import numpy as np
import pytest

from tests.common import (
    DEC0,
    PIXEL_SIZE,
    RA0,
    make_two_passes,
    pixelized_source,
    with_signal,
)
from tolomeo.calibration import Responsivity, antenna_temperature
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import binned_map
from tolomeo.transfer import add_sky

GEOMETRY = MapGeometry(nx=30, ny=30, pixel_size=PIXEL_SIZE, center=(RA0, DEC0))


def _scan(unit):
    """Two passes of white noise at two elevations, one chunk each, in ``unit``."""
    scan = make_two_passes()
    n_samples = scan.tod.n_samples
    el = np.full(n_samples, np.deg2rad(40.0))
    el[n_samples // 2 :] = np.deg2rad(60.0)
    tod = scan.tod.model_copy(
        update={"unit": unit, "chunks": np.array([0, n_samples // 2, n_samples])}
    )
    pointing = scan.pointing.model_copy(update={"el": el})
    return scan.model_copy(update={"tod": tod, "pointing": pointing})


def _responsivity(scan):
    """One value per detector, one negative, in another order than the scan."""
    values = np.linspace(-1.5, 2.0, scan.tod.n_det)
    ids = np.array(scan.channel_ids, dtype=np.int64)
    return Responsivity(channel_ids=ids[::-1].copy(), values=values)


def test_add_sky_then_binned_map_gives_the_sky_back():
    # Every sample of a pixel reads the same value: their mean is the sky.
    scan = _scan("K")
    sky, _ = pixelized_source(scan, GEOMETRY, 1e-4)
    empty = with_signal(scan, np.zeros_like(scan.tod.signal))

    result = binned_map(add_sky(empty, sky, GEOMETRY), GEOMETRY)

    seen = result.hits > 0
    np.testing.assert_allclose(result.image[seen], sky[seen], rtol=1e-12)


@pytest.mark.parametrize("tau_atm", [None, 0.2, [0.1, 0.3]])
@pytest.mark.parametrize("workers", [None, 2])
def test_add_sky_is_the_inverse_of_the_calibration(tau_atm, workers):
    # The calibrated difference of the raw TOD with and without the sky is the sky read
    # along the pointing, whatever the responsivity and the opacity.
    scan = _scan("rad")
    responsivity = _responsivity(scan)
    sky, expected = pixelized_source(scan, GEOMETRY, 1.0)

    result = add_sky(
        scan, sky, GEOMETRY, responsivity, tau_atm=tau_atm, workers=workers
    )

    calibrated = antenna_temperature(result, responsivity, tau_atm=tau_atm)
    data = antenna_temperature(scan, responsivity, tau_atm=tau_atm)
    np.testing.assert_allclose(
        calibrated.tod.signal - data.tod.signal, expected, atol=1e-11
    )
    assert result.tod.unit == "rad"


def test_add_sky_does_not_change_the_scan():
    scan = _scan("K")
    before = scan.tod.signal.copy()

    result = add_sky(scan, np.ones((30, 30)), GEOMETRY)

    np.testing.assert_array_equal(scan.tod.signal, before)
    assert not np.shares_memory(result.tod.signal, scan.tod.signal)


def test_add_sky_outside_the_map_and_without_pointing():
    # On a map smaller than the scan the samples outside read nothing, not the pixel 0;
    # nor do the samples without pointing.
    scan = _scan("K")
    small = GEOMETRY.model_copy(update={"nx": 6, "ny": 6})
    ra = scan.pointing.ra.copy()
    ra[:50] = np.nan
    scan = scan.model_copy(
        update={"pointing": scan.pointing.model_copy(update={"ra": ra})}
    )

    result = add_sky(scan, np.full((6, 6), 7.0), small)

    added = result.tod.signal - scan.tod.signal
    inside = np.isclose(added, 7.0)
    assert inside.any()
    np.testing.assert_array_equal(added[~inside], 0.0)
    np.testing.assert_array_equal(added[:50], 0.0)


@pytest.mark.parametrize(
    "unit, shape, with_responsivity, tau_atm, match",
    [
        ("K", (30, 20), False, None, r"`sky` has shape \(30, 20\)"),
        ("K", (30, 30), True, None, "already in K"),
        ("K", (30, 30), False, 0.1, "already in K"),
        ("rad", (30, 30), False, None, "give `responsivity`"),
        ("rad", (30, 30), True, [0.1, 0.1, 0.1], "2 chunks"),
    ],
    ids=["shape", "calibrated", "calibrated_tau", "raw", "chunks"],
)
def test_add_sky_invalid_raises(unit, shape, with_responsivity, tau_atm, match):
    scan = _scan(unit)
    responsivity = _responsivity(scan) if with_responsivity else None

    with pytest.raises(ValueError, match=match):
        add_sky(scan, np.zeros(shape), GEOMETRY, responsivity, tau_atm=tau_atm)
