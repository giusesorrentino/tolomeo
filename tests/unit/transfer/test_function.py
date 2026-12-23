import numpy as np
import pytest

from tolomeo.map import MapGeometry
from tolomeo.transfer import (
    beta_model,
    recovered_fraction,
    transfer_function,
    white_sky,
)
from tolomeo.transfer._function import _window, _windowed_fft
from tolomeo.transfer._skies import _distance_from_center

GEOMETRY = MapGeometry(nx=260, ny=240, pixel_size=6.0, center=(0.0, 0.0))  # 26' x 24'


def _ell(geometry):
    """Multipole of every mode of the FFT of a map."""
    step = np.deg2rad(geometry.pixel_size / 3600)
    kx = np.fft.fftfreq(geometry.nx, step)[None, :]
    ky = np.fft.fftfreq(geometry.ny, step)[:, None]
    return 2 * np.pi * np.sqrt(kx**2 + ky**2)


def _high_pass(ell):
    """A filter like the one of a cleaning: 0 at the large scales, 1 at the small."""
    return 1 - np.exp(-((ell / 3000) ** 2))


def _filtered(sky):
    """``sky`` through the high pass, observed within 11 arcmin of the center."""
    ell = _ell(GEOMETRY)
    image = np.fft.ifft2(np.fft.fft2(sky) * _high_pass(ell)).real
    return np.where(_distance_from_center(GEOMETRY) < 11, image, np.nan)


# -----------------------------------------------------------------------------
# recovered_fraction
# -----------------------------------------------------------------------------


def test_recovered_fraction_of_a_fainter_source_on_another_level():
    # 0.6 of the source on a level that is not 0: the ring removes the level.
    sky = -4e-4 * beta_model(GEOMETRY, 1.0)

    assert recovered_fraction(sky, sky, GEOMETRY) == pytest.approx(1.0)
    fraction = recovered_fraction(0.6 * sky + 1e-3, sky, GEOMETRY)
    assert fraction == pytest.approx(0.6)


def test_recovered_fraction_by_hand():
    # Pixels of 1 arcmin: the center is one pixel, the ring the two at 2 arcmin.
    geometry = MapGeometry(nx=5, ny=1, pixel_size=60.0, center=(0.0, 0.0))
    sky = np.array([[1.0, 5.0, 11.0, 5.0, 3.0]])  # height 11 - 2 = 9
    filtered = np.array([[-1.0, 0.0, 4.0, 0.0, 0.0]])  # height 4 + 0.5 = 4.5

    fraction = recovered_fraction(filtered, sky, geometry, ring=(1.5, 2.5))
    assert fraction == pytest.approx(0.5)

    # without the first pixel of the ring: (4 - 0) / (11 - 3), in both maps
    filtered[0, 0] = np.nan
    fraction = recovered_fraction(filtered, sky, geometry, ring=(1.5, 2.5))
    assert fraction == pytest.approx(0.5)
    filtered[0, 4] = 2.0
    fraction = recovered_fraction(filtered, sky, geometry, ring=(1.5, 2.5))
    assert fraction == pytest.approx(0.25)


@pytest.mark.parametrize("hole", [(0.0, 1.0), (3.9, 5.1)], ids=["center", "ring"])
def test_recovered_fraction_without_pixels_raises(hole):
    theta = _distance_from_center(GEOMETRY)
    sky = beta_model(GEOMETRY, 1.0)
    filtered = np.where((theta >= hole[0]) & (theta < hole[1]), np.nan, sky)

    with pytest.raises(ValueError, match="No observed pixel"):
        recovered_fraction(filtered, sky, GEOMETRY)


# -----------------------------------------------------------------------------
# transfer_function
# -----------------------------------------------------------------------------


def test_transfer_function_of_no_filter_is_one():
    sky = white_sky(GEOMETRY)

    result = transfer_function([sky], [sky], GEOMETRY)

    np.testing.assert_allclose(result.values, 1.0, rtol=1e-12)
    assert np.all(np.isnan(result.errors))  # one sky has no scatter
    assert result.n_skies == 1
    # the window reaches 0.95 of the way to the edge of the shorter side, 12 arcmin
    assert result.radius == pytest.approx(0.95 * 12)
    assert result.ell_edges.shape == (9,)
    assert result.ell_edges[0] == pytest.approx(180 * 60 / result.radius)
    assert result.ell_edges[-1] == pytest.approx(30000)


def test_transfer_function_finds_the_filter():
    # From the second bin on, the known filter averaged over the modes of the bin.
    skies = [white_sky(GEOMETRY, seed) for seed in range(12)]

    result = transfer_function(skies, [_filtered(sky) for sky in skies], GEOMETRY)

    ell = _ell(GEOMETRY)
    expected = [
        _high_pass(ell[(ell >= low) & (ell < high)]).mean()
        for low, high in zip(result.ell_edges[:-1], result.ell_edges[1:], strict=True)
    ]
    np.testing.assert_allclose(result.values[1:], expected[1:], atol=0.06)
    np.testing.assert_allclose(result.values[4:], expected[4:], atol=0.005)
    assert np.all(result.errors[:4] < 0.05)
    assert 10.5 < result.radius / 0.95 < 11.1  # the first pixel never observed


def test_transfer_function_leaves_out_what_is_not_in_the_sky():
    # Noise as strong as the sky in what comes out: a ratio of powers would be 2.
    skies = [white_sky(GEOMETRY, seed) for seed in range(8)]
    filtered = [sky + white_sky(GEOMETRY, 100 + i) for i, sky in enumerate(skies)]

    result = transfer_function(skies, filtered, GEOMETRY)

    assert np.all(np.abs(result.values - 1) < 5 * result.errors)
    assert result.values[-1] == pytest.approx(1.0, abs=0.02)


def test_transfer_function_does_not_depend_on_the_amplitude():
    skies = [white_sky(GEOMETRY, seed) for seed in range(2)]
    filtered = [_filtered(sky) for sky in skies]

    result = transfer_function(skies, filtered, GEOMETRY)
    scaled = transfer_function(
        [1e-4 * sky for sky in skies], [1e-4 * m for m in filtered], GEOMETRY
    )

    np.testing.assert_allclose(scaled.values, result.values, rtol=1e-10)


def test_transfer_function_bin_without_modes_is_nan():
    # Bins above the smallest scale of the map, pi / pixel on each axis.
    sky = white_sky(GEOMETRY)

    result = transfer_function([sky], [sky], GEOMETRY, ell_max=1e7)

    assert np.isnan(result.values[-1])
    assert result.values[0] == pytest.approx(1.0)


@pytest.mark.parametrize("n_skies, n_filtered", [(0, 0), (2, 1)])
def test_transfer_function_of_unmatched_skies_raises(n_skies, n_filtered):
    sky = white_sky(GEOMETRY)

    with pytest.raises(ValueError, match="must have the same length"):
        transfer_function([sky] * n_skies, [sky] * n_filtered, GEOMETRY)


@pytest.mark.parametrize("first", [0.0, 0.2], ids=["everything", "small_window"])
def test_transfer_function_with_a_hole_in_the_center_raises(first):
    sky = white_sky(GEOMETRY)
    theta = _distance_from_center(GEOMETRY)

    with pytest.raises(ValueError, match="hole in the center"):
        transfer_function([sky], [np.where(theta >= first, np.nan, sky)], GEOMETRY)


# -----------------------------------------------------------------------------
# the window
# -----------------------------------------------------------------------------


def test_window():
    geometry = MapGeometry(nx=5, ny=5, pixel_size=60.0, center=(0.0, 0.0))

    window = _window(geometry, 2.0)

    np.testing.assert_allclose(window[2], [0, 0.5, 1, 0.5, 0], atol=1e-15)
    assert window[0, 0] == 0


def test_windowed_fft_of_a_constant_is_zero():
    # Its weighted mean is removed: the window does not show up as a wide source. The
    # NaN outside the window do not count.
    window = _window(GEOMETRY, 5.0)
    image = np.where(window > 0, 3.0, np.nan)

    np.testing.assert_allclose(_windowed_fft(image, window), 0.0, atol=1e-9)
