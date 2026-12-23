import numpy as np
import pytest

from tolomeo.map import MapGeometry
from tolomeo.transfer import beta_model, gaussian_model, white_sky
from tolomeo.transfer._skies import _distance_from_center

# 5 x 3 pixels of 1 arcmin: the center of the map is the center of a pixel
SMALL = MapGeometry(nx=5, ny=3, pixel_size=60.0, center=(0.0, 0.0))


def test_distance_from_center_by_hand():
    theta = _distance_from_center(SMALL)

    np.testing.assert_allclose(theta[1], [2, 1, 0, 1, 2])
    np.testing.assert_allclose(theta[0], np.sqrt([5, 2, 1, 2, 5]))
    np.testing.assert_allclose(theta[0], theta[2])


def test_distance_from_center_of_an_even_map():
    # The center is where 4 pixels meet: none of them is at 0.
    geometry = SMALL.model_copy(update={"nx": 4, "ny": 4})

    theta = _distance_from_center(geometry)

    assert theta.min() == pytest.approx(np.sqrt(0.5))
    assert np.sum(np.isclose(theta, theta.min())) == 4


def test_beta_model_by_hand():
    # beta = 1: 1 / (1 + (theta / theta_c)^2), with theta_c = 1: 1/2 at 1 arcmin.
    np.testing.assert_allclose(beta_model(SMALL, 1.0)[1], [0.2, 0.5, 1.0, 0.5, 0.2])
    # beta = 2/3: the exponent is -1/2
    np.testing.assert_allclose(
        beta_model(SMALL, 2.0, beta=2 / 3)[1, 2:], [1.0, 1.25**-0.5, 2**-0.5]
    )


def test_gaussian_model_is_a_half_at_half_the_fwhm():
    sky = gaussian_model(SMALL, 2.0)

    np.testing.assert_allclose(sky[1, 2:], [1.0, 0.5, 0.5**4])


@pytest.mark.parametrize(
    "model, name", [(beta_model, "core_radius"), (gaussian_model, "fwhm")]
)
@pytest.mark.parametrize("width", [0.0, -1.0])
def test_a_source_without_width_raises(model, name, width):
    with pytest.raises(ValueError, match=f"`{name}` must be positive"):
        model(SMALL, width)


def test_white_sky():
    geometry = SMALL.model_copy(update={"nx": 300, "ny": 200})

    sky = white_sky(geometry, seed=3)

    assert sky.shape == (200, 300)
    assert sky.mean() == pytest.approx(0.0, abs=5 / np.sqrt(60000))
    assert sky.std() == pytest.approx(1.0, abs=5 / np.sqrt(120000))
    np.testing.assert_array_equal(sky, white_sky(geometry, seed=3))
    assert not np.array_equal(sky, white_sky(geometry, seed=4))
