"""
The skies that are added to the TOD: the shape of a source, or white noise.
"""

import numpy as np
from numpy.typing import NDArray

from ..map import MapGeometry

__all__ = ["beta_model", "gaussian_model", "white_sky"]


def _distance_from_center(geometry: MapGeometry) -> NDArray[np.float64]:
    """
    Distance of the center of every pixel from the center of the map.

    Parameters
    ----------
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        In arcmin. Shape ``(ny, nx)``.
    """
    x = (np.arange(geometry.nx) - (geometry.nx - 1) / 2) * geometry.pixel_size / 60
    y = (np.arange(geometry.ny) - (geometry.ny - 1) / 2) * geometry.pixel_size / 60
    xx, yy = np.meshgrid(x, y)
    return np.hypot(xx, yy)


def beta_model(
    geometry: MapGeometry,
    core_radius: float,
    beta: float = 1.0,
) -> NDArray[np.float64]:
    r"""
    Beta model of a cluster at the center of the map, with a peak of 1,

    .. math::

        s(\theta) = \left[1 + (\theta / \theta_c)^2\right]^{(1 - 3\beta) / 2}.

    Parameters
    ----------
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.
    core_radius : float
        :math:`\theta_c`, in arcmin.
    beta : float
        Slope. Defaults to ``1.0``.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The shape of the source, without unit. Shape ``(ny, nx)``.

    Raises
    ------
    ValueError
        If ``core_radius`` is not positive.
    """
    if core_radius <= 0:
        raise ValueError(f"`core_radius` must be positive, got {core_radius}.")

    theta = _distance_from_center(geometry)
    return (1 + (theta / core_radius) ** 2) ** ((1 - 3 * beta) / 2)


def gaussian_model(geometry: MapGeometry, fwhm: float) -> NDArray[np.float64]:
    r"""
    Round Gaussian source at the center of the map, with a peak of 1,

    .. math::

        s(\theta) = \exp\left(-4 \ln 2\, \frac{\theta^2}{\mathrm{FWHM}^2}\right).

    As wide as the beam it is a point source; wider, a simple shape for an extended one.

    Parameters
    ----------
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.
    fwhm : float
        Full width at half maximum, in arcmin, beam included.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The shape of the source, without unit. Shape ``(ny, nx)``.

    Raises
    ------
    ValueError
        If ``fwhm`` is not positive.
    """
    if fwhm <= 0:
        raise ValueError(f"`fwhm` must be positive, got {fwhm}.")

    theta = _distance_from_center(geometry)
    return np.exp(-4 * np.log(2) * (theta / fwhm) ** 2)


def white_sky(geometry: MapGeometry, seed: int | None = 0) -> NDArray[np.float64]:
    """
    A sky with the same power at every scale: Gaussian noise, independent in every
    pixel, with a standard deviation of 1.

    Parameters
    ----------
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.
    seed : int or None
        Seed of the generator; every sky needs its own. Defaults to ``0``.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The sky, without unit. Shape ``(ny, nx)``.
    """
    rng = np.random.default_rng(seed)
    return rng.standard_normal((geometry.ny, geometry.nx))
