"""
The plane of a map, which a common mode of the detectors leaves undetermined.

On a plane of the sky every detector reads the plane at the boresight, the same for all of
them, plus a constant: a common mode and an offset, that is noise for :func:`destripe` and
for :func:`gls_map` with common modes. Both take it out of the map.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.stats import median_abs_deviation

# the fit of the plane of the map without a mask: the pixels farther than
# _PLANE_CLIP standard deviations from the plane are the source, and are left out; the
# fit is repeated until they do not change, _PLANE_MAXITER times at most
_PLANE_CLIP = 3.0
_PLANE_MAXITER = 100


def _fit_plane(
    image: NDArray[np.float64],
    weights: NDArray[np.float64],
    background: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    r"""
    Plane :math:`c_0 + c_x x + c_y y` of a map, from the pixels without the source.

    The coefficients minimize :math:`\sum_p w_p (m_p - c_0 - c_x x_p - c_y y_p)^2`, with
    :math:`w_p` the weight map: the pixels of the edge, seen a few times, count less.

    Without ``background`` the source is found by its amplitude. The fit starts from all
    the pixels; those whose residual, times :math:`\sqrt{w_p}`, is farther than
    ``_PLANE_CLIP`` standard deviations from the median are left out, and the fit is
    repeated until they do not change. The standard deviation comes from the median
    absolute deviation, which the source hardly changes.

    Parameters
    ----------
    image : :class:`~numpy.ndarray` of float64
        The map, NaN in the pixels without samples. Shape ``(ny, nx)``.
    weights : :class:`~numpy.ndarray` of float64
        Weight map, 0 in the pixels without samples. Shape ``(ny, nx)``.
    background : :class:`~numpy.ndarray` of bool, optional
        True for the pixels without the source, the only ones used. Shape ``(ny, nx)``.
        Defaults to ``None``: found by their amplitude.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The plane in every pixel, also in those without samples. Shape ``(ny, nx)``.

    Raises
    ------
    ValueError
        If fewer than 3 pixels are left for the fit.
    """
    ny, nx = image.shape
    # from -1 to 1 over the map, so that the three columns have the same size
    y, x = np.meshgrid(np.linspace(-1, 1, ny), np.linspace(-1, 1, nx), indexing="ij")
    columns = np.stack([np.ones_like(image), x, y], axis=-1)  # (ny, nx, 3)
    root = np.sqrt(weights)

    seen = weights > 0
    used = seen if background is None else seen & background
    for _ in range(_PLANE_MAXITER):
        if used.sum() < 3:
            raise ValueError(
                f"Only {used.sum()} pixels to fit the plane of the map: it needs at "
                "least 3 outside the source. Use a smaller mask."
            )
        coefficients, *_ = np.linalg.lstsq(
            columns[used] * root[used, None], image[used] * root[used]
        )
        plane = columns @ coefficients
        if background is not None:
            break

        residual = np.where(seen, (image - plane) * root, np.nan)
        center = np.median(residual[used])
        sigma = median_abs_deviation(residual[used], scale="normal")
        # NaN is not <= : the pixels without samples stay out. A map without noise has
        # sigma = 0, and keeps the pixels on the plane
        kept = np.abs(residual - center) <= _PLANE_CLIP * sigma
        if np.array_equal(kept, used) or kept.sum() < 3:
            break
        used = kept

    return plane
