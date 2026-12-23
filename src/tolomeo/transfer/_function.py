"""
What the pipeline leaves of a sky: one number for a source, or T(ell).
"""

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from ..map import MapGeometry
from ._skies import _distance_from_center

__all__ = ["TransferFunction", "recovered_fraction", "transfer_function"]

# radius of the window over the distance of the first pixel never observed
_WINDOW_MARGIN = 0.95


class TransferFunction(BaseModel):
    r"""
    Transfer function in bins of multipole, :math:`T(\ell)`.

    Attributes
    ----------
    ell_edges : :class:`~numpy.ndarray` of float64
        Edges of the bins. Shape ``(n_bins + 1,)``.
    values : :class:`~numpy.ndarray` of float64
        :math:`T` of every bin: 1 where the sky survives, 0 where it is lost. The first
        bin is as wide as the window, which mixes it with the next ones: do not use it.
        Shape ``(n_bins,)``.
    errors : :class:`~numpy.ndarray` of float64
        Error of ``values``, from the scatter of the skies; NaN with one sky. Shape
        ``(n_bins,)``.
    radius : float
        Radius of the window, in arcmin.
    n_skies : int
        Skies averaged.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    ell_edges: NDArray[np.float64]  # shape (n_bins + 1,)
    values: NDArray[np.float64]  # shape (n_bins,)
    errors: NDArray[np.float64]  # shape (n_bins,)
    radius: float  # in arcmin
    n_skies: int


def recovered_fraction(
    filtered: NDArray[np.float64],
    sky: NDArray[np.float64],
    geometry: MapGeometry,
    *,
    radius: float = 0.5,
    ring: tuple[float, float] = (4.0, 5.0),
) -> float:
    r"""
    Fraction of the peak of a source that survives the pipeline.

    .. math::

        f = \frac{\langle \Delta m \rangle_\mathrm{center}
            - \langle \Delta m \rangle_\mathrm{ring}}
            {\langle s \rangle_\mathrm{center} - \langle s \rangle_\mathrm{ring}},

    on the pixels observed. The ring removes the zero level of the map, which the
    cleaning changes. To correct a peak, measure it in the same way and divide by
    :math:`f`.

    Parameters
    ----------
    filtered : :class:`~numpy.ndarray` of float64
        :math:`\Delta m`, NaN in the pixels never observed. Shape ``(ny, nx)``.
    sky : :class:`~numpy.ndarray` of float64
        :math:`s`, with the source at the center of the map. Shape ``(ny, nx)``.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.
    radius : float
        Radius of the center, in arcmin. Defaults to ``0.5``.
    ring : tuple of float
        Radii of the ring, in arcmin. It must be observed. Defaults to ``(4.0, 5.0)``.

    Returns
    -------
    float
        The fraction: 1 if nothing is lost.

    Raises
    ------
    ValueError
        If the center or the ring has no observed pixel.
    """
    theta = _distance_from_center(geometry)
    seen = np.isfinite(filtered)
    center = (theta < radius) & seen
    inner, outer = ring
    around = (theta > inner) & (theta < outer) & seen

    if not center.any() or not around.any():
        raise ValueError(
            f"No observed pixel within {radius:g} arcmin of the center or between "
            f"{inner:g} and {outer:g} arcmin: change `radius` or `ring`."
        )

    height_out = filtered[center].mean() - filtered[around].mean()
    height_in = sky[center].mean() - sky[around].mean()
    return float(height_out / height_in)


def transfer_function(
    skies: list[NDArray[np.float64]],
    filtered: list[NDArray[np.float64]],
    geometry: MapGeometry,
    *,
    n_bins: int = 8,
    ell_max: float = 30000.0,
) -> TransferFunction:
    r"""
    Transfer function from white skies and what the pipeline leaves of them.

    .. math::

        T_b = \frac{\sum_{\mathbf k \in b} \mathrm{Re}
            \langle \widetilde{\Delta m}\, \tilde s^* \rangle}
            {\sum_{\mathbf k \in b} \langle |\tilde s|^2 \rangle},
        \qquad \ell = 2\pi |\mathbf k|,

    with the maps times a window (:func:`_window`) that stops before the first pixel
    never observed and the edge of the map, at the radius :math:`r`, and :math:`b` one of ``n_bins`` bins equal
    in :math:`\log \ell` from :math:`\pi / r` to ``ell_max``. The product with the input
    leaves out the power that the cleaning moves from a scale to another; the ratio of
    two power spectra would count it, and give :math:`T^2`.

    Parameters
    ----------
    skies : list of :class:`~numpy.ndarray` of float64
        The skies put in (:func:`white_sky`). Each of shape ``(ny, nx)``.
    filtered : list of :class:`~numpy.ndarray` of float64
        :math:`\Delta m` of each of them, in the same order, NaN in the pixels never
        observed. Each of shape ``(ny, nx)``.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.
    n_bins : int
        Number of bins. Defaults to ``8``.
    ell_max : float
        Upper edge of the last bin. Defaults to ``30000``, about 0.4 arcmin.

    Returns
    -------
    :class:`TransferFunction`

    Raises
    ------
    ValueError
        If ``skies`` and ``filtered`` are empty or have not the same length, or if the
        window is so small that :math:`\pi / r` is above ``ell_max``.
    """
    if not skies or len(skies) != len(filtered):
        raise ValueError(
            f"`skies` and `filtered` must have the same length, at least 1, got "
            f"{len(skies)} and {len(filtered)}."
        )

    # the window: inside the map, and before the first pixel never observed
    theta = _distance_from_center(geometry)
    edge = min(geometry.nx, geometry.ny) * geometry.pixel_size / 60 / 2
    seen = np.all(np.isfinite(filtered), axis=0)
    radius = _WINDOW_MARGIN * min(edge, theta[~seen].min(initial=np.inf))
    window = _window(geometry, radius)

    ell_min = np.pi / np.deg2rad(radius / 60) if radius > 0 else np.inf
    if ell_min >= ell_max:
        raise ValueError(
            f"The window has a radius of {radius:.2g} arcmin, down to ell = "
            f"{ell_min:.0f}, above `ell_max` = {ell_max:g}: is there a hole in the "
            "center of the map?"
        )
    ell_edges = np.geomspace(ell_min, ell_max, n_bins + 1)

    # ell = 2 pi |k| of every Fourier mode, with k in cycles per radian, and its bin: 0
    # below the first edge, n_bins + 1 above the last
    step = np.deg2rad(geometry.pixel_size / 3600)  # arcsec -> rad
    kx, ky = np.meshgrid(
        np.fft.fftfreq(geometry.nx, step), np.fft.fftfreq(geometry.ny, step)
    )
    bins = np.digitize(2 * np.pi * np.hypot(kx, ky), ell_edges).ravel()

    # one row per sky, one column per bin
    num = np.empty((len(skies), n_bins))
    den = np.empty((len(skies), n_bins))
    for i, (sky, delta_map) in enumerate(zip(skies, filtered, strict=True)):
        s = _windowed_fft(sky, window)
        m = _windowed_fft(delta_map, window)
        cross = (m * np.conj(s)).real  # what comes out like the input
        power = np.abs(s) ** 2  # what was put in
        num[i] = np.bincount(bins, cross.ravel(), minlength=n_bins + 2)[1:-1]
        den[i] = np.bincount(bins, power.ravel(), minlength=n_bins + 2)[1:-1]

    # NaN in a bin without modes
    den[den == 0] = np.nan
    values = num.sum(axis=0) / den.sum(axis=0)
    errors = np.full(n_bins, np.nan)
    if len(skies) > 1:
        errors = (num / den).std(axis=0, ddof=1) / np.sqrt(len(skies))

    return TransferFunction(
        ell_edges=ell_edges,
        values=values,
        errors=errors,
        radius=float(radius),
        n_skies=len(skies),
    )


def _window(geometry: MapGeometry, radius: float) -> NDArray[np.float64]:
    r"""
    Weight of every pixel, :math:`\cos^2(\pi \theta / 2 r)` within :math:`r`, 0 outside.

    Without it the edge of the map would be a step, with power at every scale.

    Parameters
    ----------
    geometry : :class:`~tolomeo.map.MapGeometry`
        Map grid.
    radius : float
        :math:`r`, in arcmin.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        From 0 to 1. Shape ``(ny, nx)``.
    """
    theta = _distance_from_center(geometry)
    return np.where(theta < radius, np.cos(np.pi * theta / (2 * radius)) ** 2, 0.0)


def _windowed_fft(
    image: NDArray[np.float64], window: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """
    Fourier transform of a map without its weighted mean, times the window.

    Parameters
    ----------
    image : :class:`~numpy.ndarray` of float64
        The map; its NaN count as 0. Shape ``(ny, nx)``.
    window : :class:`~numpy.ndarray` of float64
        From :func:`_window`. Shape ``(ny, nx)``.

    Returns
    -------
    :class:`~numpy.ndarray` of complex128
        In the order of :func:`numpy.fft.fft2`. Shape ``(ny, nx)``.
    """
    image = np.nan_to_num(image)
    mean = (image * window).sum() / window.sum()
    return np.fft.fft2((image - mean) * window)
