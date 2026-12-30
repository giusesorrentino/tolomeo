import re
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Literal

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.stats import mad_std
from astropy.visualization import simple_norm
from astropy.wcs import WCS
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
from mpl_toolkits.axes_grid1 import make_axes_locatable
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from .._lib.units import _FWHM2SIGMA, _to_unit
from .._typing import PlotCoords, TemperatureType
from ..calibration._gain import Beam
from ..mapmaking import MapResult

__all__ = ["plot_map", "plot_overlay"]


STYLE_FILE = Path(__file__).resolve().parent / "resources" / "default.mplstyle"

# from https://gist.github.com/zonca/6515744
CMB_RGB_FILE = (
    Path(__file__).resolve().parent / "resources" / "Planck_Parchment_RGB.txt"
)

# levels of the contours of `plot_map`, as fractions of the peak of the pixels shown
_CONTOUR_FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)

# levels of the contours of the SNR: 3 sigma, then each one twice the one before
_SNR_CONTOURS = 3 * 2 ** np.arange(12)

# characters that LaTeX treats as special, escaped in a unit that astropy cannot read
_LATEX_SPECIAL = re.compile(r"([_%&#$])")


@lru_cache(maxsize=1)
def _cmb_cmap() -> ListedColormap:
    """Planck "parchment" colormap of the CMB maps, read once from ``resources``."""
    return ListedColormap(np.loadtxt(CMB_RGB_FILE) / 255.0, name="cmb")


def _get_cmap(name: str) -> Colormap:
    """``"cmb"`` is the Planck colormap; any other name is a matplotlib colormap."""
    return _cmb_cmap() if name == "cmb" else plt.get_cmap(name)


# labels of the colorbar of the fields without a unit
_FIELD_LABELS = {"hits": "Hits", "snr": "SNR"}


def _colorbar_label(
    unit: str | None, temperature_type: TemperatureType | None = None
) -> str:
    r"""
    Label of the colorbar of a map in ``unit``.

    Parameters
    ----------
    unit : str or None
        Unit of the map, a FITS unit string as in :class:`~tolomeo.mapmaking.MapResult`;
        None if it is not known.
    temperature_type : {"antenna", "brightness", "cmb"} or None, optional
        Temperature scale of the map, as in :class:`~tolomeo.mapmaking.MapResult`; None is
        ``"antenna"``, the scale of the calibration on the skydips. Used only for a
        temperature. Defaults to ``None``.

    Returns
    -------
    str
        For a temperature, its scale: "Antenna Temperature" and "Brightness
        Temperature" with the unit in Rayleigh-Jeans (``_RJ``), "Temperature" with
        the unit of the CMB (``_CMB``, a thermodynamic temperature, a difference from
        that of the CMB). "Surface brightness" for a flux density over a solid
        angle (``Jy/beam``, ``Jy/sr``, ``Jy/pixel``), "Phase" for an angle and
        "Signal" for any other unit. The unit follows in LaTeX, for
        example ``"Antenna Temperature [$\mathrm{mK}_\mathrm{RJ}$]"``. Without a unit
        it is ``"Signal [arbitrary units]"``; a unit that astropy cannot read is
        shown as it is.
    """
    if unit is None:
        return "Signal [arbitrary units]"
    try:
        parsed = u.Unit(unit, format="fits")
    except ValueError:
        escaped = _LATEX_SPECIAL.sub(r"\\\1", unit)
        return f"Signal [{escaped}]"

    # astropy writes the unit in math mode, for example "$\mathrm{mJy\,beam^{-1}}$"
    symbol = parsed.to_string("latex_inline").strip("$")
    if parsed.physical_type == "temperature":
        if temperature_type is None or temperature_type == "antenna":
            return rf"Antenna Temperature [${symbol}_\mathrm{{RJ}}$]"
        if temperature_type == "brightness":
            return rf"Brightness Temperature [${symbol}_\mathrm{{RJ}}$]"
        if temperature_type == "cmb":
            return rf"Temperature [${symbol}_\mathrm{{CMB}}$]"
    if parsed.physical_type == "angle":
        return rf"Phase [${symbol}$]"
    # a flux density over a solid angle: the beam, a steradian or a pixel
    if any(parsed.is_equivalent(u.Jy / area) for area in (u.beam, u.sr, u.pix)):
        return rf"Surface brightness [${symbol}$]"
    return rf"Signal [${symbol}$]"


def _contour_levels(
    data: NDArray[np.float64],
    field: Literal["image", "error", "weights", "hits", "snr"],
    contour: Literal[True] | Sequence[float],
) -> NDArray[np.float64]:
    """
    Levels of the contours of ``data``, sorted, only the ones below its peak.

    The colors of the contours go from the first level to the last: with levels above
    the peak, those that are drawn would all have almost the same color.

    Parameters
    ----------
    data : :class:`~numpy.ndarray` of float64
        The values, as from :func:`_field_data`: NaN in the pixels not shown. Shape
        ``(ny, nx)``.
    field : {"image", "error", "weights", "hits", "snr"}
        What ``data`` is.
    contour : True or sequence of float
        True for the levels of ``field``: ``_SNR_CONTOURS`` for the ``"snr"``,
        ``_CONTOUR_FRACTIONS`` of the peak for the others. A sequence gives the levels,
        in any order, in the units of ``data``.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The levels, in increasing order; empty if none is below the peak.
    """
    peak = np.nanmax(data)

    if contour is not True:
        levels = np.sort(contour)
    elif field == "snr":
        levels = _SNR_CONTOURS
    else:
        levels = peak * np.asarray(_CONTOUR_FRACTIONS)

    return levels[levels < peak]


def _smooth(
    image: NDArray[np.float64], weights: NDArray[np.float64], sigma: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""
    Smooth a map with a round Gaussian, without the pixels that have no weight.

    Every pixel becomes the weighted mean of the ones around it,

    .. math::

        s_p = \frac{\sum_q g_{pq}\, w_q\, m_q}{\sum_q g_{pq}\, w_q},
        \qquad
        \sigma_{s,p} = \frac{\sqrt{\sum_q g_{pq}^2\, w_q}}{\sum_q g_{pq}\, w_q},

    with :math:`m` the ``image``, :math:`w` the ``weights`` and :math:`g` the Gaussian.
    The denominator keeps a constant map constant, also at the edges and around the
    holes. The square of a Gaussian of unit sum is again a Gaussian, of width
    :math:`\sigma / \sqrt{2}`, over :math:`4 \pi \sigma^2`.

    Parameters
    ----------
    image : :class:`~numpy.ndarray` of float64
        The map. Its value does not matter where ``weights`` is 0: it can be NaN.
        Shape ``(ny, nx)``.
    weights : :class:`~numpy.ndarray` of float64
        Inverse of the variance of every pixel, 0 for the pixels to leave out. Finite.
        Shape ``(ny, nx)``.
    sigma : float
        Standard deviation of the Gaussian, in pixels.

    Returns
    -------
    smoothed : :class:`~numpy.ndarray` of float64
        :math:`s_p`, NaN where ``weights`` is 0. Shape ``(ny, nx)``.
    error : :class:`~numpy.ndarray` of float64
        :math:`\sigma_{s,p}`, the error of ``smoothed`` if the noise of the pixels were
        independent, NaN where ``weights`` is 0. It has a meaning only if ``weights`` is
        the inverse of the variance, not just proportional to it. Shape ``(ny, nx)``.
    """
    # a NaN would spread to all the pixels around it, even with a weight of 0
    used = weights > 0
    image = np.where(used, image, 0.0)

    num = gaussian_filter(weights * image, sigma, mode="constant")
    den = gaussian_filter(weights, sigma, mode="constant")
    smoothed = np.divide(num, den, where=used, out=np.full_like(num, np.nan))

    # the sum of g**2 * weights: g**2 is a narrower Gaussian
    num_var = gaussian_filter(weights, sigma / np.sqrt(2), mode="constant")
    num_var /= 4 * np.pi * sigma**2
    error = np.divide(np.sqrt(num_var), den, where=used, out=np.full_like(num, np.nan))

    return smoothed, error


def _field_data(
    result: MapResult,
    field: Literal["image", "error", "weights", "hits", "snr"],
    min_hits_frac: float,
    offset: Literal["median"] | float | None,
    smooth: float | str | u.Quantity | None,
) -> NDArray[np.float64]:
    """
    Values of ``field`` as :func:`plot_map` and :func:`plot_overlay` draw them.

    In order: only the pixels with enough hits are kept, the map is smoothed, the
    ``offset`` is subtracted, and for the ``"snr"`` the result is divided by its error
    (see the Notes of :func:`plot_map`).

    Parameters
    ----------
    result : :class:`~tolomeo.mapmaking.MapResult`
        The map.
    field : {"image", "error", "weights", "hits", "snr"}
        One of the maps of ``result``, or ``"snr"``, the ``image`` over the ``error``.
    min_hits_frac : float
        Fraction, from 0 to 1, of the largest number of hits that a pixel needs to be
        shown.
    offset : "median", float or None
        Value subtracted from the ``"image"`` and from the one of the ``"snr"``:
        ``"median"`` for the median of the pixels shown, a number, or None for nothing.
        Not used for the other fields.
    smooth : float, str, :class:`~astropy.units.Quantity` or None
        FWHM of the Gaussian that smooths the map. A number is in arcsec. None for no
        smoothing.

    Returns
    -------
    :class:`~numpy.ndarray` of float64
        The values, in the unit of ``field``, NaN in the pixels not shown. Shape
        ``(ny, nx)``.

    Raises
    ------
    ValueError
        If ``result`` does not have ``field`` (for ``"snr"``, the ``error``), if
        ``min_hits_frac`` is not between 0 and 1, if no pixel shown has a finite value,
        or if ``smooth`` is not positive or is given with a ``field`` that is not the
        ``"image"`` or the ``"snr"``.
    """
    if smooth is not None:
        if field not in ("image", "snr"):
            raise ValueError(
                "`smooth` is only for the 'image' and the 'snr': `field` cannot be "
                f"{field!r}."
            )
        smooth = _to_unit(smooth, u.arcsec)
        if not 0 < smooth < np.inf:
            raise ValueError(f"`smooth` must be positive, got {smooth} arcsec.")

    # None if it was not computed
    needed = "error" if field == "snr" else field
    if getattr(result, needed) is None:
        raise ValueError(f"The map has no `{needed}`: `field` cannot be {field!r}.")
    data = result.image if field == "snr" else getattr(result, field)

    hits = result.hits
    if not 0.0 <= min_hits_frac <= 1.0:
        raise ValueError(
            f"`min_hits_frac` must be between 0 and 1, got {min_hits_frac}."
        )
    # pixels shown: observed, with at least `min_hits_frac` of the largest number of hits
    # (the edges of the scan, with few samples, are very noisy)
    good = (hits > 0) & (hits >= min_hits_frac * hits.max())

    if not np.isfinite(data[good]).any():
        raise ValueError(
            "No pixel to show: none with at least `min_hits_frac` = "
            f"{min_hits_frac} of the largest number of hits has a finite value."
        )

    data = np.where(good, data, np.nan)

    if smooth is not None:
        if result.error is None:
            weights = np.where(good, result.hits, 0.0)
        else:
            used = good & (result.error > 0)
            weights = np.divide(
                1, result.error**2, where=used, out=np.zeros_like(result.error)
            )

        sigma = _FWHM2SIGMA * smooth / result.geometry.pixel_size
        data, smooth_error = _smooth(result.image, weights, sigma)

    # the zero of the map is not fixed by the GLS (a constant added to the whole map does
    # not change the cleaned TOD): set it to the median of the observed pixels, or to a
    # given value
    if field in ("image", "snr"):
        if offset == "median":
            data = data - np.nanmedian(data[good])
        elif offset is not None:
            data = data - offset

    if field == "snr":
        data = np.divide(
            data,
            result.error if smooth is None else smooth_error,
            where=good,
            out=np.full_like(data, np.nan),
        )

        # the noise is correlated between the pixels: its scatter gives the real error
        if smooth is not None:
            data /= mad_std(data, ignore_nan=True)

    return data


def plot_map(
    result: MapResult,
    field: Literal["image", "error", "weights", "hits", "snr"] = "image",
    percentiles: tuple[float, float] | None = None,
    min_hits_frac: float = 0.1,
    vmin: float | None = None,
    vmax: float | None = None,
    coords: PlotCoords = "offset",
    cmap: str = "afmhot",
    label: str | None = None,
    offset: Literal["median"] | float | None = "median",
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    crop: bool = True,
    contour: bool | Sequence[float] = False,
    beam: float | tuple[float, float, float] | Beam | None = None,
    beam_color: str = "yellow",
    smooth: float | str | u.Quantity | None = None,
) -> Figure:
    r"""
    Plot a map, with its colorbar.

    Only the pixels observed with at least ``min_hits_frac`` of the largest number of
    hits are shown, the others are grey: the edges of a scan, with few samples, are very
    noisy. The figure is drawn with the style of ``resources/default.mplstyle``, which
    needs LaTeX.

    Parameters
    ----------
    result : :class:`~tolomeo.mapmaking.MapResult`
        The map to plot.
    field : {"image", "error", "weights", "hits", "snr"}, optional
        What to plot: one of the maps of ``result``, or ``"snr"``, the ``image`` (after
        ``offset``) divided by the ``error``. On the large scales the latter is too
        high: the ``error`` does not have the noise common to the detectors (see
        :func:`~tolomeo.mapmaking.gls_map`). The ``"weights"`` are only proportional to
        the inverse of the variance: compare them between pixels, but do not read an
        error from them. Defaults to ``"image"``.
    percentiles : 2-tuple of float, optional
        Lower and upper percentile of the pixels shown that give the limits of the
        colour scale, for example ``(1, 99.5)``. Not used for a limit given with
        ``vmin`` or ``vmax``. Defaults to ``None``: the minimum and the maximum.
    min_hits_frac : float, optional
        Fraction, from 0 to 1, of the largest number of hits that a pixel needs to be
        shown. Defaults to ``0.1``.
    vmin, vmax : float, optional
        Limits of the colour scale, in the units of the map after ``offset``. Each one
        replaces the limit from ``percentiles``. Defaults to ``None``.
    coords : :class:`~tolomeo._typing.PlotCoords`, optional
        ``"offset"``: offsets from the centre of the projection, in arcmin.
        ``"world"``: right ascension and declination, from the WCS of the map; only
        for a map in the ``"radec"`` frame (``"offset"`` for an ``"azel"`` one).
        ``"pixel"`` is not implemented yet. Defaults to ``"offset"``.
    cmap : str, optional
        Name of a matplotlib colormap, or ``"cmb"`` for the Planck colormap of the CMB.
        The latter is diverging: unless both ``vmin`` and ``vmax`` are given, the
        colour scale is symmetric around zero. Defaults to ``"afmhot"``.
    label : str, optional
        Label of the colorbar. Defaults to ``None``: built from the unit of the map,
        for a temperature with its scale (``temperature_type``: "Antenna
        Temperature", "Brightness Temperature", or "Temperature" in ``K_CMB``),
        "Phase" for an angle, "Surface brightness" for ``Jy/beam``, ``Jy/sr`` and
        ``Jy/pixel`` and "Signal" for any other unit, followed by the unit; "Signal
        [arbitrary units]" without a unit. For the other fields: "Error" with
        the same unit, "Weight" with one over its square (only proportional to it), "Hits"
        and "SNR".
    offset : "median", float or None, optional
        Value subtracted from the map, whose zero the GLS does not fix: ``"median"``
        for the median of the pixels shown, a number, or None to plot the map as it
        is. Used only for the ``"image"`` and the ``"snr"``. Defaults to ``"median"``.
    xlim, ylim : 2-tuple of float, optional
        Limits of the axes, in arcmin with ``"offset"`` and in pixels with
        ``"world"`` (the image is drawn in pixel coordinates). A limit given here is
        kept also with ``crop``. Defaults to ``None``: the whole map, or the box of
        ``crop``.
    crop : bool, optional
        Set the limits not given in ``xlim`` and ``ylim`` to the smallest box that
        holds all the pixels shown, so that no grey border is left on its four sides;
        the rounded corners of the observed area stay grey. Defaults to ``True``.
    contour : bool or sequence of float, optional
        Draw contours. True puts them at 3, 6, 12, 24, ... (each one twice the one
        before) for the ``"snr"``, and at 10, 30, 50, 70 and 90 percent of the peak of the
        pixels shown for the other fields. A sequence gives the levels, in any order, in
        the units of the figure (after ``offset``); the negative ones are dashed. The
        levels above the peak are not drawn. Defaults to ``False``.
    beam : float, tuple of 3 float, Beam or None, optional
        Beam to draw, as a hatched ellipse at its half maximum, in the lower left
        corner of the limits of the figure (it does not follow limits changed
        afterwards). A number is the FWHM of a round beam, in arcsec; a tuple is
        ``(fwhm_major, fwhm_minor, angle)``, in arcsec and degrees, with the angle of
        the major axis from the x axis of the map towards the y axis. A
        :class:`~tolomeo.calibration.Beam`, the ``beam`` of an
        :class:`~tolomeo.calibration.AntennaGain` (for example the one of a gain
        file, from :func:`~tolomeo.io.read_gain`), is drawn at the half maximum of the
        whole beam, halo included (its ``effective_fwhm``), with the angle of its
        core: with a halo the core alone is narrower than the resolution. Defaults to
        ``None``: no beam.
    beam_color : str, optional
        Colour of the beam, any colour of matplotlib: one that stands out on the
        colour of zero in ``cmap``, where the beam is drawn. Defaults to
        ``"yellow"``, for the dark zero of ``"afmhot"``.
    smooth : float, str or :class:`~astropy.units.Quantity`, optional
        FWHM of the round Gaussian that smooths the map before ``offset``, to bring out
        the extended emission. A number is in arcsec; ``"1 arcmin"`` or a quantity is
        converted to arcsec. It is the width of the Gaussian, not the final resolution,
        which is ``sqrt(fwhm_beam**2 + smooth**2)``: ``beam`` is the one of the map before
        the smoothing, and is drawn with the final resolution. Only for the ``"image"``
        and the ``"snr"`` (see Notes). In a map in ``Jy/beam`` the values stay per beam
        of the map before the smoothing. Defaults to ``None``: no smoothing.

    Returns
    -------
    :class:`~matplotlib.figure.Figure`
        The figure, with the map and its colorbar as its two axes.

    Raises
    ------
    ValueError
        If ``field`` is not valid or ``result`` does not have it (for ``"snr"``, the
        ``error``), if ``coords`` is not valid or is ``"world"`` for a map in the ``"azel"``
        frame, if ``min_hits_frac`` is not between 0 and 1, if no pixel shown has a
        finite value, or if ``smooth`` is not positive or is given with a ``field`` that
        is not the ``"image"`` or the ``"snr"``.
    NotImplementedError
        If ``coords`` is ``"pixel"``.

    Notes
    -----
    With ``smooth`` every pixel is the mean of the pixels shown around it, weighted with
    the Gaussian and with the inverse of their variance (their ``hits``, for a map
    without an ``error``). The ``"snr"`` is not the smoothed ratio, but the smoothed
    image :math:`s_p` over its own error:

    .. math::

        \mathrm{SNR}_p = \frac{s_p}{f\,\sigma_{s,p}},

    where :math:`\sigma_{s,p}` is the error for independent pixels (see
    :func:`~tolomeo.plotting._map._smooth`). The noise of a map is correlated between
    the pixels, and on the large scales it is higher than that: :math:`f` is the robust
    standard deviation of :math:`s_p / \sigma_{s,p}` over the pixels shown, so that the
    SNR of the noise has a standard deviation of 1. Emission that fills a large part of
    the map raises :math:`f`, and the SNR is then too low.
    """
    if field not in ("image", "error", "weights", "hits", "snr"):
        raise ValueError(
            "`field` must be 'image', 'error', 'weights', 'hits' or 'snr', "
            f"got {field!r}."
        )
    if coords not in ("offset", "world", "pixel"):
        raise ValueError(
            f"`coords` must be 'offset', 'world' or 'pixel', got {coords!r}."
        )

    # the WCS of an azel map has linear axes (azimuth and elevation offsets), not RA
    # and Dec
    if coords == "world" and result.geometry.frame == "azel":
        raise ValueError(
            "An azel map has no RA and Dec: use coords='offset' instead of 'world'."
        )

    if label is None:
        label = _colorbar_label(result.unit, result.temperature_type)
        # the unit of the image, as "[$...$]" or as "[text]" when it is not known
        unit = label.partition("[")[2].removesuffix("]")
        if field == "error":
            label = f"Error [{unit}]"
        elif field == "weights":
            known = unit.startswith("$")
            weight_unit = rf"$\propto 1/({unit.strip('$')})^2$" if known else unit
            label = f"Weight [{weight_unit}]"
        elif field != "image":
            label = _FIELD_LABELS[field]

    data = _field_data(result, field, min_hits_frac, offset, smooth)
    geometry = result.geometry

    # create the figure before the style context: the first pyplot figure of a
    # Jupyter session turns interactive mode on, and the context would switch it
    # off again on exit, so later figures would no longer be shown
    fig = plt.figure(figsize=(6.5, 6.5))

    with plt.style.context(STYLE_FILE):
        if coords == "world":
            # WCSAxes: the image is drawn in pixels, the axes show RA and Dec
            ax = fig.add_subplot(projection=geometry.to_wcs())
            extent = None
        elif coords == "offset":
            # offsets from the projection center, in arcmin; extent takes the outer
            # pixel edges, and the pixelization spans -n * step / 2 to +n * step / 2
            ax = fig.add_subplot()
            half_x = geometry.nx * geometry.pixel_size / 2 / 60
            half_y = geometry.ny * geometry.pixel_size / 2 / 60
            extent = (-half_x, half_x, -half_y, half_y)
        elif coords == "pixel":
            raise NotImplementedError()

        colormap = _get_cmap(cmap).with_extremes(bad="lightgray")

        # None lets imshow use the minimum and maximum of the observed pixels
        lo = hi = None
        if percentiles is not None and (vmin is None or vmax is None):
            lo, hi = np.nanpercentile(data, percentiles)

        if vmax is not None:
            hi = vmax
        if vmin is not None:
            lo = vmin

        # the cmb colormap is diverging: unless both limits are given, center it on zero
        # (symmetric around the one given, or around the largest of |lo| and |hi|)
        if cmap == "cmb" and (vmin is None or vmax is None):
            if vmax is not None:
                half = abs(vmax)
            elif vmin is not None:
                half = abs(vmin)
            else:
                lo = np.nanmin(data) if lo is None else lo
                hi = np.nanmax(data) if hi is None else hi
                half = max(abs(lo), abs(hi))
            lo, hi = -half, half

        im = ax.imshow(data, cmap=colormap, extent=extent, vmax=hi, vmin=lo)

        # contours, none if they are all above the peak of the pixels shown. Same extent
        # and origin as imshow, so the lines sit on the pixels; with "world" both are
        # drawn in pixel coordinates
        if contour is not False:
            levels = _contour_levels(data, field, contour)

            if levels.size > 0:
                ax.contour(
                    np.ma.masked_invalid(data),
                    levels=levels,
                    colors="k",
                    linewidths=0.6,
                    extent=extent,
                    origin="image",
                )

        if coords == "world":
            ax.coords[0].set_axislabel("RA")
            ax.coords[1].set_axislabel("Dec")
            # astropy picks the label syntax from text.usetex at draw time, which is
            # after the style context has closed; these separators work either way
            ax.coords[0].set_separator(
                (r"$^\mathrm{h}$", r"$^\mathrm{m}$", r"$^\mathrm{s}$")
            )
            ax.coords[1].set_separator((r"$^\circ$", r"$'$", r"$''$"))
        else:
            ax.set_xlabel(r"$\Delta x$ [arcmin]")
            ax.set_ylabel(r"$\Delta y$ [arcmin]")

        # limits in the units of the axes: arcmin for "offset", pixels for "world"
        # (WCSAxes draws the image in pixel coordinates). With crop, a limit not given
        # is the box of the pixels shown, at their outer edges
        if crop:
            # (row, column) = (iy, ix) of every pixel shown: finite after `good`
            shown = np.argwhere(np.isfinite(data))
            iy_min, ix_min = shown.min(axis=0)
            iy_max, ix_max = shown.max(axis=0)

            if coords == "world":
                # pixel i spans i - 0.5 to i + 0.5
                crop_x = (ix_min - 0.5, ix_max + 0.5)
                crop_y = (iy_min - 0.5, iy_max + 0.5)
            else:
                # the left edge of pixel i is at (i - n / 2) * pixel_size
                step = geometry.pixel_size / 60  # arcmin
                crop_x = (
                    (ix_min - geometry.nx / 2) * step,
                    (ix_max + 1 - geometry.nx / 2) * step,
                )
                crop_y = (
                    (iy_min - geometry.ny / 2) * step,
                    (iy_max + 1 - geometry.ny / 2) * step,
                )

            xlim = crop_x if xlim is None else xlim
            ylim = crop_y if ylim is None else ylim

        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)

        if beam is not None:
            if isinstance(beam, Beam):  # the whole beam, at its half maximum
                beam = (*beam.effective_fwhm, beam.angle)
            if isinstance(beam, (int, float)):
                beam = (beam, beam, 0.0)

            factor = 60 if coords == "offset" else geometry.pixel_size

            # the smoothing widens both axes, in quadrature
            widening = 0.0 if smooth is None else _to_unit(smooth, u.arcsec)
            fwhm_major = np.hypot(beam[0], widening) / factor
            fwhm_minor = np.hypot(beam[1], widening) / factor
            angle = beam[2]

            # in the lower left corner of the final limits
            x_lim = ax.get_xlim()
            y_lim = ax.get_ylim()
            x0 = x_lim[0] + 0.16 * (x_lim[1] - x_lim[0])
            y0 = y_lim[0] + 0.16 * (y_lim[1] - y_lim[0])

            ellipse = Ellipse(
                xy=(x0, y0),
                width=fwhm_major,
                height=fwhm_minor,
                angle=angle,
                facecolor="none",
                edgecolor=beam_color,
                hatch="//////",
                linewidth=1,
                zorder=10,
            )

            ax.add_patch(ellipse)

        # without axes_class the colorbar axis would be a WCSAxes too
        cax = make_axes_locatable(ax).append_axes(
            "right", size="5%", pad=0.1, axes_class=Axes
        )
        cb = fig.colorbar(im, cax=cax, label=label)
        cb.ax.tick_params(direction="out")

        return fig


def plot_overlay(
    result: MapResult,
    background: str | Path,
    field: Literal["image", "snr"] = "snr",
    contour: Literal[True] | Sequence[float] = True,
    smooth: float | str | u.Quantity | None = None,
    min_hits_frac: float = 0.1,
    cmap: str = "autumn",
) -> Figure:
    """
    Contours of a map on an image of the same field, for example an optical one.

    The axes are those of the image, and the contours are moved on it with the WCS of
    the two: the image can have any center, pixel size, projection and celestial
    coordinates. The figure is drawn with the style of
    ``resources/default.mplstyle``, which needs LaTeX.

    Parameters
    ----------
    result : :class:`~tolomeo.mapmaking.MapResult`
        The map of the contours, in the ``"radec"`` frame.
    background : str or :class:`~pathlib.Path`
        FITS file of the image, with its data and its celestial WCS in the first HDU.
        Its axes of length 1, as the frequency of a radio image, are left out.
    field : {"image", "snr"}, optional
        What the contours show: the ``image`` of ``result``, or the ``"snr"``, the
        ``image`` over the ``error``. Both without their median, as in
        :func:`plot_map`. Defaults to ``"snr"``.
    contour : True or sequence of float, optional
        Levels of the contours, as in :func:`plot_map`: True puts them at 3, 6, 12, 24,
        ... for the ``"snr"``, and at 10, 30, 50, 70 and 90 percent of the peak for the
        ``"image"``. A sequence gives the levels, in any order, in the units of ``field``.
        The levels above the peak are not drawn. Defaults to ``True``.
    smooth : float, str or :class:`~astropy.units.Quantity`, optional
        FWHM of the round Gaussian that smooths the map before the contours, as in
        :func:`plot_map`. A number is in arcsec. Defaults to ``None``: no smoothing.
    min_hits_frac : float, optional
        Fraction, from 0 to 1, of the largest number of hits that a pixel of the map
        needs to be used. Defaults to ``0.1``.
    cmap : str, optional
        Colormap of the contours, from the lowest level to the highest: a name of
        matplotlib, or ``"cmb"``. The image is always in gray. Defaults to
        ``"autumn"``.

    Returns
    -------
    :class:`~matplotlib.figure.Figure`
        The figure, with the image and the contours in its only axes.

    Raises
    ------
    ValueError
        If the map is in the ``"azel"`` frame, which has no right ascension and
        declination, if ``field`` is not valid or ``result`` does not have it (for
        ``"snr"``, the ``error``), if ``min_hits_frac`` is not between 0 and 1, if no
        pixel used has a finite value, if ``smooth`` is not positive, if no level of
        ``contour`` is below the peak, or if the image does not have two axes.
    """
    geometry = result.geometry
    if geometry.frame == "azel":
        raise ValueError(
            "An azel map has no RA and Dec: it cannot be drawn on an image of the sky."
        )

    if field not in ("image", "snr"):
        raise ValueError(f"`field` must be 'image' or 'snr', got {field!r}.")

    with fits.open(background) as hdul:
        background_img = hdul[0].data.astype(float)
        background_wcs = WCS(hdul[0].header).celestial

    background_img = np.squeeze(background_img)

    if background_img.ndim != 2:
        raise ValueError(
            f"The image of {background} must have two axes: its shape is "
            f"{background_img.shape}, without the axes of length 1."
        )

    data = _field_data(result, field, min_hits_frac, "median", smooth)

    levels = _contour_levels(data, field, contour)

    if levels.size == 0:
        raise ValueError(
            f"No contour to draw: the peak of the {field!r} is {np.nanmax(data):.3g}, "
            "below all the levels of `contour`."
        )

    fig = plt.figure(figsize=(6.5, 6.5))
    with plt.style.context(STYLE_FILE):
        ax = fig.add_subplot(projection=background_wcs)
        norm = simple_norm(background_img, "asinh", percent=99.5)
        ax.imshow(background_img, origin="lower", cmap="gray", norm=norm)
        ax.contour(
            data,
            levels=levels,
            cmap=_get_cmap(cmap),
            linewidths=1,
            transform=ax.get_transform(geometry.to_wcs()),
        )

        # after the contours, which widen the axes: the outer edges of the image
        ny, nx = background_img.shape
        ax.set(xlim=(-0.5, nx - 0.5), ylim=(-0.5, ny - 0.5))

        # an image in Galactic coordinates keeps the labels of astropy
        if background_wcs.wcs.lngtyp == "RA":
            ax.coords[0].set_axislabel("RA")
            ax.coords[1].set_axislabel("Dec")
            # the same separators as in `plot_map`
            ax.coords[0].set_separator(
                (r"$^\mathrm{h}$", r"$^\mathrm{m}$", r"$^\mathrm{s}$")
            )
            ax.coords[1].set_separator((r"$^\circ$", r"$'$", r"$''$"))

        # white, to be seen on a dark sky
        for coord in ax.coords:
            coord.set_ticks(color="white")

    return fig
