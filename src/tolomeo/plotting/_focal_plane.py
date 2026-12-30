from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import RegularPolygon
from matplotlib.typing import LegendLocType
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from .._lib.units import _ARCMIN_PER_RAD, _ARCSEC_PER_RAD, _to_unit
from ..beammap import BeamMap, ChannelFlag
from ..beammap._beammap import _DUPLICATE_RADIUS

__all__ = ["plot_focal_plane"]

STYLE_FILE = Path(__file__).resolve().parent / "resources" / "default.mplstyle"

# good channels in blue, flagged ones in red, a pair that stays distinct for the
# colour-blind; the reason of a flag is in the shape of its marker. A good channel
# with a copy (DUPLICATE) on it is orange, distinct from both
_GOOD = "#2a78d6"
_COPY = "#e8871e"
_BAD = "#d62728"

# label, marker and note of every reason. A reason without marker is only counted,
# and the note in the legend says why: a failed fit has no position, a copy sits on
# the channel it copies
_REASONS = {
    ChannelFlag.FIT_FAILED: ("fit failed", None, "no position"),
    ChannelFlag.LOW_SNR: ("low S/N", {"marker": "x", "color": _BAD}, None),
    ChannelFlag.DUPLICATE: ("duplicate", None, "copies, not shown"),
    ChannelFlag.AT_EDGE: ("at the edge", {"marker": "^", "color": _BAD}, None),
    ChannelFlag.UNKNOWN: (
        "reason unknown",
        {"marker": "s", "facecolors": "none", "edgecolors": _BAD},
        None,
    ),
    ChannelFlag.FREQ_COLLISION: (
        "frequency collision",
        {"marker": "*", "color": _BAD},
        None,
    ),
}


def _hex_geometry(
    x: NDArray[np.float64], y: NDArray[np.float64], fallback_radius: float
) -> tuple[float, float]:
    r"""
    Size and orientation of the hexagons that tile the channels at ``(x, y)``.

    The channels sit on a hexagonal lattice: the cell of each is a hexagon with its
    flat sides towards the nearest channels. The pitch :math:`d` is the median
    distance to the nearest channel, and the circumradius of the cell is
    :math:`d / \sqrt{3}`. The orientation is the mean of the directions to the
    nearest channels modulo 60 degrees, the circular mean of 6 times their angles.

    Parameters
    ----------
    x, y : :class:`~numpy.ndarray` of float64
        Positions of the channels; NaN for a channel without one.
    fallback_radius : float
        Circumradius when the pitch cannot be measured (fewer than two positions).

    Returns
    -------
    radius : float
        Circumradius of the hexagons, in the units of ``x`` and ``y``.
    orientation : float
        Rotation of the hexagons, in radians, as for
        :class:`~matplotlib.patches.RegularPolygon`.
    """
    finite = np.isfinite(x) & np.isfinite(y)
    xy = np.column_stack((x[finite], y[finite]))
    if len(xy) < 2:
        return fallback_radius, 0.0

    dist = cdist(xy, xy)
    np.fill_diagonal(dist, np.inf)
    nn = np.argmin(dist, axis=1)
    d_nn = dist[np.arange(len(xy)), nn]
    pitch = float(np.median(d_nn))
    if not np.isfinite(pitch) or pitch <= 0:
        return fallback_radius, 0.0

    # circular mean modulo pi/3 of nearest-neighbor directions so flat hex edges
    # face adjacent channels
    close = d_nn < 1.2 * pitch
    delta = xy[nn[close]] - xy[close] if close.any() else xy[nn] - xy
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    orientation = float(
        np.arctan2(np.sin(6 * angles).sum(), np.cos(6 * angles).sum()) / 6
    )
    radius = pitch / np.sqrt(3)
    return radius, orientation


def plot_focal_plane(
    beammap: BeamMap,
    fov: float | str = 4,
    loc: LegendLocType | None = "best",
    good_only: bool = False,
    center: bool = True,
) -> Figure:
    """
    Positions of the channels of a beammap on the focal plane.

    The good channels are dots; the flagged ones get a marker per reason, on top of
    each other for a channel with more reasons. The legend counts the channels of every
    kind, and those outside the axes, which cover the field of view with a margin. A
    channel whose fit failed has no position: it is only counted. A duplicate is a
    copy of a channel that is kept, in the same place: it is only counted too, and a
    good channel with a copy is a dot of another colour.

    When ``good_only=True``, only the good channels are drawn, tiled as interlocking
    hexagons sized and oriented to match the array lattice.

    A beammap read from an old file only knows that a channel is bad
    (:attr:`~tolomeo.beammap.ChannelFlag.UNKNOWN`): its legend has only the good
    channels and those with an unknown reason. A new beammap always gives the
    reasons, and its legend leaves out the unknown one.

    Parameters
    ----------
    beammap : :class:`~tolomeo.beammap.BeamMap`
        Offsets and flags of the channels.
    fov : float or str, optional
        Diameter of the field of view, drawn as a dashed circle. A number is in
        arcmin. Defaults to ``4``.
    loc : str or pair of floats
        The location of the legend. The string locations place the legend at the
        corresponding position within the bounding box, which by default is
        the full axes area.
    good_only : bool, optional
        If ``True``, plot only good channels as tiling hexagons and omit flagged
        channels. Defaults to ``False``.
    center : bool, optional
        If ``True``, put the center of the array, the median position of the good
        channels, in the origin. It only moves what is drawn: the offsets of
        ``beammap`` do not change. If ``False``, draw the offsets as they are, from
        the boresight or from the reference channel. Defaults to ``True``.

    Returns
    -------
    :class:`~matplotlib.figure.Figure`
        Offset in azimuth on x and in elevation on y, in arcmin, as in the maps in the
        ``"azel"`` frame.
    """
    fov = _to_unit(fov, u.arcmin)
    lon = beammap.lon * _ARCMIN_PER_RAD
    lat = beammap.lat * _ARCMIN_PER_RAD
    flags = beammap.flags
    good = flags == 0

    # only for the drawing: the beammap keeps its offsets
    if center and np.isfinite(lon[good]).any():
        lon = lon - np.nanmedian(lon[good])
        lat = lat - np.nanmedian(lat[good])

    # the axes cover the field of view with a margin
    lim = 0.6 * fov

    with plt.style.context(STYLE_FILE):
        fig = plt.figure(figsize=(6.5, 6.5))
        ax = fig.add_subplot()

        ax.add_patch(
            plt.Circle((0, 0), fov / 2, color="0.6", fill=False, ls="--", lw=0.8)
        )
        ax.text(0.74 * fov / 2, 0.74 * fov / 2, "FOV", color="0.4", fontsize="small")

        if good_only:
            radius, orientation = _hex_geometry(lon[good], lat[good], 0.04 * fov)
            hexes = [
                RegularPolygon(
                    (x, y),
                    numVertices=6,
                    radius=radius,
                    orientation=orientation,
                )
                for x, y in zip(lon[good], lat[good], strict=True)
                if np.isfinite(x) and np.isfinite(y)
            ]
            collection = PatchCollection(
                hexes,
                facecolor=_GOOD,
                edgecolor="white",
                linewidth=0.8,
                zorder=2,
            )
            ax.add_collection(collection)
            handles = [
                Line2D(
                    [],
                    [],
                    ls="",
                    marker="h",
                    markersize=8,
                    markerfacecolor=_GOOD,
                    markeredgecolor="white",
                    markeredgewidth=0.8,
                    label=f"good: {good.sum()}",
                )
            ]
        else:
            # good channels with a copy, a duplicate closer than _DUPLICATE_RADIUS:
            # the copy is not drawn, the channel gets its own colour
            copies = (flags & ChannelFlag.DUPLICATE) != 0
            has_copy = np.zeros_like(good)
            if copies.any() and good.any():
                position = np.column_stack((beammap.lon, beammap.lat)) * _ARCSEC_PER_RAD
                near = cdist(position[good], position[copies]) < _DUPLICATE_RADIUS
                has_copy[good] = near.any(axis=1)
            alone = good & ~has_copy

            # channels outside are only counted (NaN gives False: a failed fit is not
            # outside)
            outside = (np.abs(lon) > lim) | (np.abs(lat) > lim)

            # good channels: dots with a white ring, so that close ones stay apart
            handles = [
                ax.scatter(
                    lon[alone],
                    lat[alone],
                    marker="o",
                    color=_GOOD,
                    zorder=2,
                    label=f"good: {alone.sum()}",
                )
            ]
            if has_copy.any():
                handles.append(
                    ax.scatter(
                        lon[has_copy],
                        lat[has_copy],
                        marker="o",
                        color=_COPY,
                        zorder=2,
                        label=f"good, with a copy: {has_copy.sum()}",
                    )
                )

            # flagged channels: one marker per reason. UNKNOWN is listed only if a
            # channel has it (an old file), and then the other reasons only if they
            # occur: an old file does not have them
            old_file = np.any((flags & ChannelFlag.UNKNOWN) != 0)
            for flag in ChannelFlag:
                mask = (flags & flag) != 0
                if not mask.any() and (flag is ChannelFlag.UNKNOWN or old_file):
                    continue
                name = flag.name.replace("_", " ").lower()  # LaTeX: no underscores
                label, style, note = _REASONS.get(flag, (name, None, "no position"))
                text = f"{label}: {mask.sum()}"
                if style is None:
                    handles.append(Line2D([], [], ls="", label=f"{text} ({note})"))
                    continue
                n_out = (mask & outside).sum()
                if n_out:
                    text += f" ({n_out} outside)"
                handles.append(
                    ax.scatter(
                        lon[mask],
                        lat[mask],
                        zorder=3,
                        label=text,
                        **style,
                    )
                )

        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$\Delta\mathrm{az}\,\cos(\mathrm{el})$ [arcmin]")
        ax.set_ylabel(r"$\Delta\mathrm{el}$ [arcmin]")
        # inside the axes, in the lower right corner, outside the field of view
        if loc is not None:
            ax.legend(handles=handles, loc=loc, handletextpad=0.3)

    return fig
