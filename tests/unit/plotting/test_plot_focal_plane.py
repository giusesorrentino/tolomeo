import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure

from tolomeo.beammap import BeamMap, ChannelFlag
from tolomeo.plotting import plot_focal_plane
from tolomeo.plotting._focal_plane import _hex_geometry

ARCMIN = np.deg2rad(1 / 60)

# -----------------------------------------------------------------------------
# plot_focal_plane
# -----------------------------------------------------------------------------


def test_plot_focal_plane_counts_every_reason():
    # Check the legend: a channel with two reasons counts for both, a failed fit
    # has no position, a channel outside the axes is counted as such, and the
    # unknown reason of the old files is left out.
    beammap = BeamMap(
        channel_ids=np.arange(5),
        flags=np.array(
            [0, 0, ChannelFlag.FIT_FAILED, ChannelFlag.LOW_SNR | ChannelFlag.AT_EDGE, 4]
        ),
        lat=np.array([0.0, 0.5, np.nan, 0.2, -1.0]) * ARCMIN,
        lon=np.array([0.0, -0.5, np.nan, 3.0, 1.0]) * ARCMIN,
    )

    fig = plot_focal_plane(beammap)

    assert isinstance(fig, Figure)
    texts = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
    assert "good: 2" in texts
    assert "fit failed: 1 (no position)" in texts
    assert "low S/N: 1 (1 outside)" in texts
    assert "at the edge: 1 (1 outside)" in texts
    assert "duplicate: 1 (copies, not shown)" in texts
    assert not any(text.startswith("reason unknown") for text in texts)

    plt.close(fig)


def test_plot_focal_plane_good_channel_with_a_copy():
    # Check that the copy is not drawn and that the good channel it copies has its own
    # legend entry: channel 1 is 0.01 arcsec from channel 0, channel 2 is alone.
    beammap = BeamMap(
        channel_ids=np.arange(3),
        flags=np.array([0, ChannelFlag.DUPLICATE, 0]),
        lat=np.array([0.0, 0.0, 0.5]) * ARCMIN,
        lon=np.array([0.0, 0.01 / 60, -0.5]) * ARCMIN,
    )

    fig = plot_focal_plane(beammap)

    ax = fig.axes[0]
    texts = [text.get_text() for text in ax.get_legend().get_texts()]
    assert "good: 1" in texts
    assert "good, with a copy: 1" in texts
    assert "duplicate: 1 (copies, not shown)" in texts
    drawn = sum(len(c.get_offsets()) for c in ax.collections)
    assert drawn == 2

    plt.close(fig)


def test_plot_focal_plane_old_file():
    # Check that the legend of a beammap from an old file has only the good
    # channels and those with an unknown reason.
    beammap = BeamMap(
        channel_ids=np.arange(3),
        flags=np.array([0, ChannelFlag.UNKNOWN, ChannelFlag.UNKNOWN]),
        lat=np.array([0.0, 0.5, -0.5]) * ARCMIN,
        lon=np.array([0.0, -0.5, 0.5]) * ARCMIN,
    )

    fig = plot_focal_plane(beammap)

    texts = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
    assert texts == ["good: 1", "reason unknown: 2"]

    plt.close(fig)


def test_plot_focal_plane_new_file_lists_every_reason():
    # Check that a new beammap lists the reasons that no channel has, with 0.
    beammap = BeamMap(
        channel_ids=np.arange(2),
        flags=np.array([0, ChannelFlag.LOW_SNR]),
        lat=np.array([0.0, 0.5]) * ARCMIN,
        lon=np.array([0.0, -0.5]) * ARCMIN,
    )

    fig = plot_focal_plane(beammap)

    texts = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
    assert texts == [
        "good: 1",
        "fit failed: 0 (no position)",
        "low S/N: 1",
        "duplicate: 0 (copies, not shown)",
        "at the edge: 0",
        "frequency collision: 0",
    ]

    plt.close(fig)


def test_plot_focal_plane_good_only():
    # Only the good channels, as hexagons: one per channel with a position, and the
    # legend counts them.
    beammap = BeamMap(
        channel_ids=np.arange(5),
        flags=np.array([0, 0, 0, ChannelFlag.LOW_SNR, ChannelFlag.FIT_FAILED]),
        lat=np.array([0.0, 0.0, 0.3, 0.2, np.nan]) * ARCMIN,
        lon=np.array([0.0, 0.35, 0.17, 1.0, np.nan]) * ARCMIN,
    )

    fig = plot_focal_plane(beammap, good_only=True)

    ax = fig.axes[0]
    texts = [text.get_text() for text in ax.get_legend().get_texts()]
    assert texts == ["good: 3"]
    (hexagons,) = [c for c in ax.collections if isinstance(c, PatchCollection)]
    assert len(hexagons.get_paths()) == 3

    plt.close(fig)


@pytest.mark.parametrize(("center", "shift"), [(True, 0.0), (False, 1.0)])
def test_plot_focal_plane_center(center, shift):
    # An array displaced by 1 arcmin in azimuth and -1 in elevation: centered on the
    # median of the good channels (the flagged one does not count), or as it is. The
    # beammap does not change.
    lon = np.array([0.5, 1.0, 1.5, 2.0]) * ARCMIN
    lat = np.array([-1.0, -1.5, -0.5, 0.5]) * ARCMIN
    beammap = BeamMap(
        channel_ids=np.arange(4),
        flags=np.array([0, 0, 0, ChannelFlag.LOW_SNR]),
        lat=lat.copy(),
        lon=lon.copy(),
    )

    fig = plot_focal_plane(beammap, center=center)

    good = np.ma.getdata(fig.axes[0].collections[0].get_offsets())
    np.testing.assert_allclose(np.median(good, axis=0), [shift, -shift], atol=1e-12)
    np.testing.assert_array_equal(beammap.lon, lon)
    np.testing.assert_array_equal(beammap.lat, lat)

    plt.close(fig)


def test_plot_focal_plane_center_without_good_channels():
    # No good channel, no center: the offsets are drawn as they are.
    beammap = BeamMap(
        channel_ids=np.arange(1),
        flags=np.array([ChannelFlag.LOW_SNR]),
        lat=np.array([0.5]) * ARCMIN,
        lon=np.array([-0.5]) * ARCMIN,
    )

    fig = plot_focal_plane(beammap)

    (low_snr,) = [
        c for c in fig.axes[0].collections if c.get_label().startswith("low S/N")
    ]
    np.testing.assert_allclose(low_snr.get_offsets(), [[-0.5, 0.5]], atol=1e-12)

    plt.close(fig)


# -----------------------------------------------------------------------------
# _hex_geometry
# -----------------------------------------------------------------------------


def test_hex_geometry_of_a_hexagonal_lattice():
    # A lattice of pitch 2 turned by 10 degrees: hexagons of circumradius 2 / sqrt(3),
    # turned by 10 degrees.
    pitch, turn = 2.0, np.deg2rad(10.0)
    i, j = np.meshgrid(np.arange(-3, 4), np.arange(-3, 4))
    a = pitch * (i + j / 2)
    b = pitch * j * np.sqrt(3) / 2
    x = a * np.cos(turn) - b * np.sin(turn)
    y = a * np.sin(turn) + b * np.cos(turn)

    radius, orientation = _hex_geometry(x.ravel(), y.ravel(), fallback_radius=1.0)

    assert radius == pytest.approx(pitch / np.sqrt(3), rel=1e-12)
    assert orientation == pytest.approx(turn, abs=1e-12)


def test_hex_geometry_without_two_positions():
    # One channel with a position: no pitch, the fallback radius.
    x = np.array([0.0, np.nan])
    y = np.array([0.0, np.nan])

    assert _hex_geometry(x, y, fallback_radius=0.3) == (0.3, 0.0)
