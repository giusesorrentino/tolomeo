import warnings

import numpy as np
import pytest

from tolomeo._lib.units import _ARCSEC_PER_RAD
from tolomeo.beammap import BeamMap, ChannelFlag


def _beammap(**changes):
    """A BeamMap of three channels, with ``changes`` to its fields."""
    fields = {
        "channel_ids": np.array([3, 7, 12]),
        "flags": np.array([0, 2, 0]),
        "lat": np.zeros(3),
        "lon": np.zeros(3),
    }
    return BeamMap(**(fields | changes))


# -----------------------------------------------------------------------------
# BeamMap
# -----------------------------------------------------------------------------


def test_beammap_what_is_not_known_is_none():
    beammap = _beammap()

    for name in [
        "lat_error",
        "lon_error",
        "ref_channel",
        "ref_lat",
        "ref_lon",
        "snr_threshold",
        "source_name",
        "time_range",
    ]:
        assert getattr(beammap, name) is None


@pytest.mark.parametrize("name", ["flags", "lat", "lon", "lat_error", "lon_error"])
def test_beammap_array_of_another_shape_raises(name):
    with pytest.raises(ValueError, match=rf"`{name}` has shape \(2,\)"):
        _beammap(**{name: np.zeros(2)})


def test_beammap_duplicate_ids_raises():
    with pytest.raises(ValueError, match=r"duplicate detector ids"):
        _beammap(channel_ids=np.array([3, 3, 12]))


def _reasons(text):
    """The reasons in the summary of a beammap, as ``{name: count}``."""
    rows = [line.split() for line in text.splitlines() if line.startswith("  ")]
    return {row[0]: int(row[1]) for row in rows}


def test_beammap_summary_of_a_full_beammap():
    # Errors in arcsec: the flagged channels have large ones, which the median of
    # the good channels must leave out.
    lon_error = np.array([1.0, 50.0, 2.0, 70.0, 3.0])
    lat_error = np.array([0.5, 50.0, 1.0, 70.0, 1.5])
    beammap = _beammap(
        channel_ids=np.array([3, 7, 12, 15, 21]),
        flags=np.array(
            [0, ChannelFlag.LOW_SNR | ChannelFlag.AT_EDGE, 0, ChannelFlag.FIT_FAILED, 0]
        ),
        lat=np.zeros(5),
        lon=np.zeros(5),
        lon_error=lon_error / _ARCSEC_PER_RAD,
        lat_error=lat_error / _ARCSEC_PER_RAD,
        ref_channel=7,
        snr_threshold=5.0,
        source_name="MARS",
        time_range=(61100.5, 61100.51),
    )

    text = str(beammap)
    lines = text.splitlines()

    assert lines[0] == "Source: MARS"
    assert lines[1] == "Observed (UTC): 2026-03-01T12:00:00 - 2026-03-01T12:14:24"
    assert lines[2] == "Channels: 5, of which 3 good"
    assert lines[3].startswith("Flagged: 2 ")
    # Check that a channel with two reasons is counted under both: the counts add
    # up to more than the flagged channels.
    assert _reasons(text) == {"FIT_FAILED": 1, "LOW_SNR": 1, "AT_EDGE": 1}
    assert "(SNR < 5)" in next(line for line in lines if "LOW_SNR" in line)
    assert 'lon 2.00", lat 1.00"' in lines[-2]
    assert lines[-1] == "Reference channel: 7"


def test_beammap_summary_of_an_old_file():
    # As read from an old MISTRAL file: bad channels with no reason, no errors and
    # nothing about the scan.
    beammap = _beammap(flags=np.array([0, ChannelFlag.UNKNOWN, 0]))

    text = str(beammap)

    assert text.splitlines()[0] == "Channels: 3, of which 2 good"
    assert _reasons(text) == {"UNKNOWN": 1}
    for absent in ["Source", "Observed", "SNR <", "Median error"]:
        assert absent not in text
    assert text.splitlines()[-1] == "Reference channel: none, or not known"


def test_beammap_summary_with_every_channel_good():
    beammap = _beammap(
        flags=np.zeros(3, dtype=int), lat_error=np.ones(3), lon_error=np.ones(3)
    )

    text = str(beammap)

    assert "Channels: 3, of which 3 good" in text
    assert "Flagged" not in text
    assert _reasons(text) == {}


def test_beammap_summary_with_no_good_channel():
    # Every fit failed: no position and no error, so no median, and no warning on
    # the median of an empty array.
    failed = int(ChannelFlag.FIT_FAILED)
    beammap = _beammap(
        flags=np.full(3, failed),
        lat=np.full(3, np.nan),
        lon=np.full(3, np.nan),
        lat_error=np.full(3, np.nan),
        lon_error=np.full(3, np.nan),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        text = str(beammap)

    assert "Channels: 3, of which 0 good" in text
    assert _reasons(text) == {"FIT_FAILED": 3}
    assert "Median error" not in text


def test_beammap_info_prints_the_summary(capsys):
    beammap = _beammap()

    beammap.info()

    out, _ = capsys.readouterr()
    assert out == str(beammap) + "\n"


# -----------------------------------------------------------------------------
# ChannelFlag
# -----------------------------------------------------------------------------


def test_channel_flag_values():
    # Check that every reason is its own bit, so that their sum keeps all of them.
    values = [int(flag) for flag in ChannelFlag]

    assert values == [1, 2, 4, 8, 16, 32]


def test_channel_flag_reasons_of_a_channel():
    flags = np.array([0, ChannelFlag.LOW_SNR | ChannelFlag.AT_EDGE, 4])

    np.testing.assert_array_equal(
        (flags & ChannelFlag.AT_EDGE) != 0, [False, True, False]
    )
    assert list(ChannelFlag(int(flags[1]))) == [
        ChannelFlag.LOW_SNR,
        ChannelFlag.AT_EDGE,
    ]
