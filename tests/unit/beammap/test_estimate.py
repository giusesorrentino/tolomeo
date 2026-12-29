import numpy as np
import pytest

from tests.common import (
    ARCSEC,
    OFFSETS_LAT,
    OFFSETS_LON,
    SOURCE_NAME,
    gaussian_source,
    make_scan,
    with_signal,
)
from tolomeo.beammap import ChannelFlag, reconstruct_focal_plane
from tolomeo.beammap._estimate import _flag_duplicates
from tolomeo.io import read_beammap, write_beammap

REF = 12  # reference channel, the third detector, at the boresight
FWHM = 30.0  # arcsec, of the simulated beams
OPTIONS = {"pixel_size": 5, "fit_radius": 40, "fwhm": FWHM}


def _beammap_scan(lon=OFFSETS_LON, lat=OFFSETS_LAT, gains=(-1.0, -1.0, -1.0, -1.0)):
    """
    Scan on a point source, as read without a beammap (zero offsets).

    The detectors are at ``lon``, ``lat`` (radians) and see the source with
    ``gains``, negative as in the raw phase of the KIDs, plus a constant and a little
    white noise.
    """
    scan = make_scan(n_subscans=15, subscan_len=1500, noise_rms=0.0, par_angle=0.4)
    offsets = {"lon": np.asarray(lon), "lat": np.asarray(lat)}
    true = scan.model_copy(update={"offsets": offsets})
    signal = gaussian_source(true, amplitude=1.0, fwhm=FWHM * ARCSEC) * gains
    signal += 5.0 + 0.02 * np.random.default_rng(0).standard_normal(signal.shape)

    n_det = len(scan.channel_ids)
    zero = {"lon": np.zeros(n_det), "lat": np.zeros(n_det)}
    return with_signal(true, signal).model_copy(update={"offsets": zero})


# -----------------------------------------------------------------------------
# _flag_duplicates
# -----------------------------------------------------------------------------


def _snr_map(*peaks):
    """Map of the SNR, 0 except for a pixel of 50 at every ``(iy, ix)`` of ``peaks``."""
    snr_map = np.zeros((8, 10))
    for peak in peaks:
        snr_map[peak] = 50.0
    return snr_map


# detectors 0, 1 and 2 at the same position, 3 far from them
LON = np.array([0.0, 0.2, 0.4, 60.0]) * ARCSEC
SNR = np.array([20.0, 40.0, 30.0, 90.0])


def test_flag_duplicates_keeps_the_best_copy_with_a_single_peak():
    # Detector 1 has the highest SNR of the group but a second peak of its own, and
    # detector 0 has no map: detector 2 is kept. No map is asked for detector 3.
    maps = {0: None, 1: _snr_map((2, 2), (6, 8)), 2: _snr_map((2, 2))}

    flags = _flag_duplicates(LON, np.zeros(4), SNR, maps.__getitem__, 10.0, None)

    copy = ChannelFlag.DUPLICATE
    np.testing.assert_array_equal(flags, [copy, copy, 0, 0])


def test_flag_duplicates_two_peaks_in_every_map_is_a_collision():
    # The reference channel is in the group: it is flagged like the others.
    maps = dict.fromkeys(range(3), _snr_map((2, 2), (6, 8)))

    flags = _flag_duplicates(LON, np.zeros(4), SNR, maps.__getitem__, 10.0, 1)

    collision = ChannelFlag.FREQ_COLLISION
    np.testing.assert_array_equal(flags, [collision, collision, collision, 0])


# -----------------------------------------------------------------------------
# reconstruct_focal_plane
# -----------------------------------------------------------------------------


def test_reconstruct_focal_plane_recovers_the_offsets():
    # Check the offsets relative to the reference, their errors, the reference, and
    # what the scan was.
    scan = _beammap_scan()

    beammap = reconstruct_focal_plane(scan, REF, **OPTIONS)

    np.testing.assert_array_equal(beammap.flags, 0)
    np.testing.assert_allclose(beammap.lon, OFFSETS_LON, atol=0.5 * ARCSEC)
    np.testing.assert_allclose(beammap.lat, OFFSETS_LAT, atol=0.5 * ARCSEC)
    assert np.all((beammap.lon_error > 0) & (beammap.lon_error < 0.5 * ARCSEC))
    assert np.all((beammap.lat_error > 0) & (beammap.lat_error < 0.5 * ARCSEC))
    assert beammap.ref_channel == REF
    assert abs(beammap.ref_lon) < 0.5 * ARCSEC  # the reference is at the boresight
    assert abs(beammap.ref_lat) < 0.5 * ARCSEC
    assert beammap.snr_threshold == 10
    assert beammap.source_name == SOURCE_NAME
    assert beammap.time_range == (scan.tod.time.min(), scan.tod.time.max())


def test_reconstruct_focal_plane_without_reference():
    # Check that without a reference the offsets are from the boresight: the true
    # ones, and those relative to a channel off the boresight plus its offsets.
    scan = _beammap_scan()
    other = scan.channel_ids[0]  # not at the boresight

    absolute = reconstruct_focal_plane(scan, None, **OPTIONS)
    relative = reconstruct_focal_plane(scan, other, **OPTIONS)

    np.testing.assert_allclose(absolute.lon, OFFSETS_LON, atol=0.5 * ARCSEC)
    np.testing.assert_allclose(absolute.lat, OFFSETS_LAT, atol=0.5 * ARCSEC)
    np.testing.assert_allclose(absolute.lon, relative.lon + relative.ref_lon)
    np.testing.assert_allclose(absolute.lat, relative.lat + relative.ref_lat)
    assert absolute.ref_channel is None
    assert absolute.ref_lon is None
    assert absolute.ref_lat is None


def test_reconstruct_focal_plane_sign_of_every_channel():
    # Check that a channel that sees the source with the opposite sign is found.
    scan = _beammap_scan(gains=(-1.0, -1.0, -1.0, 1.0))

    beammap = reconstruct_focal_plane(scan, REF, **OPTIONS)

    np.testing.assert_array_equal(beammap.flags, 0)
    np.testing.assert_allclose(beammap.lon, OFFSETS_LON, atol=0.5 * ARCSEC)
    np.testing.assert_allclose(beammap.lat, OFFSETS_LAT, atol=0.5 * ARCSEC)


def test_reconstruct_focal_plane_low_snr():
    scan = _beammap_scan(gains=(-1.0, -0.002, -1.0, -1.0))

    beammap = reconstruct_focal_plane(scan, REF, **OPTIONS)

    assert beammap.flags[1] & ChannelFlag.LOW_SNR
    np.testing.assert_array_equal(beammap.flags[[0, 2, 3]], 0)


def test_reconstruct_focal_plane_at_edge():
    # Check that a detector whose source is near the edge of the scan is flagged.
    lon = OFFSETS_LON.copy()
    lon[3] = 110 * ARCSEC

    beammap = reconstruct_focal_plane(_beammap_scan(lon=lon), REF, **OPTIONS)

    assert beammap.flags[3] & ChannelFlag.AT_EDGE
    np.testing.assert_array_equal(beammap.flags[:3], 0)


@pytest.mark.parametrize(
    ("source", "copy", "flagged"),
    [(0, 3, 3), (2, 1, 1)],  # the second: a copy of the reference, which is kept
)
def test_reconstruct_focal_plane_duplicates(source, copy, flagged):
    # Check that of two channels with the same data one is kept: the first one, or
    # the reference channel.
    scan = _beammap_scan()
    signal = scan.tod.signal.copy()
    signal[:, copy] = signal[:, source]

    beammap = reconstruct_focal_plane(with_signal(scan, signal), REF, **OPTIONS)

    expected = np.zeros(4, dtype=int)
    expected[flagged] = ChannelFlag.DUPLICATE
    np.testing.assert_array_equal(beammap.flags, expected)


def _collision(channels, second_lon):
    """
    Scan in which ``channels`` all have the data of the first one, which sees the
    source twice: also from ``second_lon``, as a tone that reads two resonators.
    """
    first = channels[0]
    lon = OFFSETS_LON.copy()
    lon[first] = second_lon
    scan = _beammap_scan()
    signal = scan.tod.signal.copy()
    signal[:, first] += _beammap_scan(lon=lon).tod.signal[:, first] - 5.0
    signal[:, channels] = signal[:, [first]]
    return with_signal(scan, signal)


def test_reconstruct_focal_plane_frequency_collision():
    # Check that the channels of a group whose maps share two peaks, 70 arcsec
    # apart, are all flagged, and the others are not.
    scan = _collision([0, 3], 50 * ARCSEC)

    beammap = reconstruct_focal_plane(scan, REF, **OPTIONS)

    collision = ChannelFlag.FREQ_COLLISION
    np.testing.assert_array_equal(beammap.flags, [collision, 0, 0, collision])


def test_reconstruct_focal_plane_reference_in_a_collision_raises():
    scan = _collision([2, 1], 70 * ARCSEC)

    with pytest.raises(ValueError, match=r"FREQ_COLLISION"):
        reconstruct_focal_plane(scan, REF, **OPTIONS)


def test_reconstruct_focal_plane_reference_without_fit_raises():
    scan = _beammap_scan()
    signal = scan.tod.signal.copy()
    signal[:, 2] = np.nan

    with pytest.raises(ValueError, match=r"reference channel 12 is not good"):
        reconstruct_focal_plane(with_signal(scan, signal), REF, **OPTIONS)


def test_reconstruct_focal_plane_reference_with_low_snr_raises():
    # Check that a reference with a finite but unreliable fit is refused: here the
    # reference sees a faint source, the other channels are good. A fit on noise can
    # also end up at the edge, so other reasons may come with LOW_SNR.
    scan = _beammap_scan(gains=(-1.0, -1.0, -0.002, -1.0))

    with pytest.raises(ValueError, match=r"not good \([A-Z_|]*LOW_SNR"):
        reconstruct_focal_plane(scan, REF, **OPTIONS)


def test_reconstruct_focal_plane_without_good_channels_raises():
    # With a threshold that no channel reaches, every channel is LOW_SNR: an error
    # that counts them.
    with pytest.raises(RuntimeError, match=r"No good channel out of 4 \(4 LOW_SNR;"):
        reconstruct_focal_plane(_beammap_scan(), None, **{**OPTIONS, "min_snr": 1e9})


def test_reconstruct_focal_plane_without_good_channels_counts_every_reason():
    # One channel has no fit and the others are below the threshold: both reasons
    # are counted, in the order of ChannelFlag.
    scan = _beammap_scan()
    signal = scan.tod.signal.copy()
    signal[:, 0] = np.nan

    with pytest.raises(RuntimeError, match=r"\(1 FIT_FAILED, 3 LOW_SNR;"):
        reconstruct_focal_plane(
            with_signal(scan, signal), None, **{**OPTIONS, "min_snr": 1e9}
        )


def test_reconstruct_focal_plane_few_good_channels_warns():
    # Only the reference sees the source: one good channel out of four.
    scan = _beammap_scan(gains=(-0.002, -0.002, -1.0, -0.002))

    with pytest.warns(RuntimeWarning, match=r"Only 1 of 4 channels \(25%\) are good"):
        beammap = reconstruct_focal_plane(scan, REF, **OPTIONS)

    assert np.count_nonzero(beammap.flags == 0) == 1


def test_reconstruct_focal_plane_copies_are_not_failures():
    # Every channel has the data of the reference: one channel is kept and the other
    # three are its copies, which do not make the fraction of good channels small.
    # A warning would be an error here (filterwarnings in pyproject.toml).
    scan = _beammap_scan()
    signal = np.repeat(scan.tod.signal[:, [2]], 4, axis=1)

    beammap = reconstruct_focal_plane(with_signal(scan, signal), REF, **OPTIONS)

    expected = [ChannelFlag.DUPLICATE] * 2 + [0] + [ChannelFlag.DUPLICATE]
    np.testing.assert_array_equal(beammap.flags, expected)


def test_reconstruct_focal_plane_without_good_channels_before_the_reference():
    # The reference is not good either, but the error says why no channel is.
    with pytest.raises(RuntimeError, match=r"No good channel"):
        reconstruct_focal_plane(_beammap_scan(), REF, **{**OPTIONS, "min_snr": 1e9})


def test_reconstruct_focal_plane_reference_at_edge_raises():
    # The fourth detector sees the source near the edge of the scan: it cannot be
    # the reference.
    lon = OFFSETS_LON.copy()
    lon[3] = 110 * ARCSEC
    scan = _beammap_scan(lon=lon)

    with pytest.raises(ValueError, match=r"AT_EDGE"):
        reconstruct_focal_plane(scan, scan.channel_ids[3], **OPTIONS)


def test_reconstruct_focal_plane_same_result_with_threads():
    # Check that the fits in parallel threads give the same beammap as one thread.
    scan = _beammap_scan(gains=(-1.0, -0.002, -1.0, -1.0))  # one channel LOW_SNR

    serial = reconstruct_focal_plane(scan, REF, workers=None, **OPTIONS)
    parallel = reconstruct_focal_plane(scan, REF, workers=4, **OPTIONS)

    for name in ["flags", "lon", "lat", "lon_error", "lat_error"]:
        np.testing.assert_array_equal(getattr(parallel, name), getattr(serial, name))


def test_reconstruct_focal_plane_result_is_written_and_read_back(tmp_path):
    # The function only computes: its beammap is written with write_beammap.
    path = tmp_path / "beammap.dat"

    beammap = reconstruct_focal_plane(_beammap_scan(), REF, **OPTIONS)
    write_beammap(beammap, path)

    read = read_beammap(path)
    np.testing.assert_array_equal(read.channel_ids, beammap.channel_ids)
    np.testing.assert_array_equal(read.flags, beammap.flags)
    np.testing.assert_allclose(read.lon, beammap.lon, atol=np.deg2rad(1e-6))
    assert read.ref_channel == REF
