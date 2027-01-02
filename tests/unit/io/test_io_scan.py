import numpy as np
import pytest
from astropy.io import fits

from tests.common import (
    ARCSEC,
    DETECTOR_IDS,
    OFFSETS_LAT,
    OFFSETS_LON,
    SOURCE_NAME,
    make_scan,
    write_beammap,
    write_scan_dir,
    write_subscan,
)
from tolomeo.beammap import ChannelFlag
from tolomeo.instrument import Bandpass
from tolomeo.io import read_beammap, read_scan
from tolomeo.io._scan import _object_name, _select_detectors
from tolomeo.scan import ScanSpec

# small scans: every call of read_scan starts a pool of processes
N_SUBSCANS = 3
SUBSCAN_LEN = 64


def _scan(seed=0):
    return make_scan(n_subscans=N_SUBSCANS, subscan_len=SUBSCAN_LEN, seed=seed)


def _with_source(scan, source_ra, source_dec):
    """Copy of ``scan`` with another position of the source (None: unknown)."""
    coords = scan.pointing.model_copy(
        update={"source_ra": source_ra, "source_dec": source_dec}
    )
    return scan.model_copy(update={"pointing": coords})


# -----------------------------------------------------------------------------
# read_scan
# -----------------------------------------------------------------------------


def test_read_scan_round_trip(tmp_path):
    # Check that a scan written as MISTRAL files is read back as it was.
    scan = _scan()
    scan.tod.flags[5:9] = False
    tod_dir, beammap = write_scan_dir(tmp_path, scan)

    read = read_scan(tod_dir, beammap)

    np.testing.assert_array_equal(read.tod.signal, scan.tod.signal)
    np.testing.assert_array_equal(read.tod.time, scan.tod.time)
    np.testing.assert_array_equal(read.tod.flags, scan.tod.flags)
    np.testing.assert_array_equal(read.tod.segments, scan.tod.segments)
    for name in ["ra", "dec", "par_angle", "az", "el"]:
        np.testing.assert_array_equal(
            getattr(read.pointing, name), getattr(scan.pointing, name)
        )
    assert read.channel_ids == scan.channel_ids
    np.testing.assert_allclose(read.offsets["lon"], scan.offsets["lon"], rtol=1e-14)
    np.testing.assert_allclose(read.offsets["lat"], scan.offsets["lat"], rtol=1e-14)


@pytest.mark.parametrize("frequency", [None, 90.0], ids=["unknown", "number"])
def test_read_scan_frequency_in_the_tod(tmp_path, frequency):
    tod_dir, beammap = write_scan_dir(tmp_path, _scan())

    read = read_scan(tod_dir, beammap, frequency=frequency)

    assert read.tod.frequency == frequency


def test_read_scan_band_in_the_tod(tmp_path):
    tod_dir, beammap = write_scan_dir(tmp_path, _scan())
    band = Bandpass(
        frequency=np.array([80.0, 90.0, 100.0]), efficiency=np.array([0.5, 1.0, 0.5])
    )

    read = read_scan(tod_dir, beammap, frequency=band)

    assert read.tod.frequency is band


def test_read_scan_accepts_a_str(tmp_path):
    tod_dir, beammap = write_scan_dir(tmp_path, _scan())

    read = read_scan(str(tod_dir), str(beammap))

    assert read.tod.signal.shape == (N_SUBSCANS * SUBSCAN_LEN, len(DETECTOR_IDS))


def test_read_scan_several_directories(tmp_path):
    # Check that the scans are joined in the given order, one segment per subscan and
    # one chunk per directory.
    first, second = _scan(seed=1), _scan(seed=2)
    first_dir, beammap = write_scan_dir(tmp_path / "first", first)
    second_dir, _ = write_scan_dir(tmp_path / "second", second)

    read = read_scan([second_dir, first_dir], beammap)

    np.testing.assert_array_equal(
        read.tod.signal, np.concatenate([second.tod.signal, first.tod.signal])
    )
    np.testing.assert_array_equal(
        read.tod.segments, np.arange(2 * N_SUBSCANS + 1) * SUBSCAN_LEN
    )
    np.testing.assert_array_equal(
        read.tod.chunks, np.arange(3) * N_SUBSCANS * SUBSCAN_LEN
    )


def test_read_scan_subscans_sorted_by_name(tmp_path):
    # Check that the files are read in the order of their names, whatever the case of
    # the suffix.
    scan = _scan()
    tod_dir = tmp_path / "tod"
    tod_dir.mkdir()
    write_subscan(tod_dir / "b.FITS", scan, SUBSCAN_LEN, 2 * SUBSCAN_LEN)
    write_subscan(tod_dir / "a.fits", scan, 0, SUBSCAN_LEN)
    beammap = tmp_path / "beammap.dat"
    write_beammap(beammap, DETECTOR_IDS, OFFSETS_LON, OFFSETS_LAT)

    read = read_scan(tod_dir, beammap)

    np.testing.assert_array_equal(read.tod.signal, scan.tod.signal[: 2 * SUBSCAN_LEN])


def test_read_scan_spec_shifts_the_boresight(tmp_path):
    # Check that the offsets of a ScanSpec, in arcsec, are added to the boresight:
    # Dec moves by the offset, RA by the offset divided by cos(dec).
    scan = _scan()
    tod_dir, beammap = write_scan_dir(tmp_path, scan)
    spec = ScanSpec(path=tod_dir, ra_offset=10.0, dec_offset="-0.1 arcmin")

    read = read_scan(spec, beammap)

    dec = scan.pointing.dec
    np.testing.assert_allclose(
        read.pointing.ra, scan.pointing.ra + 10 * ARCSEC / np.cos(dec), atol=1e-10
    )
    np.testing.assert_allclose(read.pointing.dec, dec - 6 * ARCSEC, atol=1e-10)


def test_read_scan_beammap_flags_and_order(tmp_path):
    # Check that the flagged detectors are dropped and the others sorted by id, with
    # their offsets and their columns in the same order.
    scan = _scan()
    tod_dir, _ = write_scan_dir(tmp_path, scan)
    beammap = tmp_path / "unsorted.dat"
    order = [2, 0, 3, 1]  # ids 12, 3, 20, 7
    flags = [0, 0, 1, 0]  # id 20 is a bad detector
    write_beammap(
        beammap,
        np.array(DETECTOR_IDS)[order],
        OFFSETS_LON[order],
        OFFSETS_LAT[order],
        flags,
    )

    read = read_scan(tod_dir, beammap)

    assert read.channel_ids == [3, 7, 12]
    np.testing.assert_allclose(read.offsets["lon"], OFFSETS_LON[:3], rtol=1e-14)
    np.testing.assert_allclose(read.offsets["lat"], OFFSETS_LAT[:3], rtol=1e-14)
    np.testing.assert_array_equal(read.tod.signal, scan.tod.signal[:, :3])


def test_read_scan_beammap_with_one_detector(tmp_path):
    scan = _scan()
    tod_dir, _ = write_scan_dir(tmp_path, scan)
    beammap = tmp_path / "one.dat"
    write_beammap(beammap, [7], OFFSETS_LON[1:2], OFFSETS_LAT[1:2])

    read = read_scan(tod_dir, beammap)

    assert read.channel_ids == [7]
    np.testing.assert_array_equal(read.tod.signal, scan.tod.signal[:, 1:2])


def test_read_scan_without_beammap_reads_every_column(tmp_path):
    # Check that without a beammap every chp_XXX column is read, sorted by id, with
    # zero offsets.
    scan = _scan()
    tod_dir, _ = write_scan_dir(tmp_path, scan)

    read = read_scan(tod_dir)

    assert read.channel_ids == sorted(DETECTOR_IDS)
    np.testing.assert_array_equal(read.offsets["lon"], 0.0)
    np.testing.assert_array_equal(read.offsets["lat"], 0.0)
    np.testing.assert_array_equal(read.tod.signal, scan.tod.signal)


def test_read_scan_without_beammap_with_channels(tmp_path):
    scan = _scan()
    tod_dir, _ = write_scan_dir(tmp_path, scan)

    read = read_scan(tod_dir, channels=[7, 20])

    assert read.channel_ids == [7, 20]
    np.testing.assert_array_equal(read.tod.signal, scan.tod.signal[:, [1, 3]])


def test_read_scan_with_a_range_of_channels(tmp_path):
    # "7..12": the ids from 7 to 12, both included.
    scan = _scan()
    tod_dir, _ = write_scan_dir(tmp_path, scan)

    read = read_scan(tod_dir, channels="7..12")

    assert read.channel_ids == [7, 12]
    np.testing.assert_array_equal(read.tod.signal, scan.tod.signal[:, [1, 2]])


# the ids of the detectors that can be read, sorted
_IDS = np.array([3, 7, 12, 20])


@pytest.mark.parametrize(
    "channels, expected",
    [
        (None, [3, 7, 12, 20]),
        (2, [3, 7]),  # the first n by id
        (-1, [20]),  # the last n
        (-3, [7, 12, 20]),
        ("7..12", [7, 12]),  # both ends included
        ("8..20", [12, 20]),  # ends that are not ids
        ("12..", [12, 20]),  # up to the last
        ("..7", [3, 7]),  # from the first
        ("..", [3, 7, 12, 20]),
        (" 3..7 ", [3, 7]),  # spaces around the range
        ([12, 3], [3, 12]),  # a list, in the order of the ids
    ],
)
def test_select_detectors(channels, expected):
    keep = _select_detectors(_IDS, channels)

    assert _IDS[keep].tolist() == expected


@pytest.mark.parametrize(
    "channels, match",
    [
        (0, "cannot be 0"),
        ("7-12", r"expected 'start\.\.stop'"),
        ("7 .. 12", r"expected 'start\.\.stop'"),
        ("12..7", "start > stop"),
        ("13..19", "No readable detectors"),
        ([5, 7], r"not detectors that can be read: \[5\]"),  # a typo is an error
    ],
)
def test_select_detectors_invalid_raises(channels, match):
    with pytest.raises(ValueError, match=match):
        _select_detectors(_IDS, channels)


def test_read_scan_source_from_the_header_of_every_subscan(tmp_path):
    # Check that every sample gets the position of the source written in the header
    # of its subscan: for a planet it changes from one subscan to the next.
    scan = _scan()
    shift = np.repeat(np.arange(N_SUBSCANS), SUBSCAN_LEN) * 10 * ARCSEC
    coords = scan.pointing
    scan = _with_source(scan, coords.source_ra + shift, coords.source_dec - shift)
    tod_dir, beammap = write_scan_dir(tmp_path, scan)

    read = read_scan(tod_dir, beammap)

    np.testing.assert_allclose(
        read.pointing.source_ra, scan.pointing.source_ra, rtol=1e-15
    )
    np.testing.assert_allclose(
        read.pointing.source_dec, scan.pointing.source_dec, rtol=1e-15
    )


def test_read_scan_source_name_from_the_header(tmp_path):
    tod_dir, beammap = write_scan_dir(tmp_path, _scan())

    read = read_scan(tod_dir, beammap)

    assert read.pointing.source_name == SOURCE_NAME


def test_read_scan_same_source_in_two_directions(tmp_path):
    # Check that the scans of a source in RA and Dec give one name.
    names = ["CYG_A_RA", "CYG_A_DEC"]
    dirs = []
    for k, name in enumerate(names):
        scan = _scan(seed=k)
        coords = scan.pointing.model_copy(update={"source_name": name})
        tod_dir, beammap = write_scan_dir(
            tmp_path / name, scan.model_copy(update={"pointing": coords})
        )
        dirs.append(tod_dir)

    read = read_scan(dirs, beammap)

    assert read.pointing.source_name == "CYG_A"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("A1995_RA", "A1995"),
        ("CYG_A_DEC", "CYG_A"),  # the name itself has an underscore
        ("3C84_el", "3C84"),
        ("MARS_AZ_TY0_TZ0", "MARS"),
        ("MARS_EL_TY-3_TZ-1.3", "MARS"),
        ("JUPITER_TY-2.5_TZ-7", "JUPITER"),
        ("3C84_TESTFOLDER", "3C84_TESTFOLDER"),
        ("FAKE", "FAKE"),
        ("_EL", "_EL"),  # nothing else: kept as it is
    ],
)
def test_object_name(source, expected):
    assert _object_name(source) == expected


def test_read_scan_header_without_source_name(tmp_path):
    # Check that a missing SOURCE keyword is not an error: the name is unknown.
    scan = _scan()
    coords = scan.pointing.model_copy(update={"source_name": None})
    scan = scan.model_copy(update={"pointing": coords})
    tod_dir, beammap = write_scan_dir(tmp_path, scan)

    read = read_scan(tod_dir, beammap)

    assert read.pointing.source_name is None


def test_read_scan_header_without_source_raises(tmp_path):
    tod_dir, beammap = write_scan_dir(tmp_path, _with_source(_scan(), None, None))

    with pytest.raises(ValueError, match=r"No position of the source"):
        read_scan(tod_dir, beammap)


def test_read_scan_not_a_directory_raises(tmp_path):
    with pytest.raises(NotADirectoryError, match=r"is not a directory"):
        read_scan(tmp_path / "missing", tmp_path / "beammap.dat")


def test_read_scan_no_fits_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"does not contain any subscan"):
        read_scan(tmp_path, tmp_path / "beammap.dat")


@pytest.mark.parametrize(
    "ids, flags, match",
    [
        ([3, 7], [1, 1], r"no good detectors"),
        ([3, 3], [0, 0], r"duplicate detector ids"),
    ],
    ids=["all_flagged", "duplicates"],
)
def test_read_scan_invalid_beammap_raises(tmp_path, ids, flags, match):
    tod_dir, _ = write_scan_dir(tmp_path, _scan())
    beammap = tmp_path / "bad.dat"
    write_beammap(beammap, ids, OFFSETS_LON[:2], OFFSETS_LAT[:2], flags)

    with pytest.raises(ValueError, match=match):
        read_scan(tod_dir, beammap)


def test_read_scan_beammap_too_few_columns_raises(tmp_path):
    tod_dir, _ = write_scan_dir(tmp_path, _scan())
    beammap = tmp_path / "short.dat"
    np.savetxt(beammap, np.ones((2, 5)))

    with pytest.raises(ValueError, match=r"at least six columns"):
        read_scan(tod_dir, beammap)


def test_read_scan_missing_detector_column_raises(tmp_path):
    tod_dir, _ = write_scan_dir(tmp_path, _scan())
    beammap = tmp_path / "other.dat"
    write_beammap(beammap, [3, 99], OFFSETS_LON[:2], OFFSETS_LAT[:2])

    with pytest.raises(ValueError, match=r"'chp_099' missing"):
        read_scan(tod_dir, beammap)


def test_read_scan_angles_not_in_radians_raise(tmp_path):
    scan = _scan()
    tod_dir = tmp_path / "tod"
    tod_dir.mkdir()
    write_subscan(tod_dir / "a.fits", scan, 0, SUBSCAN_LEN, angle_unit="deg")
    beammap = tmp_path / "beammap.dat"
    write_beammap(beammap, DETECTOR_IDS, OFFSETS_LON, OFFSETS_LAT)

    with pytest.raises(ValueError, match=r"expected radians"):
        read_scan(tod_dir, beammap)


def test_read_scan_tables_of_different_length_raise(tmp_path):
    tod_dir, beammap = write_scan_dir(tmp_path, _scan())
    with fits.open(tod_dir / "subscan_001.fits", mode="update", memmap=False) as hdul:
        hdul[2] = fits.BinTableHDU(hdul[2].data[:-1], name="PH TABLE")

    with pytest.raises(ValueError, match=r"length mismatch in subscan_001.fits"):
        read_scan(tod_dir, beammap)


def test_read_scan_with_a_beammap_object(tmp_path):
    # Check that a BeamMap gives the same scan as its file, without the flagged
    # channels.
    scan = _scan()
    tod_dir, beammap_file = write_scan_dir(tmp_path, scan)
    beammap = read_beammap(beammap_file)
    flags = np.array([0, 0, ChannelFlag.LOW_SNR, 0])

    read = read_scan(tod_dir, beammap.model_copy(update={"flags": flags}))

    assert read.channel_ids == [3, 7, 20]
    np.testing.assert_allclose(read.offsets["lon"], OFFSETS_LON[[0, 1, 3]], rtol=1e-6)
    np.testing.assert_array_equal(read.tod.signal, scan.tod.signal[:, [0, 1, 3]])
