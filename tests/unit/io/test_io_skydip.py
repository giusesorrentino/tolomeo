import numpy as np
import pytest
from astropy.io import fits

from tests.common import DETECTOR_IDS, write_skydip
from tolomeo.io import read_skydip

rng = np.random.default_rng(5)

N_SAMPLES = 50


def _skydip_data(n_samples=N_SAMPLES):
    """Elevation (radians) and signal ``(n_samples, n_det)`` of a skydip."""
    el = np.linspace(np.deg2rad(20), np.deg2rad(80), n_samples)
    signal = rng.standard_normal((n_samples, len(DETECTOR_IDS)))
    return el, signal


# -----------------------------------------------------------------------------
# read_skydip
# -----------------------------------------------------------------------------


def test_read_skydip_directory(tmp_path):
    # Check that every file is read, in the order of the names, with all its
    # detectors.
    first, second = _skydip_data(), _skydip_data()
    write_skydip(tmp_path / "b.fits", *second, DETECTOR_IDS)
    write_skydip(tmp_path / "a.fits", *first, DETECTOR_IDS)

    skydips = read_skydip(tmp_path)

    assert len(skydips) == 2
    np.testing.assert_array_equal(skydips[0].el, first[0])
    np.testing.assert_array_equal(skydips[0].signal, first[1])
    np.testing.assert_array_equal(skydips[1].signal, second[1])
    for skydip in skydips:
        np.testing.assert_array_equal(skydip.channel_ids, DETECTOR_IDS)
        assert skydip.channel_ids.dtype == np.int64


def test_read_skydip_columns_in_the_order_of_the_ids(tmp_path):
    # Check that the columns are sorted by id, whatever their order in the file.
    el, signal = _skydip_data()
    write_skydip(tmp_path / "a.fits", el, signal, DETECTOR_IDS[::-1])

    (skydip,) = read_skydip(tmp_path)

    np.testing.assert_array_equal(skydip.channel_ids, DETECTOR_IDS)
    np.testing.assert_array_equal(skydip.signal, signal[:, ::-1])


def test_read_skydip_single_file(tmp_path):
    el, signal = _skydip_data()
    path = (
        tmp_path / "skydip.dat"
    )  # the suffix of a file named explicitly is not checked
    write_skydip(path, el, signal, DETECTOR_IDS)

    (skydip,) = read_skydip(path)

    np.testing.assert_array_equal(skydip.signal, signal)


def test_read_skydip_directories_and_files(tmp_path):
    # Check that several directories and single files are read in the order given,
    # and that a file reached twice (its directory and its own path) is read once.
    data = [_skydip_data() for _ in range(3)]
    (tmp_path / "night").mkdir()
    (tmp_path / "other").mkdir()
    write_skydip(tmp_path / "night" / "a.fits", *data[0], DETECTOR_IDS)
    write_skydip(tmp_path / "night" / "b.fits", *data[1], DETECTOR_IDS)
    write_skydip(tmp_path / "other" / "c.fits", *data[2], DETECTOR_IDS)

    skydips = read_skydip(
        [tmp_path / "other" / "c.fits", str(tmp_path / "night"), tmp_path / "other"]
    )

    assert len(skydips) == 3
    for skydip, (_, signal) in zip(skydips, [data[2], data[0], data[1]], strict=True):
        np.testing.assert_array_equal(skydip.signal, signal)


def test_read_skydip_missing_entry_raises(tmp_path):
    write_skydip(tmp_path / "a.fits", *_skydip_data(), DETECTOR_IDS)

    with pytest.raises(NotADirectoryError, match=r"missing is neither"):
        read_skydip([tmp_path, tmp_path / "missing"])


def test_read_skydip_keeps_only_valid_samples(tmp_path):
    # Check that the samples with flag_track unset or an elevation outside
    # (0, pi/2] are dropped.
    el, signal = _skydip_data()
    el[0] = np.nan
    el[1] = -0.1
    el[2] = 2.0
    flags = np.ones(N_SAMPLES, dtype=np.int16)
    flags[3] = 0
    write_skydip(tmp_path / "a.fits", el, signal, DETECTOR_IDS, flags)

    (skydip,) = read_skydip(tmp_path)

    np.testing.assert_array_equal(skydip.el, el[4:])
    np.testing.assert_array_equal(skydip.signal, signal[4:])


def test_read_skydip_skips_unusable_files(tmp_path):
    # Check that an empty file and a file with too few valid samples are skipped,
    # with a warning that names them.
    write_skydip(tmp_path / "a.fits", *_skydip_data(), DETECTOR_IDS)
    write_skydip(tmp_path / "b.fits", *_skydip_data(n_samples=10), DETECTOR_IDS)
    (tmp_path / "c.fits").touch()

    with pytest.warns(
        RuntimeWarning, match=r"2 of 3 skydip files skipped: b.fits, c.fits"
    ):
        skydips = read_skydip(tmp_path)

    assert len(skydips) == 1


def test_read_skydip_skips_a_file_without_ph_table(tmp_path):
    # Check that a file without the detectors is skipped, with a warning, and does
    # not stop the reading of the others.
    write_skydip(tmp_path / "a.fits", *_skydip_data(), DETECTOR_IDS)
    (tmp_path / "full").mkdir()
    write_skydip(tmp_path / "full" / "b.fits", *_skydip_data(), DETECTOR_IDS)
    with fits.open(tmp_path / "full" / "b.fits") as hdul:
        hdus = [fits.PrimaryHDU(), hdul["DATA TABLE"].copy()]
        fits.HDUList(hdus).writeto(tmp_path / "c.fits")

    with pytest.warns(RuntimeWarning, match=r"1 of 2 skydip files skipped: c.fits"):
        skydips = read_skydip(tmp_path)

    assert len(skydips) == 1


def test_read_skydip_no_usable_file_raises(tmp_path):
    (tmp_path / "a.fits").touch()

    with (
        pytest.warns(RuntimeWarning, match=r"1 of 1 skydip files skipped"),
        pytest.raises(FileNotFoundError, match=r"No usable skydip file"),
    ):
        read_skydip(tmp_path)


def test_read_skydip_empty_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"No usable skydip file"):
        read_skydip(tmp_path)


def test_read_skydip_missing_path_raises(tmp_path):
    with pytest.raises(NotADirectoryError, match=r"neither a directory nor a file"):
        read_skydip(tmp_path / "missing")
