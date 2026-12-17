from datetime import UTC, datetime, timedelta, timezone

import pytest

from tolomeo.io import output_path

NOW = datetime(2026, 12, 17, 15, 3, 12, tzinfo=UTC)
STAMP = "20261217-150312"


def _touch(folder, *names):
    """Create empty files in ``folder``."""
    for name in names:
        (folder / name).touch()


@pytest.mark.parametrize("if_exists", ["error", "overwrite", "number", "timestamp"])
def test_output_path_free_file_is_kept(tmp_path, if_exists):
    path = tmp_path / "map.fits"

    assert output_path(path, if_exists, now=NOW) == path


def test_output_path_accepts_a_string(tmp_path):
    _touch(tmp_path, "map.fits")

    result = output_path(str(tmp_path / "map.fits"), "number")

    assert result == tmp_path / "map_001.fits"


def test_output_path_error(tmp_path):
    _touch(tmp_path, "map.fits")

    with pytest.raises(FileExistsError, match="map.fits"):
        output_path(tmp_path / "map.fits", "error")


def test_output_path_overwrite(tmp_path):
    _touch(tmp_path, "map.fits")

    assert output_path(tmp_path / "map.fits", "overwrite") == tmp_path / "map.fits"


def test_output_path_number(tmp_path):
    _touch(tmp_path, "map.fits")

    assert output_path(tmp_path / "map.fits", "number") == tmp_path / "map_001.fits"
    assert not (tmp_path / "map_001.fits").exists()  # nothing is created


def test_output_path_number_takes_the_first_free(tmp_path):
    _touch(tmp_path, "map.fits", "map_001.fits", "map_002.fits", "map_004.fits")

    assert output_path(tmp_path / "map.fits", "number") == tmp_path / "map_003.fits"


def test_output_path_number_adds_to_the_given_name(tmp_path):
    _touch(tmp_path, "map_001.fits")

    result = output_path(tmp_path / "map_001.fits", "number")

    assert result == tmp_path / "map_001_001.fits"


def test_output_path_number_too_many_files(tmp_path):
    _touch(tmp_path, "map.fits", *(f"map_{n:03d}.fits" for n in range(1, 1000)))

    with pytest.raises(RuntimeError, match="clean"):
        output_path(tmp_path / "map.fits", "number")


@pytest.mark.parametrize(
    "name, expected",
    [
        ("gain.yaml", "gain_001.yaml"),
        ("map.fits.gz", "map.fits_001.gz"),  # only the last suffix
        ("a1995.v2.fits", "a1995.v2_001.fits"),
    ],
)
def test_output_path_number_before_the_extension(tmp_path, name, expected):
    _touch(tmp_path, name)

    assert output_path(tmp_path / name, "number") == tmp_path / expected


def test_output_path_timestamp(tmp_path):
    _touch(tmp_path, "map.fits")

    result = output_path(tmp_path / "map.fits", "timestamp", now=NOW)

    assert result == tmp_path / f"map_{STAMP}.fits"


def test_output_path_timestamp_in_utc(tmp_path):
    # 16:03:12 in Rome in winter is 15:03:12 UTC
    _touch(tmp_path, "map.fits")
    rome = datetime(2026, 12, 17, 16, 3, 12, tzinfo=timezone(timedelta(hours=1)))

    result = output_path(tmp_path / "map.fits", "timestamp", now=rome)

    assert result == tmp_path / f"map_{STAMP}.fits"


def test_output_path_timestamp_now(tmp_path):
    _touch(tmp_path, "map.fits")

    result = output_path(tmp_path / "map.fits", "timestamp")

    assert result.parent == tmp_path
    assert result.name != "map.fits"
    assert result.name.startswith("map_")
    assert result.suffix == ".fits"


def test_output_path_timestamp_taken(tmp_path):
    _touch(tmp_path, "map.fits", f"map_{STAMP}.fits")

    with pytest.raises(FileExistsError, match=STAMP):
        output_path(tmp_path / "map.fits", "timestamp", now=NOW)
