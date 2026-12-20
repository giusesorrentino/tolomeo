import numpy as np
import pytest

from tolomeo.instrument import Bandpass
from tolomeo.io import read_bandpass


def test_read_bandpass_sorts_the_rows(tmp_path):
    # Comments are skipped and the rows, in any order, are sorted by frequency with
    # their efficiency.
    path = tmp_path / "band.dat"
    path.write_text("# frequency [GHz]  efficiency\n90 1.0\n80 0.5\n100 0.4\n")

    band = read_bandpass(path)

    assert isinstance(band, Bandpass)
    np.testing.assert_array_equal(band.frequency, [80.0, 90.0, 100.0])
    np.testing.assert_array_equal(band.efficiency, [0.5, 1.0, 0.4])
    assert band.throughput_exponent == -2.0


def test_read_bandpass_throughput_exponent(tmp_path):
    path = tmp_path / "band.dat"
    path.write_text("80 0.5\n90 1.0\n")

    assert read_bandpass(path, throughput_exponent=0.0).throughput_exponent == 0.0


def test_read_bandpass_three_columns_raises(tmp_path):
    path = tmp_path / "band.dat"
    path.write_text("80 0.5 1\n90 1.0 1\n")

    with pytest.raises(ValueError, match="two columns.*got 3"):
        read_bandpass(path)


def test_read_bandpass_one_row_raises(tmp_path):
    # One row is still read as a table (ndmin=2), and the passband refuses it.
    path = tmp_path / "band.dat"
    path.write_text("90 1.0\n")

    with pytest.raises(ValueError, match="at least two points"):
        read_bandpass(path)


def test_read_bandpass_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_bandpass(tmp_path / "nothing.dat")
