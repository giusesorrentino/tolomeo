import numpy as np
import pytest
from pydantic import ValidationError

from tolomeo._cli._yaml import BandpassConfig
from tolomeo.instrument import Bandpass


def _band_file(folder):
    path = folder / "band.dat"
    path.write_text("80 0.5\n90 1.0\n100 0.5\n")
    return path


def test_bandpass_config_reads_the_band(tmp_path):
    band = BandpassConfig(path=_band_file(tmp_path)).to_bandpass()

    assert isinstance(band, Bandpass)
    np.testing.assert_array_equal(band.frequency, [80.0, 90.0, 100.0])
    assert band.throughput_exponent == -2.0


def test_bandpass_config_throughput_exponent(tmp_path):
    config = BandpassConfig(path=_band_file(tmp_path), throughput_exponent=0)

    assert config.to_bandpass().throughput_exponent == 0.0


def test_bandpass_config_unknown_key_raises(tmp_path):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        BandpassConfig(path=_band_file(tmp_path), exponent=0)


def test_bandpass_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        BandpassConfig(path=tmp_path / "nothing.dat").to_bandpass()
