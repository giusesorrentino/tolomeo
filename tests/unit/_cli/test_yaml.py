from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from tolomeo._cli._yaml import BandpassConfig, _load_frequency, _load_gain
from tolomeo.calibration import AntennaGain, Calibrator
from tolomeo.instrument import Bandpass
from tolomeo.io import write_gain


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


@pytest.mark.parametrize("suffix", [".yaml", ".yml"])
def test_load_gain_reads_the_file(tmp_path, suffix):
    # A path that ends with .yaml or .yml is a file of `tolomeo gain`, relative to the
    # folder.
    gain = AntennaGain(value=0.0535, stat_error=5e-4, source=Calibrator(name="URANUS"))
    (tmp_path / "gains").mkdir()
    write_gain(tmp_path / "gains" / f"uranus{suffix}", gain)

    assert _load_gain(f"gains/uranus{suffix}", tmp_path) == gain


@pytest.mark.parametrize(
    "value",
    [0.028, "28 mK/Jy", {"value": 0.028}, None],
    ids=["number", "string", "mapping", "none"],
)
def test_load_gain_leaves_the_other_values(value):
    assert _load_gain(value, Path("/nowhere")) == value


def test_load_gain_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        _load_gain("missing.yml", tmp_path)


@pytest.mark.parametrize("name", ["band.dat", "band.txt"])
def test_load_frequency_file_alone_is_a_passband(tmp_path, name):
    # The path of the file of a band becomes the mapping, with the path resolved.
    assert _load_frequency(f"bands/{name}", tmp_path) == {
        "path": (tmp_path / "bands" / name).resolve()
    }


def test_load_frequency_resolves_the_path_of_the_mapping(tmp_path):
    # In a new mapping, which keeps the throughput: the one of the YAML file is left as
    # it is, since the same parsed file can be used again.
    raw = {"path": "band.dat", "throughput_exponent": 0}

    loaded = _load_frequency(raw, tmp_path)

    assert loaded == {
        "path": (tmp_path / "band.dat").resolve(),
        "throughput_exponent": 0,
    }
    assert raw == {"path": "band.dat", "throughput_exponent": 0}


@pytest.mark.parametrize(
    "value",
    [89.39, "90 GHz", None, {"throughput_exponent": 0}, "gain.yaml"],
    ids=["number", "unit", "none", "without_path", "not_a_band"],
)
def test_load_frequency_leaves_the_other_values(value):
    # They are left to the validation of the field, which says what is wrong.
    assert _load_frequency(value, Path("/nowhere")) == value
