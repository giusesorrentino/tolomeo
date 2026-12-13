import pytest
import yaml
from pydantic import ValidationError

from tolomeo.calibration import BeamInfo, GainInfo
from tolomeo.io import read_gain, write_gain

GAIN = GainInfo(
    value=0.02795,
    stat_error=3.5e-4,
    model_error=1.4e-3,
    calibrator="MARS",
    mjd=60765.92,
)
PROVENANCE = {
    "map": "maps/mars.fits",
    "fwhm": [22.6, 17.37],
    "calibration": {"T_atm": 267.0, "tau_atm": 0.16, "correct_opacity": True},
}


def test_gain_round_trip(tmp_path):
    # What is written is read back: the gain by read_gain, the provenance stays in
    # the file for the people who read it.
    path = tmp_path / "gain.yaml"

    write_gain(path, GAIN, PROVENANCE)

    assert read_gain(path) == GAIN
    assert yaml.safe_load(path.read_text())["provenance"] == PROVENANCE


def test_gain_round_trip_with_beam(tmp_path):
    # The beam is written as a mapping with the names of its fields, and read back.
    path = tmp_path / "gain.yaml"
    beam = BeamInfo(
        fwhm_major=22.6, fwhm_minor=17.37, angle=17.2, halo_height=0.1, halo_fwhm=55.0
    )
    gain = GAIN.model_copy(update={"beam": beam})

    write_gain(path, gain, PROVENANCE)

    assert yaml.safe_load(path.read_text())["gain"]["beam"] == {
        "fwhm_major": 22.6,
        "fwhm_minor": 17.37,
        "angle": 17.2,
        "halo_height": 0.1,
        "halo_fwhm": 55.0,
    }
    assert read_gain(path) == gain


def test_gain_file_has_two_blocks(tmp_path):
    # The gain block holds only the known fields, and the order of the keys is kept.
    path = tmp_path / "gain.yaml"

    write_gain(path, GainInfo(value=0.028, calibrator="MARS"), PROVENANCE)

    data = yaml.safe_load(path.read_text())
    assert list(data) == ["gain", "provenance"]
    assert data["gain"] == {"value": 0.028, "calibrator": "MARS"}


def test_gain_without_provenance(tmp_path):
    path = tmp_path / "gain.yaml"

    write_gain(path, GAIN)

    assert list(yaml.safe_load(path.read_text())) == ["gain"]
    assert read_gain(path) == GAIN


def test_read_gain_does_not_change_the_file(tmp_path):
    path = tmp_path / "gain.yaml"
    write_gain(path, GAIN, PROVENANCE)
    text = path.read_text()

    read_gain(path)

    assert path.read_text() == text


def test_write_gain_refuses_an_existing_file(tmp_path):
    path = tmp_path / "gain.yaml"
    path.write_text("old\n")

    with pytest.raises(FileExistsError, match="already exists"):
        write_gain(path, GAIN)

    assert path.read_text() == "old\n"


def test_write_gain_overwrites_when_asked(tmp_path):
    path = tmp_path / "gain.yaml"
    path.write_text("old\n")

    write_gain(path, GAIN, overwrite=True)

    assert read_gain(path) == GAIN


@pytest.mark.parametrize(
    "text",
    ["", "just a string\n", "- a\n- list\n", "provenance:\n  map: m.fits\n"],
    ids=["empty", "string", "list", "no-gain-block"],
)
def test_read_gain_not_a_gain_file_raises(tmp_path, text):
    path = tmp_path / "gain.yaml"
    path.write_text(text)

    with pytest.raises(ValueError, match="no `gain` block"):
        read_gain(path)


@pytest.mark.parametrize(
    "block",
    ["gain:\n  value: 0.028\n  stat_err: 0.001\n", "gain:\n  value: -0.028\n"],
    ids=["unknown-key", "negative"],
)
def test_read_gain_invalid_gain_raises(tmp_path, block):
    path = tmp_path / "gain.yaml"
    path.write_text(block)

    with pytest.raises(ValidationError):
        read_gain(path)


def test_read_gain_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_gain(tmp_path / "missing.yaml")
