import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from tolomeo.calibration import AntennaGain, Beam, Calibrator, CalibratorFit
from tolomeo.instrument import Bandpass
from tolomeo.io import read_gain, write_gain

GAIN = AntennaGain(
    value=0.02795,
    stat_error=3.5e-4,
    model_error=1.4e-3,
    mjd=60765.92,
    source=Calibrator(name="MARS"),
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


def test_gain_with_a_band_writes_its_center(tmp_path):
    # The band is not written: the gain read back has its center, and the rest.
    band = Bandpass(
        frequency=np.array([80.0, 90.0, 100.0]), efficiency=np.array([0.5, 1.0, 0.5])
    )
    path = tmp_path / "gain.yaml"

    write_gain(path, GAIN.model_copy(update={"frequency": band}))

    assert yaml.safe_load(path.read_text())["gain"]["frequency"] == pytest.approx(
        band.center
    )
    assert read_gain(path) == GAIN.model_copy(update={"frequency": band.center})


def test_gain_round_trip_with_beam(tmp_path):
    # The beam is written as a mapping with the names of its fields, and read back.
    path = tmp_path / "gain.yaml"
    beam = Beam(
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

    write_gain(
        path, AntennaGain(value=0.028, source=Calibrator(name="MARS")), PROVENANCE
    )

    data = yaml.safe_load(path.read_text())
    assert list(data) == ["gain", "provenance"]
    assert data["gain"] == {"value": 0.028, "source": {"name": "MARS"}}


def test_gain_round_trip_of_a_measured_gain(tmp_path):
    # The source and the fit of antenna_gain are written with the gain, as mappings,
    # and read back.
    path = tmp_path / "gain.yaml"
    source = Calibrator(name="3C84", flux=23.87, flux_error=0.35, diameter=0.0)
    fit = CalibratorFit(
        x0=1.2, y0=-0.4, offset=0.003, dilution=0.98, chi2_red=1.07, n_pixels=3721
    )
    gain = GAIN.model_copy(update={"source": source, "fit": fit})

    write_gain(path, gain, PROVENANCE)

    block = yaml.safe_load(path.read_text())["gain"]
    assert block["source"] == {
        "name": "3C84",
        "flux": 23.87,
        "flux_error": 0.35,
        "diameter": 0.0,
    }
    assert block["fit"]["n_pixels"] == 3721
    assert read_gain(path) == gain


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

    with pytest.raises(FileExistsError, match="gain.yaml"):
        write_gain(path, GAIN)

    assert path.read_text() == "old\n"


def test_write_gain_overwrites_when_asked(tmp_path):
    path = tmp_path / "gain.yaml"
    path.write_text("old\n")

    write_gain(path, GAIN, if_exists="overwrite")

    assert read_gain(path) == GAIN


def test_write_gain_numbers_the_file_when_asked(tmp_path):
    path = tmp_path / "gain.yaml"
    path.write_text("old\n")

    write_gain(path, GAIN, if_exists="number")

    assert path.read_text() == "old\n"
    assert read_gain(tmp_path / "gain_001.yaml") == GAIN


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
