import numpy as np
import pytest
import yaml

from tests.common import write_calibrator_map
from tolomeo._cli._yaml import BandpassConfig
from tolomeo._cli.gain.config import GainConfig
from tolomeo._cli.gain.pipeline import GainPipeline
from tolomeo.calibration import planet_flux
from tolomeo.instrument import Bandpass
from tolomeo.io import read_gain

MJD = 60600.9
GAIN = 0.03  # K/Jy
# the keywords of a map of `tolomeo map` with a calibration section
# the CALIB extension of a map of `tolomeo map` calibrated on the skydips
CALIBRATED = {"TATM": 267.0, "TAUATM": 0.16, "OPACORR": True}


def _calibrator_fits(path, amplitude, diameter, mjd=MJD, calibration=None):
    return write_calibrator_map(
        path, amplitude, diameter, mjd=mjd, calibration=calibration
    )


def test_run_gain_of_a_planet_with_the_mjd_of_the_map(tmp_path):
    # Uranus at MJD: the flux density comes from its ephemeris and model, the MJD
    # from MJD-OBS of the map.
    flux, diameter, _ = planet_flux("uranus", MJD)
    path = _calibrator_fits(tmp_path / "uranus.fits", GAIN * flux, diameter)
    config = GainConfig(map=path, source={"body": "uranus"})

    result = GainPipeline(config).run()

    assert abs(result.value - GAIN) < 4 * result.stat_error
    assert result.mjd == MJD
    assert result.source.name == "uranus"
    assert result.source.diameter == pytest.approx(diameter)


def test_run_gain_mjd_of_the_yaml_replaces_the_one_of_the_map(tmp_path):
    flux, diameter, _ = planet_flux("uranus", MJD)
    path = _calibrator_fits(tmp_path / "uranus.fits", GAIN * flux, diameter, mjd=None)
    config = GainConfig(map=path, source={"body": "uranus"}, mjd=MJD)

    result = GainPipeline(config).run()

    assert result.mjd == MJD
    assert abs(result.value - GAIN) < 4 * result.stat_error


def test_run_gain_of_a_planet_without_mjd_raises(tmp_path):
    # A map written without the MJD, and none in the YAML file.
    path = _calibrator_fits(tmp_path / "uranus.fits", 1.0, 3.7, mjd=None)
    config = GainConfig(map=path, source={"body": "uranus"})

    with pytest.raises(ValueError, match="has no MJD-OBS"):
        GainPipeline(config).run()


@pytest.mark.parametrize("diameter", [None, 6.0])
def test_run_gain_of_a_source_of_known_flux(tmp_path, diameter):
    # A point source, or a disc of 6 arcsec: the diameter goes to antenna_gain, and
    # no MJD is needed.
    flux = 50.0
    path = _calibrator_fits(
        tmp_path / "source.fits", GAIN * flux, diameter or 0.0, mjd=None
    )
    source = {"flux": flux, "name": "SRC"}
    if diameter is not None:
        source["diameter"] = diameter
    config = GainConfig(map=path, source=source)

    result = GainPipeline(config).run()

    assert abs(result.value - GAIN) < 4 * result.stat_error
    assert result.source.diameter == (0.0 if diameter is None else diameter)
    assert result.source.flux == flux
    assert result.frequency == 89.39  # the frequency of the YAML file, by default
    assert result.source.t_b is None  # no planet, no temperature
    assert result.source.name == "SRC"  # the name of the YAML file, not OBJECT


def _band_file(folder):
    """A Gaussian band like the one of MISTRAL, as a file of two columns."""
    frequency = np.linspace(72.0, 108.0, 181)
    efficiency = np.exp(-0.5 * ((frequency - 89.4) / 6.0) ** 2)
    path = folder / "band.dat"
    np.savetxt(path, np.column_stack([frequency, efficiency]))
    return path


def test_run_gain_of_a_planet_over_a_band(tmp_path):
    # With a band in the YAML file the flux density of the planet is averaged over
    # it, and the gain keeps the band.
    band_path = _band_file(tmp_path)
    flux, diameter, _ = planet_flux(
        "uranus", MJD, frequency=BandpassConfig(path=band_path).to_bandpass()
    )
    path = _calibrator_fits(tmp_path / "uranus.fits", GAIN * flux, diameter)
    config = GainConfig(
        map=path, source={"body": "uranus"}, frequency={"path": band_path}
    )

    result = GainPipeline(config).run()

    assert abs(result.value - GAIN) < 4 * result.stat_error
    assert isinstance(result.frequency, Bandpass)
    assert result.source.flux == pytest.approx(flux)


def test_run_gain_of_a_source_over_a_band_with_its_spectral_index(tmp_path):
    # The flux density of the YAML file is the one at the center of the band: the
    # gain uses its average, flux * C(alpha).
    band_path = _band_file(tmp_path)
    correction = BandpassConfig(path=band_path).to_bandpass().color_correction(-0.7)
    flux = 50.0
    path = _calibrator_fits(
        tmp_path / "source.fits", GAIN * flux * correction, 0.0, mjd=None
    )
    config = GainConfig(
        map=path,
        source={"flux": flux, "spectral_index": -0.7},
        frequency={"path": band_path},
    )

    result = GainPipeline(config).run()

    assert abs(result.value - GAIN) < 4 * result.stat_error
    assert result.source.flux == pytest.approx(flux * correction)
    assert result.source.spectral_index == -0.7


def test_run_gain_of_a_source_with_the_error_of_its_flux(tmp_path):
    # The error of the flux density of the YAML file is the error of the model of the
    # gain, in the gain file; the source of the gain keeps it.
    flux, flux_error = 50.0, 1.5
    path = _calibrator_fits(tmp_path / "source.fits", GAIN * flux, 0.0, mjd=None)
    output = tmp_path / "gain.yaml"
    source = {"flux": flux, "flux_error": flux_error, "name": "SRC"}
    config = GainConfig(map=path, source=source, output={"gain": output})

    result = GainPipeline(config).run()

    assert result.model_error == pytest.approx(result.value * flux_error / flux)
    assert read_gain(output).model_error == pytest.approx(result.model_error)
    assert read_gain(output).source.flux_error == flux_error


def test_run_gain_of_a_source_of_known_flux_takes_the_mjd_of_the_map(tmp_path):
    # Without an ephemeris the MJD is not needed, but the one of the map goes with the
    # gain, as for a planet.
    path = _calibrator_fits(tmp_path / "source.fits", GAIN * 50.0, 0.0)
    config = GainConfig(map=path, source={"flux": 50.0})

    result = GainPipeline(config).run()

    assert result.mjd == MJD


# -----------------------------------------------------------------------------
# the file of the gain
# -----------------------------------------------------------------------------


def _uranus(tmp_path, calibration=None, **kwargs):
    """The configuration of a synthetic map of Uranus, with the given fields."""
    flux, diameter, _ = planet_flux("uranus", MJD)
    path = _calibrator_fits(
        tmp_path / "uranus.fits", GAIN * flux, diameter, calibration=calibration
    )
    return GainConfig(map=path, source={"body": "uranus"}, **kwargs)


def _provenance(path):
    """The `provenance` block of a gain file, which read_gain does not read."""
    return yaml.safe_load(path.read_text())["provenance"]


def test_run_gain_writes_the_gain_and_its_provenance(tmp_path):
    output = tmp_path / "gain.yaml"
    config = _uranus(tmp_path, output={"gain": output})

    result = GainPipeline(config).run()

    gain = read_gain(output)
    provenance = _provenance(output)
    # the whole gain: its value and errors, the beam, the source and the fit
    assert gain == result
    assert gain.mean_elevation == 45.0  # MEANEL of the map of the calibrator
    # the frequency and the MJD of the map go with the gain
    assert gain.frequency == 89.39
    assert gain.mjd == MJD
    # what was used, not what the YAML file says: the flux density, the diameter and
    # the temperature of the ephemeris and of the model
    assert gain.source.name == "uranus"
    assert gain.source.flux is not None
    assert gain.source.t_b is not None
    assert gain.fit is not None
    # the provenance holds only what the gain does not: the map (and the version)
    assert provenance["map"] == str(config.map)
    assert set(provenance) <= {"map", "tolomeo"}


def test_run_gain_calibration_of_the_map_in_the_provenance(tmp_path):
    # A map of `tolomeo map` with the skydips: its calibration goes with the gain.
    output = tmp_path / "gain.yaml"
    config = _uranus(tmp_path, calibration=CALIBRATED, output={"gain": output})

    GainPipeline(config).run()

    provenance = _provenance(output)
    assert provenance["calibration"] == {
        "T_atm": 267.0,
        "tau_atm": 0.16,
        "correct_opacity": True,
    }


@pytest.mark.parametrize(
    "taus, expected",
    [
        ({"TAUSCAN": 0.12}, 0.12),
        ({"TAU1": 0.12, "TAU2": 0.15}, [0.12, 0.15]),
        ({"TAU1": 0.12}, 0.12),  # a map before TAUSCAN
    ],
    ids=["one_for_all", "one_per_scan", "old_map"],
)
def test_run_gain_opacity_of_the_scans_in_the_provenance(tmp_path, taus, expected):
    # The opacities of the correction of the map, TAU1, TAU2, ..., go with its
    # calibration as `tau_scan` in the YAML file of a map: a value for one scan.
    output = tmp_path / "gain.yaml"
    config = _uranus(tmp_path, calibration=CALIBRATED | taus, output={"gain": output})

    GainPipeline(config).run()

    assert _provenance(output)["calibration"]["tau_scan"] == expected


def test_run_gain_atmosphere_of_every_skydip_in_the_provenance(tmp_path):
    # A map with one T_atm and one tau_atm per skydip: TATMn and TAUATMn, which are not
    # taken for the TAUn of the scans.
    output = tmp_path / "gain.yaml"
    calibration = {
        "OPACORR": True,
        "TATM1": 267.0,
        "TATM2": 265.0,
        "TAUATM1": 0.16,
        "TAUATM2": 0.18,
        "TAUSCAN": 0.12,
    }
    config = _uranus(tmp_path, calibration=calibration, output={"gain": output})

    GainPipeline(config).run()

    assert _provenance(output)["calibration"] == {
        "T_atm": [267.0, 265.0],
        "tau_atm": [0.16, 0.18],
        "correct_opacity": True,
        "tau_scan": 0.12,
    }


def test_run_gain_without_the_calibration_of_the_map(tmp_path):
    # A map in K written without `tolomeo map` (from a notebook): its calibration is
    # not known, and there is no block rather than a block of None.
    output = tmp_path / "gain.yaml"
    config = _uranus(tmp_path, output={"gain": output})

    GainPipeline(config).run()

    assert "calibration" not in _provenance(output)


def test_run_gain_without_output_writes_nothing(tmp_path):
    config = _uranus(tmp_path)

    GainPipeline(config).run()

    assert sorted(path.name for path in tmp_path.iterdir()) == ["uranus.fits"]


def test_run_gain_existing_file_stops_before_reading_the_map(tmp_path):
    # The map does not exist: the error is about the file of the gain, so the check
    # comes before the map is read.
    output = tmp_path / "gain.yaml"
    output.write_text("old\n")
    config = GainConfig(
        map=tmp_path / "missing.fits",
        source={"body": "uranus"},
        output={"gain": output},
    )

    with pytest.raises(FileExistsError, match="already exists"):
        GainPipeline(config).run()

    assert output.read_text() == "old\n"


def test_run_gain_overwrites_when_asked(tmp_path):
    output = tmp_path / "gain.yaml"
    output.write_text("old\n")
    config = _uranus(tmp_path, output={"gain": output, "if_exists": "overwrite"})

    result = GainPipeline(config).run()

    assert read_gain(output) == result


def test_run_gain_numbers_the_file_when_asked(tmp_path):
    # the existing file is kept, the new one goes next to it
    output = tmp_path / "gain.yaml"
    output.write_text("old\n")
    config = _uranus(tmp_path, output={"gain": output, "if_exists": "number"})

    result = GainPipeline(config).run()

    assert output.read_text() == "old\n"
    assert read_gain(tmp_path / "gain_001.yaml") == result
