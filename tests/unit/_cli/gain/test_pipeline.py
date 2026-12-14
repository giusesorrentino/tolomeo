import pytest
import yaml

from tests.common import write_calibrator_map
from tolomeo._cli.gain.config import GainConfig
from tolomeo._cli.gain.pipeline import GainPipeline
from tolomeo.calibration import BeamInfo, planet_flux
from tolomeo.calibration._gain import _gain_info
from tolomeo.io import read_gain

MJD = 60600.9
GAIN = 0.03  # K/Jy
# the keywords of a map of `tolomeo map` with a calibration section
CALIBRATED = {"CALIB": True, "TATM": 267.0, "TAUATM": 0.16, "OPACORR": True}


def _calibrator_fits(path, amplitude, diameter, mjd=MJD, header=None):
    return write_calibrator_map(path, amplitude, diameter, mjd=mjd, header=header)


def test_run_gain_of_a_planet_with_the_mjd_of_the_map(tmp_path):
    # Uranus at MJD: the flux density comes from its ephemeris and model, the MJD
    # from MJD-OBS of the map.
    flux, diameter, _ = planet_flux("uranus", MJD)
    path = _calibrator_fits(tmp_path / "uranus.fits", GAIN * flux, diameter)
    config = GainConfig(map=path, source={"body": "uranus"})

    result = GainPipeline(config).run()

    assert abs(result.gain - GAIN) < 4 * result.gain_error
    assert result.mjd == MJD
    assert result.source_name == "uranus"
    assert result.diameter == pytest.approx(diameter)


def test_run_gain_mjd_of_the_yaml_replaces_the_one_of_the_map(tmp_path):
    flux, diameter, _ = planet_flux("uranus", MJD)
    path = _calibrator_fits(tmp_path / "uranus.fits", GAIN * flux, diameter, mjd=None)
    config = GainConfig(map=path, source={"body": "uranus"}, mjd=MJD)

    result = GainPipeline(config).run()

    assert result.mjd == MJD
    assert abs(result.gain - GAIN) < 4 * result.gain_error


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

    assert abs(result.gain - GAIN) < 4 * result.gain_error
    assert result.diameter == (0.0 if diameter is None else diameter)
    assert result.flux == flux
    assert result.frequency == 90.0  # the frequency of the YAML file, by default
    assert result.t_b is None  # no planet, no temperature
    assert result.source_name == "SRC"  # the name of the YAML file, not OBJECT


def test_run_gain_of_a_source_with_the_error_of_its_flux(tmp_path):
    # The error of the flux density of the YAML file is the error of the model of the
    # gain, in the gain file; the source block of the provenance keeps it.
    flux, flux_error = 50.0, 1.5
    path = _calibrator_fits(tmp_path / "source.fits", GAIN * flux, 0.0, mjd=None)
    output = tmp_path / "gain.yaml"
    source = {"flux": flux, "flux_error": flux_error, "name": "SRC"}
    config = GainConfig(map=path, source=source, output={"gain": output})

    result = GainPipeline(config).run()

    assert result.gain_model_error == pytest.approx(result.gain * flux_error / flux)
    assert read_gain(output).model_error == pytest.approx(result.gain_model_error)
    assert _provenance(output)["source"]["flux_error"] == flux_error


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


def _uranus(tmp_path, header=None, **kwargs):
    """The configuration of a synthetic map of Uranus, with the given fields."""
    flux, diameter, _ = planet_flux("uranus", MJD)
    path = _calibrator_fits(
        tmp_path / "uranus.fits", GAIN * flux, diameter, header=header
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
    assert gain == _gain_info(result)
    assert gain.mean_elevation == 45.0  # MEANEL of the map of the calibrator
    assert provenance["map"] == str(config.map)
    assert provenance["source"] == {"body": "uranus"}
    # the frequency and the MJD of the map go with the gain, only once
    assert gain.frequency == 90.0
    assert gain.mjd == MJD
    assert not {"frequency", "mjd"} & set(provenance)
    # what was used, not what the YAML file says: the flux density and the
    # diameter of the ephemeris, and the results of the fit
    assert provenance["flux"] == result.flux
    assert provenance["diameter"] == result.diameter
    assert provenance["t_b"] == result.t_b
    assert result.t_b is not None
    # the beam goes with the gain, the quality of the fit in the provenance
    assert gain.beam == BeamInfo(
        fwhm_major=result.fwhm_major,
        fwhm_minor=result.fwhm_minor,
        angle=result.angle,
        halo_height=result.halo_height,
        halo_fwhm=result.halo_fwhm,
    )
    assert provenance["fit"] == {
        "dilution": result.dilution,
        "x0": result.x0,
        "y0": result.y0,
        "chi2_red": result.chi2_red,
        "n_pixels": result.n_pixels,
    }


def test_run_gain_calibration_of_the_map_in_the_provenance(tmp_path):
    # A map of `tolomeo map` with the skydips: its calibration goes with the gain.
    output = tmp_path / "gain.yaml"
    config = _uranus(tmp_path, header=CALIBRATED, output={"gain": output})

    GainPipeline(config).run()

    provenance = _provenance(output)
    assert provenance["calibration"] == {
        "T_atm": 267.0,
        "tau_atm": 0.16,
        "correct_opacity": True,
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
    config = _uranus(tmp_path, output={"gain": output, "overwrite": True})

    result = GainPipeline(config).run()

    assert read_gain(output) == _gain_info(result)
