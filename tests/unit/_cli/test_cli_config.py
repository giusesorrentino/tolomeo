from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from tests.common import (
    ARCSEC,
    DEC0,
    RA0,
    RUN_YAML,
    make_scan,
    write_run,
    write_scan_dir,
)
from tolomeo._cli.config import (
    CalibrationConfig,
    FitConfig,
    GainConfig,
    GainOutputConfig,
    MapMakingConfig,
    NoiseConfig,
    OutputConfig,
    PatchConfig,
    RunConfig,
    SourceConfig,
)
from tolomeo.calibration import GainInfo
from tolomeo.map import MapGeometry
from tolomeo.masks import RadiusMask
from tolomeo.processing import Bandpass, Lowpass

# -----------------------------------------------------------------------------
# NoiseConfig
# -----------------------------------------------------------------------------


def test_noise_config_defaults():
    config = NoiseConfig()

    assert config.nperseg is None  # auto
    assert config.filters == []
    assert config.mask is None
    assert config.leave_one_out is True


def test_noise_config_mask_and_leave_one_out_raises():
    with pytest.raises(ValueError, match="exclude each other"):
        NoiseConfig(mask={"type": "radius", "radius": 1.0}, leave_one_out=True)


@pytest.mark.parametrize("nperseg", ["auto", "AUTO", " Auto "])
def test_noise_config_auto_nperseg(nperseg):
    assert NoiseConfig(nperseg=nperseg).nperseg is None


@pytest.mark.parametrize("nperseg", [255, 0, "many"])
def test_noise_config_invalid_nperseg_raises(nperseg):
    with pytest.raises(ValidationError):
        NoiseConfig(nperseg=nperseg)


def test_noise_config_filters_and_mask():
    config = NoiseConfig(
        filters=[
            {"type": "lowpass", "fc": "30 Hz"},
            {"type": "bandpass", "f_lower": 0.1, "f_upper": 20},
        ],
        mask={"type": "radius", "radius": 2},
        leave_one_out=False,
    )

    assert [type(f) for f in config.filters] == [Lowpass, Bandpass]
    assert isinstance(config.mask, RadiusMask)


def test_noise_config_unknown_key_raises():
    with pytest.raises(ValidationError):
        NoiseConfig(n_freqs=4097)


# -----------------------------------------------------------------------------
# MapMakingConfig, CalibrationConfig, OutputConfig
# -----------------------------------------------------------------------------


def test_patch_config_defaults():
    config = PatchConfig()

    assert config.mode == "constrained"
    assert config.where == "gap"
    assert config.side == "previous"
    assert config.seed == 0
    assert config.mask is None


@pytest.mark.parametrize(
    "text, expected",
    [
        (RUN_YAML, None),
        (RUN_YAML + "patch:\n", PatchConfig()),
        (RUN_YAML + "patch:\n  where: both\n", PatchConfig(where="both")),
        (
            RUN_YAML + "patch:\n  mask:\n    type: radius\n    radius: 3.5\n",
            PatchConfig(mask=RadiusMask(radius=3.5)),
        ),
    ],
    ids=["absent", "empty", "where", "mask"],
)
def test_from_yaml_patch_section(tmp_path, text, expected):
    # Check that without the section there is no patch, and that `patch:` alone
    # means the default values.
    config = RunConfig.from_yaml(write_run(tmp_path, text))

    assert config.patch == expected


def test_mapmaking_config_defaults():
    config = MapMakingConfig()

    assert config.solver == "cg"
    assert config.residual_norm == "plain"
    assert config.tol == 1e-3
    assert config.maxiter == 300
    assert config.min_hits_frac is None
    assert config.workers == -1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tol": 0},
        {"maxiter": 0},
        {"min_hits_frac": 1.0},
        {"residual_norm": "max"},
        {"solver": "gc"},
    ],
    ids=["tol", "maxiter", "min_hits_frac", "residual_norm", "solver"],
)
def test_mapmaking_config_invalid_value_raises(kwargs):
    with pytest.raises(ValidationError):
        MapMakingConfig(**kwargs)


def test_calibration_config_temperature_in_kelvin(tmp_path):
    config = CalibrationConfig(skydip_dir=tmp_path, T_atm="300 K")

    assert config.skydip_dir == [tmp_path]  # a single path becomes a list of one
    assert config.T_atm == 300.0
    assert config.tau_atm == 0.16
    assert config.correct_opacity


def test_output_config_invalid_suffix_raises(tmp_path):
    with pytest.raises(ValidationError, match=r"must end with one of"):
        OutputConfig(path=tmp_path / "map.png")


# -----------------------------------------------------------------------------
# RunConfig.from_yaml
# -----------------------------------------------------------------------------


def test_from_yaml_minimal(tmp_path, monkeypatch):
    # Check that the relative paths are relative to the folder of the YAML file, not
    # to the working directory, and that the geometry is fitted to the scan.
    path = write_run(tmp_path)
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)

    config = RunConfig.from_yaml(path)

    scan = make_scan()
    np.testing.assert_array_equal(config.scan.tod.signal, scan.tod.signal)
    assert config.output.path == (tmp_path / "out" / "map.fits").resolve()
    assert config.geometry == MapGeometry.from_scan(config.scan)
    assert config.calibration is None
    assert config.noise.nperseg == 128
    assert config.yaml_text == RUN_YAML


def test_from_yaml_scan_offsets(tmp_path):
    # Check that the offsets of an entry of tod_dirs are applied to the boresight, and
    # that an empty one is zero.
    text = RUN_YAML.replace(
        "  tod_dirs: tod\n",
        "  tod_dirs:\n    - path: tod\n      ra_offset:\n      dec_offset: 0.1 arcmin\n",
    )

    config = RunConfig.from_yaml(write_run(tmp_path, text))

    scan = make_scan()
    np.testing.assert_allclose(config.scan.pointing.ra, scan.pointing.ra)
    np.testing.assert_allclose(
        config.scan.pointing.dec, scan.pointing.dec + 6 * ARCSEC, atol=1e-10
    )


def test_from_yaml_several_scans(tmp_path):
    text = RUN_YAML.replace("  tod_dirs: tod\n", "  tod_dirs: [tod, second/tod]\n")
    path = write_run(tmp_path, text)
    write_scan_dir(tmp_path / "second", make_scan(seed=1))

    config = RunConfig.from_yaml(path)

    assert config.scan.tod.signal.shape[0] == 2 * make_scan().tod.signal.shape[0]


def test_from_yaml_explicit_geometry(tmp_path):
    # Numbers in the implicit unit and strings with a unit give the same geometry.
    text = RUN_YAML + (
        "geometry:\n"
        "  nx: 40\n"
        "  ny: 30\n"
        "  pixel_size: 0.2 arcmin\n"
        "  projection: tan\n"
        "  center: [52.0, 41.5 deg]\n"
    )

    config = RunConfig.from_yaml(write_run(tmp_path, text))

    geometry = config.geometry
    assert (geometry.nx, geometry.ny) == (40, 30)
    assert np.isclose(geometry.pixel_size, 12.0)
    assert geometry.projection == "tan"
    np.testing.assert_allclose(geometry.center, (RA0, DEC0))


def test_from_yaml_automatic_size_with_center(tmp_path):
    text = (
        RUN_YAML + "geometry:\n  pixel_size: 5\n  center: [52.0, 41.5]\n  margin: 0.2\n"
    )

    config = RunConfig.from_yaml(write_run(tmp_path, text))

    expected = MapGeometry.from_scan(
        config.scan, pixel_size=5, center=(RA0, DEC0), margin=0.2
    )
    assert config.geometry == expected


def test_from_yaml_several_skydip_dirs(tmp_path):
    # Check that a list of skydip directories and files is resolved against the folder
    # of the YAML file.
    text = RUN_YAML + "calibration:\n  skydip_dir:\n    - cal\n    - more/skydip.fits\n"

    config = RunConfig.from_yaml(write_run(tmp_path, text))

    assert config.calibration.skydip_dir == [
        (tmp_path / "cal").resolve(),
        (tmp_path / "more" / "skydip.fits").resolve(),
    ]


@pytest.mark.parametrize(
    ("value", "match"), [("[]", "is empty"), ("\n    - cal\n    -", "must be a path")]
)
def test_from_yaml_invalid_skydip_dir_raises(tmp_path, value, match):
    text = RUN_YAML + f"calibration:\n  skydip_dir: {value}\n"

    with pytest.raises(ValueError, match=match):
        RunConfig.from_yaml(write_run(tmp_path, text))


def test_from_yaml_sections(tmp_path):
    text = (
        "scan:\n"
        "  tod_dirs: tod\n"
        "  beammap: beammap.dat\n"
        "calibration:\n"
        "  skydip_dir: cal\n"
        "  T_atm: 270\n"
        "filtering:\n"
        "  steps:\n"
        "    - type: baseline\n"
        "      deg: 2\n"
        "mapmaking:\n"
        "  tol: 1.0e-5\n"
        "  min_hits_frac: 0.2\n"
        "output:\n"
        "  path: map.fits\n"
        "  overwrite: true\n"
        "  header:\n"
        "    OBJECT: 3C84\n"
        "  plot: plots/map.png\n"
    )

    config = RunConfig.from_yaml(write_run(tmp_path, text))

    assert config.calibration.skydip_dir == [(tmp_path / "cal").resolve()]
    assert config.calibration.T_atm == 270.0
    assert config.filtering.steps[0].deg == 2
    assert config.mapmaking.tol == 1e-5
    assert config.mapmaking.min_hits_frac == 0.2
    assert config.output.overwrite
    assert config.output.header == {"OBJECT": "3C84"}
    assert config.output.plot == (tmp_path / "plots" / "map.png").resolve()


@pytest.mark.parametrize(
    "text, match",
    [
        ("", r"is empty"),
        ("output:\n  path: map.fits\n", r"`scan` is missing or empty"),
        (
            "scan:\n  beammap: beammap.dat\noutput:\n  path: map.fits\n",
            r"`scan.tod_dirs` is missing or empty",
        ),
        (
            "scan:\n  tod_dirs: tod\noutput:\n  path: map.fits\n",
            r"`scan.beammap` is missing or empty",
        ),
        (
            "scan:\n  tod_dirs: [{ra_offset: 1}]\n  beammap: beammap.dat\n",
            r"`scan.tod_dirs\[\].path` is missing or empty",
        ),
        (
            RUN_YAML.replace("  path: out/map.fits\n", "  overwrite: true\n"),
            "output.path",
        ),
        (RUN_YAML + "cleaning:\n  steps: []\n", r"now called `filtering`"),
        (RUN_YAML + "gls:\n  tol: 1.0e-3\n", r"now called `mapmaking`"),
        (RUN_YAML.replace("nperseg: 128", "n_freqs: 4097"), r"is now `noise.nperseg`"),
        (RUN_YAML.replace("nperseg: 128", "nperseg: 127"), r"must be even"),
        (RUN_YAML + "geometry:\n  nx: 40\n", r"both numbers or both `auto`"),
        (
            RUN_YAML + "geometry:\n  center: [1, 2, 3]\n",
            r"must be `auto` or \[ra, dec\]",
        ),
    ],
    ids=[
        "empty",
        "no_scan",
        "no_tod_dirs",
        "no_beammap",
        "no_tod_path",
        "no_output_path",
        "cleaning",
        "gls",
        "n_freqs",
        "odd_nperseg",
        "only_nx",
        "bad_center",
    ],
)
def test_from_yaml_invalid_file_raises(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        RunConfig.from_yaml(write_run(tmp_path, text))


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (RUN_YAML + "filterng:\n  steps: []\n", r"unknown sections: `filterng`"),
        (
            RUN_YAML.replace(
                "  beammap: beammap.dat\n", "  beammap: beammap.dat\n  typo: 1\n"
            ),
            r"unknown keys in `scan`: `typo`",
        ),
        (
            RUN_YAML.replace(
                "  tod_dirs: tod\n", "  tod_dirs:\n    - {path: tod, ra: 1}\n"
            ),
            r"unknown keys in `scan.tod_dirs\[\]`: `ra`",
        ),
    ],
    ids=["section", "scan_key", "tod_dirs_key"],
)
def test_from_yaml_unknown_key_raises(tmp_path, text, match):
    # The docstring of RunConfig: unknown keys are an error, so that a typo does not
    # go unnoticed (here the misspelled section would leave the default filtering).
    with pytest.raises(ValueError, match=match):
        RunConfig.from_yaml(write_run(tmp_path, text))


def test_from_yaml_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        RunConfig.from_yaml(tmp_path / "missing.yaml")


def test_from_yaml_missing_data_raises(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text(RUN_YAML)

    with pytest.raises(NotADirectoryError):
        RunConfig.from_yaml(path)


# -----------------------------------------------------------------------------
# calibration.gain and output.unit
# -----------------------------------------------------------------------------

_CALIBRATION = "calibration:\n  skydip_dir: cal\n"


def _run_yaml(unit=None, calibration=""):
    """RUN_YAML with ``output.unit`` (the last section) and a calibration section."""
    text = RUN_YAML + (f"  unit: {unit}\n" if unit is not None else "")
    return text + calibration


@pytest.mark.parametrize(
    "gain",
    ["0.028", "28 mK/Jy", "\n    value: 0.028"],
    ids=["number", "string", "mapping"],
)
def test_calibration_gain_forms(tmp_path, gain):
    # A number in K/Jy, a string with a unit and a mapping all become a GainInfo.
    text = _run_yaml("mJy/beam", _CALIBRATION + f"  gain: {gain}\n")

    config = RunConfig.from_yaml(write_run(tmp_path, text))

    assert isinstance(config.calibration.gain, GainInfo)
    assert config.calibration.gain.value == pytest.approx(0.028, rel=1e-12)


def test_calibration_gain_mapping_with_errors(tmp_path):
    gain = (
        "\n    value: 0.02795\n    stat_error: 0.00035\n    model_error: 0.0014"
        "\n    calibrator: MARS"
    )
    text = _run_yaml("mJy/beam", _CALIBRATION + f"  gain: {gain}\n")

    config = RunConfig.from_yaml(write_run(tmp_path, text))

    assert config.calibration.gain == GainInfo(
        value=0.02795, stat_error=0.00035, model_error=0.0014, calibrator="MARS"
    )


@pytest.mark.parametrize(
    "gain",
    ["-0.5", "3 Hz", "\n    value: 0.028\n    stat_err: 0.001"],
    ids=["negative", "not-a-gain", "unknown-key"],
)
def test_calibration_gain_invalid_raises(tmp_path, gain):
    text = _run_yaml("mJy/beam", _CALIBRATION + f"  gain: {gain}\n")

    with pytest.raises(ValidationError):
        RunConfig.from_yaml(write_run(tmp_path, text))


@pytest.mark.parametrize(
    ("unit", "calibration"),
    [
        (None, ""),  # nothing to convert
        ("mrad", ""),  # a phase in another angular unit, without the calibration
        ("mK", _CALIBRATION),
        ("mJy/beam", _CALIBRATION + "  gain: 0.028\n"),
    ],
)
def test_output_unit_accepted(tmp_path, unit, calibration):
    config = RunConfig.from_yaml(write_run(tmp_path, _run_yaml(unit, calibration)))

    assert config.output.unit == unit


@pytest.mark.parametrize(
    ("unit", "calibration", "match"),
    [
        # without the calibration the TOD stays in rad
        ("mK", "", "antenna_temperature"),
        ("mJy/beam", "", "antenna_temperature"),
        # a flux density per beam needs the gain
        ("mJy/beam", _CALIBRATION, "requires the antenna `gain`"),
        # a gain that would not be used
        ("mK", _CALIBRATION + "  gain: 0.028\n", "not converted to a flux density"),
        (None, _CALIBRATION + "  gain: 0.028\n", "not converted to a flux density"),
        # a unit that astropy cannot read
        ("blah", _CALIBRATION, "did not parse"),
    ],
)
def test_output_unit_invalid_raises(tmp_path, unit, calibration, match):
    # The combinations are refused when the YAML file is read, not after the map.
    with pytest.raises(ValidationError, match=match):
        RunConfig.from_yaml(write_run(tmp_path, _run_yaml(unit, calibration)))


def test_calibration_gain_wrong_type_raises(tmp_path):
    # A list is neither a number, nor a string, nor a mapping: a ValidationError of
    # the field, not a TypeError from inside the conversion.
    text = _run_yaml("mJy/beam", _CALIBRATION + "  gain: [0.028]\n")

    with pytest.raises(ValidationError, match="must be a number in K/Jy"):
        RunConfig.from_yaml(write_run(tmp_path, text))


# -----------------------------------------------------------------------------
# GainConfig (tolomeo gain)
# -----------------------------------------------------------------------------


def test_gain_config_defaults():
    config = GainConfig(map="mars.fits", source={"body": "mars"})

    assert config.map == Path("mars.fits")
    assert config.source.body == "mars"
    assert config.frequency == 90.0
    assert config.mjd is None
    assert config.fit == FitConfig(fwhm=12.0, radius=None)
    assert config.output == GainOutputConfig(gain=None, overwrite=False)


def test_gain_config_units():
    # The keys with a dimension take a number in their implicit unit or a string with
    # a unit, converted to it.
    config = GainConfig(
        map="mars.fits",
        source={"body": "mars", "t_b": "0.2 kK", "t_b_error": "4000 mK"},
        frequency="90000 MHz",
        fit={"fwhm": "0.5 arcmin", "radius": "1 arcmin"},
    )

    assert config.frequency == pytest.approx(90.0)
    assert config.source.t_b == pytest.approx(200.0)
    assert config.source.t_b_error == pytest.approx(4.0)
    assert config.fit.fwhm == pytest.approx(30.0)
    assert config.fit.radius == pytest.approx(60.0)


def test_source_config_flux_in_jansky():
    assert SourceConfig(flux="2100 mJy", name="3C84").flux == pytest.approx(2.1)


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (SourceConfig, {"body": "mars", "tb": 200}),
        (FitConfig, {"fwhm_guess": 12}),
        (GainOutputConfig, {"path": "gain.yaml"}),
        (GainConfig, {"map": "m.fits", "source": {"body": "mars"}, "freq": 90}),
    ],
)
def test_gain_config_unknown_key_raises(model, fields):
    # A typo in a key is an error, not ignored.
    with pytest.raises(ValidationError):
        model(**fields)


@pytest.mark.parametrize(
    "source",
    [
        {"body": "vulcan"},
        {"body": "mars", "t_b": -10},
        {"body": "mars", "t_b_error": -1},
        {"flux": 0},
        {"flux": "2 K"},
    ],
)
def test_source_config_invalid_value_raises(source):
    with pytest.raises(ValidationError):
        SourceConfig(**source)


@pytest.mark.parametrize("fit", [{"fwhm": 0}, {"radius": -5}])
def test_fit_config_invalid_value_raises(fit):
    with pytest.raises(ValidationError):
        FitConfig(**fit)


@pytest.mark.parametrize(
    "source",
    [
        {"body": "mars"},
        {"body": "uranus", "t_b": 120.0, "t_b_error": 1.0},
        {"flux": 2.1},
        {"flux": 2.1, "name": "3C84"},
    ],
)
def test_source_config_valid(source):
    assert SourceConfig(**source).model_dump(exclude_none=True) == source


@pytest.mark.parametrize(
    ("source", "match"),
    [
        ({}, "exactly one of `body`"),
        ({"body": "mars", "flux": 2.1}, "exactly one of `body`"),
        ({"flux": 2.1, "t_b": 200.0}, "brightness temperature of a planet"),
        ({"flux": 2.1, "t_b_error": 1.0}, "brightness temperature of a planet"),
        ({"body": "mars", "name": "MARS"}, "the name of a planet is `body`"),
        ({"body": "mars", "diameter": 8.2}, "diameter of a planet comes from"),
    ],
)
def test_source_config_wrong_kind_raises(source, match):
    with pytest.raises(ValidationError, match=match):
        SourceConfig(**source)


# -----------------------------------------------------------------------------
# GainConfig.from_yaml
# -----------------------------------------------------------------------------

_GAIN_YAML = """\
map: maps/mars.fits
source:
  body: mars
"""


def _write_gain_yaml(folder, text=_GAIN_YAML):
    path = folder / "gain.yaml"
    path.write_text(text)
    return path


def test_gain_from_yaml_minimal(tmp_path):
    # Only `map` and `source`: the relative path is resolved from the folder of the
    # YAML file, and the rest takes the defaults.
    config = GainConfig.from_yaml(_write_gain_yaml(tmp_path))

    assert config.map == (tmp_path / "maps" / "mars.fits").resolve()
    assert config.source == SourceConfig(body="mars")
    assert config.frequency == 90.0
    assert config.output.gain is None


def test_gain_from_yaml_full(tmp_path):
    text = _GAIN_YAML + (
        "  t_b: 200.5\n"
        "  t_b_error: 4\n"
        "frequency: 90 GHz\n"
        "mjd: 60765.9201\n"
        "fit:\n"
        "  fwhm: 20 arcsec\n"
        "  radius: 1 arcmin\n"
        "output:\n"
        "  gain: gains/mars.yaml\n"
        "  overwrite: true\n"
    )

    config = GainConfig.from_yaml(_write_gain_yaml(tmp_path, text))

    assert config.source == SourceConfig(body="mars", t_b=200.5, t_b_error=4.0)
    assert config.mjd == 60765.9201
    assert config.fit == FitConfig(fwhm=20.0, radius=60.0)
    assert config.output.gain == (tmp_path / "gains" / "mars.yaml").resolve()
    assert config.output.overwrite is True


def test_gain_from_yaml_absolute_map(tmp_path):
    absolute = tmp_path / "elsewhere" / "mars.fits"
    text = f"map: {absolute}\nsource:\n  flux: 2.1\n  name: 3C84\n"

    config = GainConfig.from_yaml(_write_gain_yaml(tmp_path, text))

    assert config.map == absolute.resolve()


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "is empty"),
        ("source:\n  body: mars\n", "`map` is missing"),
        (_GAIN_YAML + "freq: 90\n", "Extra inputs are not permitted"),
        (_GAIN_YAML + "  tb: 200\n", "Extra inputs are not permitted"),
        (_GAIN_YAML + "  flux: 2.1\n", "exactly one of `body`"),
        ("map: mars.fits\n", "source"),
    ],
    ids=[
        "empty",
        "no-map",
        "unknown-key",
        "unknown-key-in-source",
        "body-and-flux",
        "no-source",
    ],
)
def test_gain_from_yaml_invalid_raises(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        GainConfig.from_yaml(_write_gain_yaml(tmp_path, text))


def test_gain_from_yaml_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        GainConfig.from_yaml(tmp_path / "missing.yaml")


def test_source_config_diameter_in_arcsec():
    # An extended source of known flux: its diameter takes a unit, like the others.
    source = SourceConfig(flux=2.1, name="EXT", diameter="0.25 arcmin")

    assert source.diameter == pytest.approx(15.0)
    assert SourceConfig(flux=2.1).diameter is None


def test_source_config_negative_diameter_raises():
    with pytest.raises(ValidationError):
        SourceConfig(flux=2.1, diameter=-1.0)
