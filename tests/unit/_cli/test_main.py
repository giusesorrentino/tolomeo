import logging
from pathlib import Path

import pytest
from astropy.io import fits

from tests.common import MAP_YAML, write_calibrator_map, write_map_yaml
from tolomeo._cli import main
from tolomeo._cli.gain.config import FitConfig, GainOutputConfig
from tolomeo._cli.main import _gain_config, _parser
from tolomeo.calibration import AntennaGain, planet_flux
from tolomeo.io import read_gain, write_gain


@pytest.fixture(autouse=True)
def restore_log_level():
    # `-v` and `-q` change the level of the logger of the package: put it back.
    logger = logging.getLogger("tolomeo")
    level = logger.level
    yield
    logger.setLevel(level)


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------


def test_main_writes_the_map(tmp_path, capsys):
    path = write_map_yaml(tmp_path)

    code = main(["map", str(path)])

    out, err = capsys.readouterr()
    assert code == 0
    assert (tmp_path / "out" / "map.fits").is_file()
    assert "[OUTPUT] Writing the map" in out
    assert err == ""


def test_main_quiet(tmp_path, capsys):
    code = main(["map", "-q", str(write_map_yaml(tmp_path))])

    out, _ = capsys.readouterr()
    assert code == 0
    assert out == ""


def test_main_verbose(tmp_path, capsys):
    # `-v` adds the detailed messages, for example the time of every cleaning step.
    text = MAP_YAML + "filtering:\n  steps:\n    - type: baseline\n"
    code = main(["map", "-v", str(write_map_yaml(tmp_path, text))])

    out, _ = capsys.readouterr()
    assert code == 0
    assert "Completed baseline in" in out


def test_main_invalid_configuration(tmp_path, capsys):
    code = main(["map", str(write_map_yaml(tmp_path, ""))])

    _, err = capsys.readouterr()
    assert code == 2
    assert err.startswith("ERROR: ")
    assert "is empty" in err
    assert "Traceback" not in err


def test_main_missing_configuration(tmp_path, capsys):
    code = main(["map", str(tmp_path / "missing.yaml")])

    _, err = capsys.readouterr()
    assert code == 2
    assert err.startswith("ERROR: ")


def test_main_verbose_shows_the_traceback(tmp_path, capsys):
    code = main(["map", "-v", str(write_map_yaml(tmp_path, ""))])

    _, err = capsys.readouterr()
    assert code == 2
    assert "Traceback" in err
    assert err.rstrip().splitlines()[-1].startswith("ERROR: ")


def test_main_failed_run(tmp_path, capsys):
    path = write_map_yaml(tmp_path)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "map.fits").touch()

    code = main(["map", str(path)])

    _, err = capsys.readouterr()
    assert code == 1
    assert "ERROR: " in err
    assert "already exists" in err


@pytest.mark.filterwarnings("always")
def test_main_prints_warnings_on_one_line(tmp_path, capsys):
    # A filter without a window step warns: the warning is printed as
    # "WARNING: <message>", without the file and the line that issued it.
    text = MAP_YAML + ("filtering:\n  steps:\n    - type: highpass\n      fc: 1\n")

    code = main(["map", str(write_map_yaml(tmp_path, text))])

    _, err = capsys.readouterr()
    assert code == 0
    assert "WARNING: Filtering without windowing" in err
    assert ".py" not in err


def test_main_verbose_and_quiet_exclusive(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["map", "-v", "-q", str(tmp_path / "map.yaml")])

    assert exc.value.code == 2


# -----------------------------------------------------------------------------
# subcommands
# -----------------------------------------------------------------------------


def test_main_without_a_subcommand_exits(capsys):
    with pytest.raises(SystemExit) as exc:
        main([])

    assert exc.value.code == 2
    assert "required" in capsys.readouterr().err


def test_main_unknown_subcommand_exits(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["run", str(tmp_path / "map.yaml")])  # the old name of `map`

    assert exc.value.code == 2


def test_main_help_lists_the_subcommands(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["-h"])

    out, _ = capsys.readouterr()
    assert exc.value.code == 0
    assert "map" in out
    assert "gain" in out
    assert "header" in out


def test_main_options_go_after_the_subcommand(tmp_path):
    # -v and -q belong to the subcommands: before the name of one they are unknown.
    with pytest.raises(SystemExit) as exc:
        main(["-q", "map", str(tmp_path / "map.yaml")])

    assert exc.value.code == 2


def _gain_yaml(folder, output=True):
    """A calibrator map of Uranus and the YAML file of `tolomeo gain` for it."""
    flux, diameter, _ = planet_flux("uranus", 60600.9)
    write_calibrator_map(folder / "uranus.fits", 0.03 * flux, diameter)
    text = "map: uranus.fits\nsource:\n  body: uranus\n"
    if output:
        text += "output:\n  gain: gain.yaml\n"
    path = folder / "gain_run.yaml"
    path.write_text(text)
    return path


def test_main_gain_prints_and_writes_the_gain(tmp_path, capsys):
    code = main(["gain", str(_gain_yaml(tmp_path))])

    out, err = capsys.readouterr()
    assert code == 0
    assert "Gain:" in out  # the summary of AntennaGain
    assert err == ""
    gain = read_gain(tmp_path / "gain.yaml")
    assert gain.source.name == "uranus"


def test_main_gain_invalid_configuration(tmp_path, capsys):
    path = tmp_path / "gain_run.yaml"
    path.write_text("")

    code = main(["gain", str(path)])

    _, err = capsys.readouterr()
    assert code == 2
    assert err.startswith("ERROR: ")


def test_main_gain_existing_output_fails(tmp_path, capsys):
    path = _gain_yaml(tmp_path)
    (tmp_path / "gain.yaml").write_text("old\n")

    code = main(["gain", str(path)])

    _, err = capsys.readouterr()
    assert code == 1
    assert "already exists" in err


def test_main_gain_missing_map_fails(tmp_path, capsys):
    path = _gain_yaml(tmp_path, output=False)
    (tmp_path / "uranus.fits").unlink()

    code = main(["gain", str(path)])

    _, err = capsys.readouterr()
    assert code == 1
    assert err.startswith("ERROR: ")


# -----------------------------------------------------------------------------
# options of tolomeo gain
# -----------------------------------------------------------------------------


def test_gain_options_are_parsed_as_strings():
    # The values stay strings: GainConfig converts them with their unit.
    args = _parser().parse_args(
        ["gain", "mars.fits", "--body", "mars", "--t-b", "200 K", "--fwhm", "20"]
    )

    assert args.command == "gain"
    assert args.input == Path("mars.fits")
    assert args.body == "mars"
    assert args.t_b == "200 K"
    assert args.fwhm == "20"


def test_gain_options_default_to_none():
    # An option that is not given is None, so that the configuration takes its
    # default.
    args = _parser().parse_args(["gain", "gain.yaml"])

    for name in (
        "body",
        "flux",
        "flux_error",
        "diameter",
        "name",
        "t_b",
        "t_b_error",
        "frequency",
        "mjd",
        "fwhm",
        "radius",
        "output",
        "if_exists",
        "spectral_index",
        "bandpass",
        "throughput_exponent",
    ):
        assert getattr(args, name) is None, name


def test_gain_output_option_is_a_path():
    args = _parser().parse_args(
        [
            "gain",
            "src.fits",
            "--flux",
            "2.1 Jy",
            "--output",
            "gain.yaml",
            "--if-exists",
            "number",
        ]
    )

    assert args.output == Path("gain.yaml")
    assert args.if_exists == "number"


def test_gain_frequency_and_bandpass_exclusive():
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args(
            ["gain", "src.fits", "--frequency", "90", "--bandpass", "band.dat"]
        )

    assert exc.value.code == 2


def test_gain_if_exists_refuses_other_values():
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args(["gain", "src.fits", "--if-exists", "append"])

    assert exc.value.code == 2


def test_gain_options_belong_to_gain():
    # The options of the calibrator are not options of `tolomeo map`.
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args(["map", "map.yaml", "--body", "mars"])

    assert exc.value.code == 2


# -----------------------------------------------------------------------------
# _gain_config
# -----------------------------------------------------------------------------


def _gain_args(*argv):
    """The parsed command line ``tolomeo gain *argv``."""
    return _parser().parse_args(["gain", *argv])


def test_gain_config_from_a_yaml_file(tmp_path):
    path = _gain_yaml(tmp_path)

    config = _gain_config(_gain_args(str(path)))

    assert config.map == (tmp_path / "uranus.fits").resolve()
    assert config.source.body == "uranus"
    assert config.output.gain == (tmp_path / "gain.yaml").resolve()


@pytest.mark.parametrize(
    ("options", "flags"),
    [
        (["--body", "mars"], "--body"),
        (["--t-b", "200", "--fwhm", "20"], "--t-b, --fwhm"),
        (["--if-exists", "overwrite"], "--if-exists"),
        (
            ["--bandpass", "band.dat", "--throughput-exponent", "0"],
            "--bandpass, --throughput-exponent",
        ),
    ],
    ids=["source", "two", "output", "band"],
)
def test_gain_config_yaml_file_refuses_the_options(tmp_path, options, flags):
    # The YAML file alone describes the measurement: the options are refused, and
    # the message names them.
    path = _gain_yaml(tmp_path)

    with pytest.raises(ValueError, match=f"{flags} only go with a FITS map"):
        _gain_config(_gain_args(str(path), *options))


def test_gain_config_from_the_options(tmp_path):
    # With a FITS map the options build the same configuration as a YAML file;
    # their values are converted with their unit.
    args = _gain_args(
        str(tmp_path / "mars.fits"),
        "--body",
        "mars",
        "--t-b",
        "200 K",
        "--t-b-error",
        "4",
        "--fwhm",
        "20 arcsec",
        "--radius",
        "1 arcmin",
        "--frequency",
        "86 GHz",
        "--mjd",
        "60765.92",
        "--output",
        str(tmp_path / "gain.yaml"),
        "--if-exists",
        "overwrite",
    )

    config = _gain_config(args)

    assert config.map == (tmp_path / "mars.fits").resolve()
    assert config.source.body == "mars"
    assert config.source.t_b == 200.0
    assert config.source.t_b_error == 4.0
    assert config.fit.fwhm == 20.0
    assert config.fit.radius == pytest.approx(60.0)
    assert config.frequency == 86.0
    assert config.mjd == 60765.92
    assert config.output.gain == (tmp_path / "gain.yaml").resolve()
    assert config.output.if_exists == "overwrite"


def test_gain_config_options_not_given_take_the_defaults(tmp_path):
    config = _gain_config(_gain_args(str(tmp_path / "src.fits"), "--flux", "2.1 Jy"))

    assert config.source.flux == 2.1
    assert config.source.body is None
    assert config.fit == FitConfig()
    assert config.output == GainOutputConfig()  # no file of the gain
    assert config.frequency == 89.39
    assert config.mjd is None


def test_gain_config_relative_paths_from_the_working_directory(tmp_path, monkeypatch):
    # With the options there is no YAML file: a relative path starts from the
    # directory where tolomeo is launched.
    monkeypatch.chdir(tmp_path)

    config = _gain_config(
        _gain_args("maps/mars.fits", "--body", "mars", "--output", "gains/mars.yaml")
    )

    assert config.map == (tmp_path / "maps" / "mars.fits").resolve()
    assert config.output.gain == (tmp_path / "gains" / "mars.yaml").resolve()


def test_gain_config_band_from_the_options(tmp_path, monkeypatch):
    # --bandpass and --throughput-exponent build the mapping of the YAML file, the
    # path from the directory where tolomeo is launched; --spectral-index goes to the
    # source.
    monkeypatch.chdir(tmp_path)

    config = _gain_config(
        _gain_args(
            "src.fits",
            "--flux",
            "2.1",
            "--spectral-index",
            "-0.7",
            "--bandpass",
            "bands/band.dat",
            "--throughput-exponent",
            "0",
        )
    )

    assert config.frequency.path == (tmp_path / "bands" / "band.dat").resolve()
    assert config.frequency.throughput_exponent == 0.0
    assert config.source.spectral_index == -0.7


def test_gain_config_throughput_exponent_without_bandpass_raises(tmp_path):
    with pytest.raises(ValueError, match="give --bandpass too"):
        _gain_config(
            _gain_args(
                str(tmp_path / "src.fits"),
                "--body",
                "mars",
                "--throughput-exponent",
                "0",
            )
        )


def test_gain_config_without_a_source_raises(tmp_path):
    # Neither --body nor --flux: SourceConfig refuses it, as in a YAML file.
    with pytest.raises(ValueError, match="exactly one of"):
        _gain_config(_gain_args(str(tmp_path / "src.fits"), "--fwhm", "20"))


def test_main_gain_from_a_fits_map(tmp_path, capsys):
    # The whole way with a FITS map and the options, without a YAML file.
    flux, diameter, _ = planet_flux("uranus", 60600.9)
    write_calibrator_map(tmp_path / "uranus.fits", 0.03 * flux, diameter)

    code = main(
        [
            "gain",
            str(tmp_path / "uranus.fits"),
            "--body",
            "uranus",
            "--output",
            str(tmp_path / "gain.yaml"),
        ]
    )

    out, err = capsys.readouterr()
    assert code == 0
    assert "Gain:" in out
    assert err == ""
    assert read_gain(tmp_path / "gain.yaml").source.name == "uranus"


def test_main_gain_yaml_file_with_options_exits_2(tmp_path, capsys):
    code = main(["gain", str(_gain_yaml(tmp_path)), "--body", "mars"])

    _, err = capsys.readouterr()
    assert code == 2
    assert err.startswith("ERROR: ")
    assert "--body only go with a FITS map" in err


# -----------------------------------------------------------------------------
# tolomeo header
# -----------------------------------------------------------------------------

# the CALIB extension of a map calibrated on the skydips
_CALIBRATION = {"TATM": (267.0, "[K] Atmosphere temperature"), "OPACORR": True}


def _calibrated_map(folder):
    """A map in K with the extensions CALIB and MAPMAKING, without GAIN."""
    return write_calibrator_map(folder / "map.fits", 1.0, 0.0, calibration=_CALIBRATION)


@pytest.mark.parametrize(
    ("words", "extension"),
    [(["map.fits"], None), (["map.fits", "GAIN"], "GAIN")],
    ids=["all", "one"],
)
def test_header_arguments(words, extension):
    args = _parser().parse_args(["header", *words])

    assert args.map == Path("map.fits")
    assert args.extension == extension


def test_main_header_prints_the_extension(tmp_path, capsys):
    path = _calibrated_map(tmp_path)

    code = main(["header", str(path), "CALIB"])

    out, err = capsys.readouterr()
    assert code == 0
    assert err == ""
    lines = out.splitlines()
    # the title: the name between "=", as wide as the table
    assert lines[0].strip("= ") == "CALIB"
    assert len(lines[0]) == len(lines[1])
    assert lines[1].split() == ["keyword", "value", "unit", "description"]
    assert lines[3].split() == ["TATM", "267.0", "K", "Atmosphere", "temperature"]
    assert "MAPMAKING" not in out


def test_main_header_without_extension_prints_those_of_the_map(tmp_path, capsys):
    # GAIN, CALIB and MAPMAKING, in this order, those that the map has: here no GAIN.
    path = _calibrated_map(tmp_path)

    code = main(["header", str(path)])

    out, _ = capsys.readouterr()
    assert code == 0
    titles = [line.strip("= ") for line in out.splitlines() if line.startswith("=")]
    assert titles == ["CALIB", "MAPMAKING"]
    assert "NITER" in out
    # one blank line between the two tables, none after the last
    assert out.count("\n\n") == 1
    assert not out.endswith("\n\n")


@pytest.mark.parametrize(
    "words", [["missing.fits"], ["map.fits", "GAIN"]], ids=["file", "extension"]
)
def test_main_header_missing_exits_2(tmp_path, capsys, words):
    _calibrated_map(tmp_path)
    path, *extension = words

    code = main(["header", str(tmp_path / path), *extension])

    _, err = capsys.readouterr()
    assert code == 2
    assert err.startswith("ERROR: ")


# -----------------------------------------------------------------------------
# tolomeo convert
# -----------------------------------------------------------------------------


def test_convert_arguments():
    args = _parser().parse_args(["convert", "a.fits", "b.fits", "--unit", "mJy/beam"])

    assert (args.map, args.output) == (Path("a.fits"), Path("b.fits"))
    assert args.unit == "mJy/beam"
    assert (args.gain, args.temperature_type) == (None, None)
    assert args.if_exists == "error"


def test_convert_needs_the_unit():
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args(["convert", "a.fits", "b.fits"])

    assert exc.value.code == 2


@pytest.mark.parametrize("gain", ["uranus.yaml", "53.5 mK/Jy"], ids=["file", "value"])
def test_main_convert_with_a_gain(tmp_path, capsys, monkeypatch, gain):
    # --gain: a file of `tolomeo gain`, from the working directory, or a value.
    path = write_calibrator_map(tmp_path / "map.fits", 1.0, 0.0)
    write_gain(tmp_path / "uranus.yaml", AntennaGain(value=0.0535))
    monkeypatch.chdir(tmp_path)

    code = main(["convert", str(path), "jy.fits", "--unit", "mJy/beam", "--gain", gain])

    _, err = capsys.readouterr()
    assert code == 0
    assert err == ""
    assert fits.getheader(tmp_path / "jy.fits", "GAIN")["VALUE"] == pytest.approx(
        0.0535
    )


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        (["missing.fits", "out.fits", "--unit", "mK"], 2),
        (["map.fits", "out.fits", "--unit", "mJy/beam"], 2),
        (["map.fits", "map.fits", "--unit", "mK"], 2),
        (["map.fits", "old.fits", "--unit", "mK"], 1),
    ],
    ids=["missing_map", "without_gain", "itself", "existing_output"],
)
def test_main_convert_errors(tmp_path, capsys, monkeypatch, words, expected):
    write_calibrator_map(tmp_path / "map.fits", 1.0, 0.0)
    (tmp_path / "old.fits").write_bytes(b"old")
    monkeypatch.chdir(tmp_path)

    code = main(["convert", *words])

    _, err = capsys.readouterr()
    assert code == expected
    assert err.startswith("ERROR: ")
