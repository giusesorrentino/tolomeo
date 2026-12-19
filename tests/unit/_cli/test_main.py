import logging

import pytest

from tests.common import MAP_YAML, write_calibrator_map, write_map_yaml
from tolomeo._cli import main
from tolomeo.calibration import planet_flux
from tolomeo.io import read_gain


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
