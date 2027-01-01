from pathlib import Path

import pytest
from pydantic import ValidationError

from tolomeo._cli._yaml import BandpassConfig
from tolomeo._cli.gain.config import (
    FitConfig,
    GainConfig,
    GainOutputConfig,
    SourceConfig,
)

# -----------------------------------------------------------------------------
# GainConfig (tolomeo gain)
# -----------------------------------------------------------------------------


def test_gain_config_defaults():
    config = GainConfig(map="mars.fits", source={"body": "mars"})

    assert config.map == Path("mars.fits")
    assert config.source.body == "mars"
    assert config.frequency == 89.39
    assert config.mjd is None
    assert config.fit == FitConfig(fwhm=12.0, radius=None)
    assert config.output == GainOutputConfig(gain=None, if_exists="error")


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


def test_source_config_flux_error_in_jansky():
    source = SourceConfig(flux=23.87, flux_error="350 mJy", name="3C84")

    assert source.flux_error == pytest.approx(0.35)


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
        {"flux": 2.1, "flux_error": -0.1},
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
        {"flux": 2.1, "flux_error": 0.05},
        {"flux": 2.1, "spectral_index": -0.7},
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
        ({"body": "mars", "flux_error": 0.1}, "`flux_error` is the error of `flux`"),
        ({"body": "mars", "spectral_index": 2.0}, "spectrum of a planet comes from"),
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
    assert config.frequency == 89.39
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
        "  if_exists: overwrite\n"
    )

    config = GainConfig.from_yaml(_write_gain_yaml(tmp_path, text))

    assert config.source == SourceConfig(body="mars", t_b=200.5, t_b_error=4.0)
    assert config.mjd == 60765.9201
    assert config.fit == FitConfig(fwhm=20.0, radius=60.0)
    assert config.output.gain == (tmp_path / "gains" / "mars.yaml").resolve()
    assert config.output.if_exists == "overwrite"


@pytest.mark.parametrize(
    ("frequency", "expected"),
    [
        (90, 90.0),
        ("0.1 THz", 100.0),
        ({"path": "band.dat"}, BandpassConfig(path="band.dat")),
        (
            {"path": "band.dat", "throughput_exponent": 0},
            BandpassConfig(path="band.dat", throughput_exponent=0.0),
        ),
    ],
    ids=["number", "unit", "band", "band_and_throughput"],
)
def test_gain_config_frequency_or_band(frequency, expected):
    config = GainConfig(map="mars.fits", source={"body": "mars"}, frequency=frequency)

    assert config.frequency == expected


@pytest.mark.parametrize(
    "frequency", [-1.0, "abc", {"pth": "band.dat"}, {"path": "band.dat", "q": 0}]
)
def test_gain_config_invalid_frequency_raises(frequency):
    with pytest.raises(ValidationError):
        GainConfig(map="mars.fits", source={"body": "mars"}, frequency=frequency)


def test_gain_from_yaml_band_relative_to_the_yaml_file(tmp_path):
    text = _GAIN_YAML + "frequency:\n  path: bands/mistral.dat\n"

    config = GainConfig.from_yaml(_write_gain_yaml(tmp_path, text))

    assert config.frequency.path == (tmp_path / "bands" / "mistral.dat").resolve()
    assert config.frequency.throughput_exponent == -2.0


def test_gain_from_yaml_band_by_its_file_alone(tmp_path):
    text = _GAIN_YAML + "frequency: bands/mistral.dat\n"

    config = GainConfig.from_yaml(_write_gain_yaml(tmp_path, text))

    assert config.frequency == BandpassConfig(
        path=(tmp_path / "bands" / "mistral.dat").resolve()
    )


def test_gain_from_yaml_band_without_path_raises(tmp_path):
    text = _GAIN_YAML + "frequency:\n  throughput_exponent: 0\n"

    with pytest.raises(ValidationError, match="path"):
        GainConfig.from_yaml(_write_gain_yaml(tmp_path, text))


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"mjd": 60765.9}, "`mjd` only goes with `map`"),
        ({"fit": {"radius": 60}}, "`fit.radius` only goes with `map`"),
        (
            {"source": {"flux": 2.1, "spectral_index": -0.7}},
            "`source.spectral_index` only goes with `map`",
        ),
    ],
    ids=["mjd", "radius", "spectral_index"],
)
def test_gain_config_keys_only_with_map(fields, match):
    # The fit on the TOD does not use them; the fit on the map does.
    fields = {"source": {"body": "mars"}} | fields

    GainConfig(map="mars.fits", **fields)
    with pytest.raises(ValidationError, match=match):
        GainConfig(map_config="mars.yaml", **fields)


def test_gain_from_yaml_map_config_relative_to_the_yaml_file(tmp_path):
    text = "map_config: maps/mars.yaml\nsource:\n  body: mars\n"

    config = GainConfig.from_yaml(_write_gain_yaml(tmp_path, text))

    assert config.map_config == (tmp_path / "maps" / "mars.yaml").resolve()
    assert config.map is None


def test_gain_from_yaml_absolute_map(tmp_path):
    absolute = tmp_path / "elsewhere" / "mars.fits"
    text = f"map: {absolute}\nsource:\n  flux: 2.1\n  name: 3C84\n"

    config = GainConfig.from_yaml(_write_gain_yaml(tmp_path, text))

    assert config.map == absolute.resolve()


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "is empty"),
        ("mars.fits\n", "has no keys"),
        ("source:\n  body: mars\n", "exactly one of `map`"),
        (_GAIN_YAML + "map_config: mars.yaml\n", "exactly one of `map`"),
        (_GAIN_YAML + "freq: 90\n", "Extra inputs are not permitted"),
        (_GAIN_YAML + "  tb: 200\n", "Extra inputs are not permitted"),
        (_GAIN_YAML + "  flux: 2.1\n", "exactly one of `body`"),
        ("map: mars.fits\n", "source"),
    ],
    ids=[
        "empty",
        "no-keys",
        "no-map",
        "map-and-map-config",
        "unknown-key",
        "unknown-key-in-source",
        "body-and-flux",
        "no-source",
    ],
)
def test_gain_from_yaml_invalid_raises(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        GainConfig.from_yaml(_write_gain_yaml(tmp_path, text))


def test_gain_from_yaml_is_read_as_utf8(tmp_path):
    # On Windows the default encoding of a text file can be another one.
    path = tmp_path / "gain.yaml"
    path.write_text(
        "map: m.fits\nsource:\n  flux: 2.1\n  name: Città\n", encoding="utf-8"
    )

    assert GainConfig.from_yaml(path).source.name == "Città"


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
