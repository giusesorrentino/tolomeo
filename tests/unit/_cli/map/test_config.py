import copy
import inspect
import sys
import warnings

import astropy.units as u
import numpy as np
import pytest
import yaml
from astropy.coordinates import EarthLocation, UnknownSiteException
from pydantic import ValidationError

from tests.common import (
    ARCSEC,
    DEC0,
    MAP_YAML,
    RA0,
    make_scan,
    write_map_yaml,
    write_scan_dir,
)
from tolomeo._cli._yaml import BandpassConfig
from tolomeo._cli.map.config import (
    CalibrationConfig,
    DestriperConfig,
    LocationConfig,
    MapConfig,
    MapMakingConfig,
    MapOutputConfig,
    NoiseConfig,
    PatchConfig,
)
from tolomeo.calibration import AntennaGain, Calibrator
from tolomeo.coordinates._ephemeris import _SRT_LOCATION, body_ephemeris
from tolomeo.coordinates._transforms import radec2xy, xy2radec
from tolomeo.instrument import Bandpass as Passband
from tolomeo.io import read_scan, write_gain
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import destripe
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
    assert config.source_fill == "constrained"
    assert config.seed == 1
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


def test_noise_config_unknown_source_fill_raises():
    with pytest.raises(ValidationError):
        NoiseConfig(source_fill="spline")


def test_noise_config_unknown_key_raises():
    with pytest.raises(ValidationError):
        NoiseConfig(n_freqs=4097)


# -----------------------------------------------------------------------------
# MapMakingConfig, CalibrationConfig, MapOutputConfig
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
        (MAP_YAML, None),
        (MAP_YAML + "patch:\n", PatchConfig()),
        (MAP_YAML + "patch:\n  where: both\n", PatchConfig(where="both")),
        (
            MAP_YAML + "patch:\n  mask:\n    type: radius\n    radius: 3.5\n",
            PatchConfig(mask=RadiusMask(radius=3.5)),
        ),
    ],
    ids=["absent", "empty", "where", "mask"],
)
def test_from_yaml_patch_section(tmp_path, text, expected):
    # Check that without the section there is no patch, and that `patch:` alone
    # means the default values.
    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert config.patch == expected


def test_destriper_config_has_the_defaults_of_destripe():
    options = DestriperConfig().model_dump()
    assert options.pop("equalize_gains") is True

    parameters = inspect.signature(destripe).parameters
    assert options == {name: parameters[name].default for name in options}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_modes": 0},
        {"baseline_length": 0},
        {"tol": 0},
        {"maxiter": 0},
        {"mask": {"type": "sigma_clip"}},
        {"error_sims": 2},  # of `mapmaking`
    ],
    ids=["n_modes", "baseline_length", "tol", "maxiter", "mask", "unknown"],
)
def test_destriper_config_invalid_value_raises(kwargs):
    with pytest.raises(ValidationError):
        DestriperConfig(**kwargs)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("", None),
        ("destriper:\n", DestriperConfig()),
        (
            "destriper:\n  n_modes: 2\n  mask:\n    type: radius\n    radius: 9\n",
            DestriperConfig(n_modes=2, mask=RadiusMask(radius=9)),
        ),
    ],
    ids=["absent", "empty", "keys"],
)
def test_from_yaml_destriper_section(tmp_path, text, expected):
    calibration = "calibration:\n  skydip: cal\n  T_atm: 270\n  tau_atm: 0.16\n"
    patch = "patch:\n  where: both\n"
    text = MAP_YAML + calibration + patch + text

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert config.destriper == expected


# only what is required, and the sections that the tests of the destriper add to it
_BARE_YAML = """\
scan:
  tods: tod
  beammap: beammap.dat
output:
  path: out/map.fits
"""
_CALIBRATION = "calibration:\n  skydip: cal\n  T_atm: 270\n  tau_atm: 0.16\n"


@pytest.mark.parametrize(
    "text, unused",
    [
        ("mapmaking:\n  method: binned\n  tol: 1.0e-5\n", "without `destriper`.*`tol`"),
        # the value of the default, but written: the user believes that it counts
        ("mapmaking:\n  method: binned\n  solver: cg\n", "`solver`"),
        (
            "mapmaking:\n  method: binned\n  seed: 3\n  error_sims: 9\n",
            "`error_sims`, `seed`",
        ),
        ("mapmaking:\n  method: binned\nnoise:\n  nperseg: 128\n", "`noise`"),
        ("mapmaking:\n  method: binned\npatch:\n", "`patch`"),
        (
            _CALIBRATION
            + "destriper:\nmapmaking:\n  method: binned\n  error_from: data\n",
            "with `destriper`.*`error_from`",
        ),
    ],
    ids=["tol", "default", "sims", "noise", "patch", "destriper"],
)
def test_from_yaml_key_that_the_map_does_not_use_raises(tmp_path, text, unused):
    with pytest.raises(ValidationError, match=unused):
        MapConfig.from_yaml(write_map_yaml(tmp_path, _BARE_YAML + text))


@pytest.mark.parametrize(
    "text",
    [
        "workers: 2\nmapmaking:\n  method: binned\n",
        _CALIBRATION
        + "destriper:\nmapmaking:\n  method: binned\n  error_sims: 2\n  seed: 3\n",
        "destriper:\n  common_mode: false\nmapmaking:\n  method: binned\n",
        _CALIBRATION + "destriper:\npatch:\n  where: flag\n",
    ],
    ids=["binned", "destriped", "without_common_mode", "destriper_gls"],
)
def test_from_yaml_destriper_and_method(tmp_path, text):
    # Check that what the map uses is accepted, without warnings (they are errors here).
    MapConfig.from_yaml(write_map_yaml(tmp_path, _BARE_YAML + text))


@pytest.mark.parametrize(
    "text, expected",
    [("", -1), ("workers: 3\n", 3), ("workers: null\n", None)],
    ids=["absent", "number", "null"],
)
def test_from_yaml_workers(tmp_path, monkeypatch, text, expected):
    # Check that it is read, and that read_scan gets it too.
    received = []

    def spy(*args, workers, **kwargs):
        received.append(workers)
        return read_scan(*args, workers=workers, **kwargs)

    monkeypatch.setattr("tolomeo._cli.map.config.read_scan", spy)
    config = MapConfig.from_yaml(write_map_yaml(tmp_path, _BARE_YAML + text))

    assert config.workers == expected
    assert received == [expected]


def test_from_yaml_workers_zero_raises(tmp_path):
    path = write_map_yaml(tmp_path, _BARE_YAML + "workers: 0\n")

    with pytest.raises(ValueError, match="`workers` must not be zero"):
        MapConfig.from_yaml(path)


def test_from_yaml_workers_in_mapmaking_raises(tmp_path):
    # Where it was before: an old file must not be read as if it had none.
    path = write_map_yaml(tmp_path, _BARE_YAML + "mapmaking:\n  workers: 2\n")

    with pytest.raises(ValidationError, match="workers"):
        MapConfig.from_yaml(path)


def test_from_yaml_common_mode_without_calibration_raises(tmp_path):
    path = write_map_yaml(tmp_path, _BARE_YAML + "destriper:\npatch:\n  where: both\n")

    with pytest.raises(ValidationError, match="needs the `calibration` section"):
        MapConfig.from_yaml(path)


@pytest.mark.parametrize(
    "text, match",
    [
        ("patch:\n  where: gap\n", "flagged samples are not filled"),
        ("", "flagged samples are not filled"),
        (
            "patch:\n  where: both\nfiltering:\n  steps:\n    - type: baseline\n",
            "remove sky",
        ),
    ],
    ids=["patch_gap", "no_patch", "filtering"],
)
def test_from_yaml_destriper_warns(tmp_path, text, match):
    path = write_map_yaml(tmp_path, _BARE_YAML + _CALIBRATION + "destriper:\n" + text)

    with pytest.warns(UserWarning, match=match):
        MapConfig.from_yaml(path)


def test_mapmaking_config_defaults():
    config = MapMakingConfig()

    assert config.method == "gls"
    assert config.solver == "cg"
    assert config.residual_norm == "plain"
    assert config.tol == 1e-3
    assert config.maxiter == 300
    assert config.min_hits_frac is None
    assert config.error_sims is None
    assert config.error_from == "spectra"
    assert config.seed == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tol": 0},
        {"maxiter": 0},
        {"min_hits_frac": 1.0},
        {"error_sims": 1},
        {"error_from": "subscans"},
        {"method": "destriped"},
        {"residual_norm": "max"},
        {"solver": "gc"},
    ],
    ids=[
        "tol",
        "maxiter",
        "min_hits_frac",
        "error_sims",
        "error_from",
        "method",
        "residual_norm",
        "solver",
    ],
)
def test_mapmaking_config_invalid_value_raises(kwargs):
    with pytest.raises(ValidationError):
        MapMakingConfig(**kwargs)


def test_calibration_config_temperature_in_kelvin(tmp_path):
    config = CalibrationConfig(skydip=tmp_path, T_atm="300 K", tau_atm=0.16)

    assert config.skydip == [tmp_path]  # a single path becomes a list of one
    assert config.T_atm == 300.0
    assert config.tau_atm == 0.16
    assert config.correct_opacity
    assert config.tau_scan is None


@pytest.mark.parametrize(
    "correct_opacity, tau_scan, expected",
    [
        (True, None, 0.16),
        (True, 0.12, 0.12),
        (True, 0.0, 0.0),
        (True, [0.12, 0.13], [0.12, 0.13]),
        (False, None, None),
    ],
)
def test_calibration_config_tau_correction(
    tmp_path, correct_opacity, tau_scan, expected
):
    # The opacity of the correction is the one during the scan (or one per scan),
    # the one of the skydips without it, none without the correction.
    config = CalibrationConfig(
        skydip=tmp_path,
        T_atm=267.0,
        tau_atm=0.16,
        correct_opacity=correct_opacity,
        tau_scan=tau_scan,
    )

    assert config.tau_correction == expected


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"tau_scan": -0.1}, "greater than or equal to 0"),
        ({"tau_scan": [0.1, -0.1]}, "greater than or equal to 0"),
        ({"tau_scan": 0.12, "correct_opacity": False}, "needs `correct_opacity: true`"),
        ({"correct_opacity": 0.12}, "valid boolean"),  # an opacity is `tau_scan`
    ],
    ids=["negative", "negative_in_list", "without_correction", "opacity_as_bool"],
)
def test_calibration_config_tau_scan_invalid_raises(tmp_path, kwargs, match):
    with pytest.raises(ValidationError, match=match):
        CalibrationConfig(skydip=tmp_path, T_atm=267.0, tau_atm=0.16, **kwargs)


def test_calibration_config_one_value_per_skydip(tmp_path):
    # Every value of a list is converted to kelvin, as a single one.
    config = CalibrationConfig(
        skydip=tmp_path, T_atm=[267, "265 K"], tau_atm=[0.16, 0.18], tau_scan=0.12
    )

    assert config.T_atm == [267.0, 265.0]
    assert config.tau_atm == [0.16, 0.18]
    assert config.tau_correction == 0.12


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"T_atm": [267.0, 0.0]}, "greater than 0"),
        ({"tau_atm": [0.16, -0.1], "tau_scan": 0.12}, "greater than or equal to 0"),
    ],
    ids=["temperature", "opacity"],
)
def test_calibration_config_value_of_a_skydip_invalid_raises(tmp_path, kwargs, match):
    kwargs = {"T_atm": 267.0, "tau_atm": 0.16} | kwargs

    with pytest.raises(ValidationError, match=match):
        CalibrationConfig(skydip=tmp_path, **kwargs)


def test_calibration_config_tau_atm_per_skydip_needs_tau_scan(tmp_path):
    # None of the opacities of the skydips is the one of the scan. Without the
    # correction nothing uses it.
    kwargs = {"skydip": tmp_path, "T_atm": 267.0, "tau_atm": [0.16, 0.18]}

    with pytest.raises(ValidationError, match="needs `tau_scan`"):
        CalibrationConfig(**kwargs)

    config = CalibrationConfig(**kwargs, correct_opacity=False)
    assert config.tau_correction is None


@pytest.mark.parametrize("missing", ["T_atm", "tau_atm"])
def test_calibration_config_needs_the_atmosphere_of_the_skydips(tmp_path, missing):
    # T_atm and tau_atm have no default: they are those of the night of the skydips.
    kwargs = {"T_atm": 267.0, "tau_atm": 0.16}
    del kwargs[missing]

    with pytest.raises(ValidationError, match=rf"{missing}\n  Field required"):
        CalibrationConfig(skydip=tmp_path, **kwargs)


def test_output_config_invalid_suffix_raises(tmp_path):
    with pytest.raises(ValidationError, match=r"must end with one of"):
        MapOutputConfig(path=tmp_path / "map.png")


def test_output_config_plot_without_matplotlib_raises(tmp_path, monkeypatch):
    # An image is refused when the YAML is read, not after the map; no image is fine.
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    assert MapOutputConfig(path=tmp_path / "map.fits").plot is None
    with pytest.raises(ValidationError, match="need matplotlib"):
        MapOutputConfig(path=tmp_path / "map.fits", plot=tmp_path / "map.png")


# -----------------------------------------------------------------------------
# LocationConfig
# -----------------------------------------------------------------------------

# Green Bank: west of Greenwich, so with a negative longitude
_GBT = {"lon": -79.8398, "lat": 38.4331, "height": 807.0}
_SRT = {
    "lon": _SRT_LOCATION.lon.deg,
    "lat": _SRT_LOCATION.lat.deg,
    "height": _SRT_LOCATION.height.to_value(u.m),
}


def test_location_config_units():
    # A number is in degrees (lon, lat) or metres (height); a string with a unit is
    # converted.
    location = LocationConfig(lon="9.2451601 deg", lat=39.4930382, height="0.65 km")

    assert location.model_dump() == pytest.approx(
        {"lon": 9.2451601, "lat": 39.4930382, "height": 650.0}
    )


def test_location_config_to_earth_location():
    location = LocationConfig(**_GBT).to_earth_location()

    assert isinstance(location, EarthLocation)
    assert location.lon.deg == pytest.approx(_GBT["lon"])
    assert location.lat.deg == pytest.approx(_GBT["lat"])
    assert location.height.to_value(u.m) == pytest.approx(_GBT["height"])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (_GBT | {"lat": 100.0}, r"less than or equal to 90"),
        (_GBT | {"lon": -200.0}, r"greater than or equal to -180"),
        ({"lon": 0.0, "lat": 0.0}, r"height\n  Field required"),
        (_GBT | {"lng": 0.0}, r"lng\n  Extra inputs are not permitted"),
    ],
    ids=["lat", "lon", "no_height", "unknown_key"],
)
def test_location_config_invalid_raises(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        LocationConfig(**kwargs)


# -----------------------------------------------------------------------------
# MapConfig.from_yaml
# -----------------------------------------------------------------------------


def test_from_yaml_minimal(tmp_path, monkeypatch):
    # Check that the relative paths are relative to the folder of the YAML file, not
    # to the working directory, and that the geometry is fitted to the scan.
    path = write_map_yaml(tmp_path)
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)

    config = MapConfig.from_yaml(path)

    scan = make_scan()
    np.testing.assert_array_equal(config.scan.tod.signal, scan.tod.signal)
    assert config.output.path == (tmp_path / "out" / "map.fits").resolve()
    assert config.geometry == MapGeometry.from_scan(config.scan)
    assert config.calibration is None
    assert config.noise.nperseg == 128
    assert config.yaml_text == MAP_YAML


def test_from_yaml_scan_offsets(tmp_path):
    # Check that the offsets of an entry of tods are applied to the boresight, and
    # that an empty one is zero.
    text = MAP_YAML.replace(
        "  tods: tod\n",
        "  tods:\n    - path: tod\n      ra_offset:\n      dec_offset: 0.1 arcmin\n",
    )

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    scan = make_scan()
    np.testing.assert_allclose(config.scan.pointing.ra, scan.pointing.ra)
    np.testing.assert_allclose(
        config.scan.pointing.dec, scan.pointing.dec + 6 * ARCSEC, atol=1e-10
    )


def test_from_yaml_several_scans(tmp_path):
    text = MAP_YAML.replace("  tods: tod\n", "  tods: [tod, second/tod]\n")
    path = write_map_yaml(tmp_path, text)
    write_scan_dir(tmp_path / "second", make_scan(seed=1))

    config = MapConfig.from_yaml(path)

    assert config.scan.tod.signal.shape[0] == 2 * make_scan().tod.signal.shape[0]


_COMOVING = "  beammap: beammap.dat\n"


def _scan_on_venus():
    """
    ``make_scan()`` with its raster moved onto Venus: the offsets of the boresight
    from (RA0, DEC0) become offsets from Venus, at every sample, as when the telescope
    follows it. The source of the headers stays (RA0, DEC0).
    """
    scan = make_scan()
    coords = scan.pointing
    x, y = radec2xy(coords.ra, coords.dec, RA0, DEC0, projection="sin")
    track = body_ephemeris("venus", scan.tod.time)
    ra, dec = xy2radec(x, y, track.ra, track.dec, projection="sin")
    return scan.model_copy(
        update={"pointing": coords.model_copy(update={"ra": ra, "dec": dec})}
    )


def test_from_yaml_comoving_centres_the_map_on_the_body(tmp_path):
    # With `scan.comoving` the scan follows the body (in capitals too): the boresight
    # is relative to it and the map, with `center: auto`, is centred on its position
    # at the middle of the scan, as Scan.make_comoving gives them, not on the source
    # of the headers.
    text = MAP_YAML.replace(_COMOVING, _COMOVING + "  comoving: Venus\n")
    scan = _scan_on_venus()

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text, scan=scan))

    expected = scan.make_comoving("venus")
    np.testing.assert_allclose(config.scan.pointing.ra, expected.pointing.ra)
    np.testing.assert_allclose(config.scan.pointing.dec, expected.pointing.dec)
    np.testing.assert_allclose(config.geometry.center, expected.source)
    assert not np.allclose(config.geometry.center, (RA0, DEC0))


def test_from_yaml_empty_comoving_is_ignored(tmp_path):
    # `comoving:` without a body is the same as no `comoving`.
    text = MAP_YAML.replace(_COMOVING, _COMOVING + "  comoving:\n")

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    np.testing.assert_allclose(config.scan.pointing.ra, make_scan().pointing.ra)
    np.testing.assert_allclose(config.geometry.center, (RA0, DEC0))


def test_from_yaml_comoving_unknown_body_raises(tmp_path):
    # The name is checked before the data are read: here there are none, and the
    # error is still the one of the name.
    path = tmp_path / "map.yaml"
    path.write_text(MAP_YAML.replace(_COMOVING, _COMOVING + "  comoving: venere\n"))

    with pytest.raises(ValueError, match=r"`scan.comoving` must be a body .* 'venere'"):
        MapConfig.from_yaml(path)


def test_from_yaml_comoving_seen_from_the_location(tmp_path):
    # The ephemerides of `comoving` are computed from `location`: from Green Bank the
    # parallax moves Venus with respect to SRT, and the centre of the map with it. The
    # boresight barely changes: it is the same sky, referred to the body and back.
    text = (
        MAP_YAML.replace(_COMOVING, _COMOVING + "  comoving: venus\n")
        + "location:\n  lon: -79.8398\n  lat: 38.4331\n  height: 807\n"
    )
    scan = _scan_on_venus()

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text, scan=scan))

    expected = scan.make_comoving(
        "venus", location=LocationConfig(**_GBT).to_earth_location()
    )
    np.testing.assert_allclose(config.scan.pointing.ra, expected.pointing.ra)
    np.testing.assert_allclose(config.scan.pointing.dec, expected.pointing.dec)
    np.testing.assert_allclose(config.scan.source, expected.source)
    np.testing.assert_allclose(config.geometry.center, expected.source)
    (ra, dec), (ra_srt, dec_srt) = expected.source, scan.make_comoving("venus").source
    assert np.hypot((ra - ra_srt) * np.cos(dec), dec - dec_srt) > ARCSEC


def test_from_yaml_comoving_without_location_raises(tmp_path):
    # Checked before the data are read: here there are none, and the error is still
    # the one of the location.
    path = tmp_path / "map.yaml"
    path.write_text(
        MAP_YAML.replace(_COMOVING, _COMOVING + "  comoving: venus\n")
        + "location: null\n"
    )

    with pytest.raises(
        ValueError, match=r"`scan.comoving` needs .* `location` is null"
    ):
        MapConfig.from_yaml(path)


@pytest.mark.parametrize(
    "line", ["", "location: srt\n", "location: SRT\n"], ids=["default", "srt", "SRT"]
)
def test_from_yaml_location_srt(tmp_path, line):
    # Without `location`, or with `srt`, the telescope is the SRT of the ephemerides.
    config = MapConfig.from_yaml(write_map_yaml(tmp_path, MAP_YAML + line))

    assert config.location.model_dump() == pytest.approx(_SRT)


def test_from_yaml_location_coordinates(tmp_path):
    # As for every other key: numbers in the implicit unit, or strings with a unit.
    text = MAP_YAML + (
        "location:\n  lon: -79.8398\n  lat: 38.4331 deg\n  height: 0.807 km\n"
    )

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert config.location.model_dump() == pytest.approx(_GBT)


def test_from_yaml_location_null(tmp_path):
    config = MapConfig.from_yaml(
        write_map_yaml(tmp_path, MAP_YAML + "location: null\n")
    )

    assert config.location is None


def test_from_yaml_location_site_of_astropy(tmp_path, monkeypatch):
    # Any other name is a site of astropy. EarthLocation.of_site is replaced, so that
    # the test does not download the list of the sites.
    def of_site(name):
        assert name == "gbt"
        return EarthLocation.from_geodetic(_GBT["lon"], _GBT["lat"], _GBT["height"])

    monkeypatch.setattr(EarthLocation, "of_site", staticmethod(of_site))

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, MAP_YAML + "location: gbt\n"))

    assert config.location.model_dump() == pytest.approx(_GBT)


def test_from_yaml_location_unknown_site_raises(tmp_path, monkeypatch):
    def of_site(name):
        raise UnknownSiteException(name, "EarthLocation.get_site_names")

    monkeypatch.setattr(EarthLocation, "of_site", staticmethod(of_site))
    path = tmp_path / "map.yaml"
    path.write_text(MAP_YAML + "location: nowhere\n")

    with pytest.raises(ValueError, match=r"unknown site 'nowhere'"):
        MapConfig.from_yaml(path)


@pytest.mark.parametrize(
    ("line", "match"),
    [
        (
            "location:\n  lon: 0\n  lat: 100\n  height: 0\n",
            r"less than or equal to 90",
        ),
        ("location:\n  lon: 0\n  lat: 0\n", r"height\n  Field required"),
        (
            "location:\n  lon: 0\n  lat: 0\n  height: 0\n  lng: 0\n",
            r"lng\n  Extra inputs are not permitted",
        ),
        # three numbers without their names: not a mapping
        ("location: [9.2, 39.5, 650]\n", r"valid dictionary"),
    ],
    ids=["lat", "no_height", "unknown_key", "list"],
)
def test_from_yaml_location_invalid_raises(tmp_path, line, match):
    # Errors of the YAML file: ValueError, before the data are read.
    path = tmp_path / "map.yaml"
    path.write_text(MAP_YAML + line)

    with pytest.raises(ValueError, match=match):
        MapConfig.from_yaml(path)


def _band_file(path):
    """A band of three points, from 80 to 100 GHz, as a file of two columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("80 0.5\n90 1.0\n100 0.5\n")
    return path


def test_from_yaml_without_frequency(tmp_path):
    config = MapConfig.from_yaml(write_map_yaml(tmp_path))

    assert config.frequency is None
    assert config.scan.tod.frequency is None


@pytest.mark.parametrize("value", ["90", "90 GHz", "0.09 THz"])
def test_from_yaml_frequency_in_the_tod(tmp_path, value):
    # A number is in GHz, a string with a unit is converted to GHz: the TOD has it.
    text = MAP_YAML + f"frequency: {value}\n"

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert config.frequency == pytest.approx(90.0)
    assert config.scan.tod.frequency == pytest.approx(90.0)


def test_from_yaml_band_relative_to_the_yaml_file(tmp_path, monkeypatch):
    # The path of the band is relative to the folder of the YAML file, not to the
    # working directory; the TOD has the band read from it, with its throughput.
    band_path = _band_file(tmp_path / "bands" / "band.dat")
    text = MAP_YAML + "frequency:\n  path: bands/band.dat\n  throughput_exponent: 0\n"
    path = write_map_yaml(tmp_path, text)
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)

    config = MapConfig.from_yaml(path)

    assert config.frequency == BandpassConfig(
        path=band_path.resolve(), throughput_exponent=0
    )
    band = config.scan.tod.frequency
    assert isinstance(band, Passband)
    np.testing.assert_array_equal(band.frequency, [80.0, 90.0, 100.0])
    assert band.throughput_exponent == 0.0


def test_from_yaml_band_by_its_file_alone(tmp_path):
    # `frequency: bands/band.dat`, without the mapping: the same band, with the
    # throughput of a single-mode detector.
    band_path = _band_file(tmp_path / "bands" / "band.dat")
    text = MAP_YAML + "frequency: bands/band.dat\n"

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert config.frequency == BandpassConfig(path=band_path.resolve())
    assert isinstance(config.scan.tod.frequency, Passband)
    assert config.scan.tod.frequency.throughput_exponent == -2.0


@pytest.mark.parametrize(
    "lines",
    [
        "frequency: -90\n",
        "frequency: abc\n",
        "frequency:\n  pth: band.dat\n",
        "frequency:\n  path: band.dat\n  exponent: 0\n",
    ],
    ids=["negative", "not_a_number", "without_path", "unknown_key"],
)
def test_from_yaml_invalid_frequency_raises_before_reading_the_data(tmp_path, lines):
    # The data are not written: the error comes from `frequency`, before read_scan
    # would raise NotADirectoryError.
    path = tmp_path / "map.yaml"
    path.write_text(MAP_YAML + lines)

    with pytest.raises(ValidationError):
        MapConfig.from_yaml(path)


def test_from_yaml_missing_band_file_raises_before_reading_the_data(tmp_path):
    path = tmp_path / "map.yaml"
    path.write_text(MAP_YAML + "frequency:\n  path: nothing.dat\n")

    with pytest.raises(FileNotFoundError):
        MapConfig.from_yaml(path)


_BEAMMAP = "  beammap: beammap.dat\n"


def test_from_yaml_one_detector_without_beammap(tmp_path):
    # Without a beammap one detector is read at zero offset: its map is in the
    # coordinates of the boresight, as to measure a beammap.
    scan = make_scan()
    detector = scan.channel_ids[1]
    text = MAP_YAML.replace(_BEAMMAP, f"  channels: [{detector}]\n")

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert list(config.scan.channel_ids) == [detector]
    np.testing.assert_array_equal(config.scan.offsets["lon"], [0.0])
    np.testing.assert_array_equal(config.scan.offsets["lat"], [0.0])
    np.testing.assert_array_equal(config.scan.tod.signal[:, 0], scan.tod.signal[:, 1])


def test_from_yaml_one_detector_with_beammap(tmp_path):
    # With a beammap one detector keeps its offset.
    scan = make_scan()
    detector = scan.channel_ids[1]
    text = MAP_YAML.replace(_BEAMMAP, _BEAMMAP + f"  channels: [{detector}]\n")

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    lon, lat = scan.offsets["lon"][1:2], scan.offsets["lat"][1:2]
    assert np.any(lon != 0) or np.any(lat != 0)
    np.testing.assert_allclose(config.scan.offsets["lon"], lon, rtol=1e-6)
    np.testing.assert_allclose(config.scan.offsets["lat"], lat, rtol=1e-6)


@pytest.mark.parametrize(
    "channels",
    ["", "  channels: 1\n", "  channels: [3, 5]\n"],
    ids=["all", "first_n", "two"],
)
def test_from_yaml_without_beammap_and_more_detectors_raises(tmp_path, channels):
    # More detectors would all be at zero offset, and their images would pile up.
    # The check comes before the data are read: here there are none.
    path = tmp_path / "map.yaml"
    path.write_text(MAP_YAML.replace(_BEAMMAP, channels))

    with pytest.raises(ValueError, match="only one can be mapped"):
        MapConfig.from_yaml(path)


@pytest.mark.parametrize("method", ["median", "mean"])
def test_from_yaml_one_detector_with_common_mode_raises(tmp_path, method):
    # The common mode of one detector is the detector itself: it would remove the
    # source too. Also checked before the data are read.
    path = tmp_path / "map.yaml"
    filtering = (
        f"filtering:\n  steps:\n    - type: common_mode\n      method: {method}\n"
    )
    path.write_text(MAP_YAML.replace(_BEAMMAP, "  channels: [3]\n") + filtering)

    with pytest.raises(ValueError, match=f"common mode `{method}`"):
        MapConfig.from_yaml(path)


def test_from_yaml_one_detector_without_common_mode_does_not_warn(tmp_path):
    detector = make_scan().channel_ids[0]
    filtering = "filtering:\n  steps:\n    - type: baseline\n      deg: 1\n"
    text = MAP_YAML.replace(_BEAMMAP, f"  channels: [{detector}]\n") + filtering

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert config.scan.tod.n_det == 1


def test_from_yaml_explicit_geometry(tmp_path):
    # Numbers in the implicit unit and strings with a unit give the same geometry.
    text = MAP_YAML + (
        "geometry:\n"
        "  nx: 40\n"
        "  ny: 30\n"
        "  pixel_size: 0.2 arcmin\n"
        "  projection: tan\n"
        "  center: [52.0, 41.5 deg]\n"
    )

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    geometry = config.geometry
    assert (geometry.nx, geometry.ny) == (40, 30)
    assert np.isclose(geometry.pixel_size, 12.0)
    assert geometry.projection == "tan"
    np.testing.assert_allclose(geometry.center, (RA0, DEC0))


def test_from_yaml_automatic_size_with_center(tmp_path):
    text = (
        MAP_YAML + "geometry:\n  pixel_size: 5\n  center: [52.0, 41.5]\n  margin: 0.2\n"
    )

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    expected = MapGeometry.from_scan(
        config.scan, pixel_size=5, center=(RA0, DEC0), margin=0.2
    )
    assert config.geometry == expected


def test_from_yaml_several_skydips(tmp_path):
    # Check that a list of skydip directories and files is resolved against the folder
    # of the YAML file.
    text = MAP_YAML + (
        "calibration:\n  skydip:\n    - cal\n    - more/skydip.fits\n"
        "  T_atm: 267\n  tau_atm: 0.16\n"
    )

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert config.calibration.skydip == [
        (tmp_path / "cal").resolve(),
        (tmp_path / "more" / "skydip.fits").resolve(),
    ]


@pytest.mark.parametrize(
    ("value", "match"), [("[]", "is empty"), ("\n    - cal\n    -", "must be a path")]
)
def test_from_yaml_invalid_skydip_raises(tmp_path, value, match):
    text = MAP_YAML + f"calibration:\n  skydip: {value}\n"

    with pytest.raises(ValueError, match=match):
        MapConfig.from_yaml(write_map_yaml(tmp_path, text))


@pytest.mark.parametrize(
    "section", ["", "filtering:\n", "filtering: {}\n"], ids=["missing", "null", "empty"]
)
def test_from_yaml_without_filtering(tmp_path, section):
    # Without the section, or with an empty one, the TOD is not filtered: there are
    # no default steps.
    config = MapConfig.from_yaml(write_map_yaml(tmp_path, MAP_YAML + section))

    assert config.filtering is None


def test_from_yaml_filtering_without_steps(tmp_path):
    # A section with only the mask runs no step: the default steps are not added.
    text = MAP_YAML + "filtering:\n  mask:\n    type: radius\n    radius: 1.0\n"

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert config.filtering.steps == []
    assert config.filtering.mask == RadiusMask(radius=1.0)


_TWO_SCANS = MAP_YAML.replace("  tods: tod\n", "  tods: [tod, second/tod]\n")
_TAU_SCAN = "calibration:\n  skydip: cal\n  T_atm: 267\n  tau_atm: 0.16\n  tau_scan: "


def test_from_yaml_tau_scan_one_per_scan(tmp_path):
    text = _TWO_SCANS + _TAU_SCAN + "[0.12, 0.13]\n"
    path = write_map_yaml(tmp_path, text)
    write_scan_dir(tmp_path / "second", make_scan(seed=1))

    config = MapConfig.from_yaml(path)

    assert config.calibration.tau_scan == [0.12, 0.13]
    assert config.calibration.tau_correction == [0.12, 0.13]


@pytest.mark.parametrize(
    "tau_scan", ["[0.12]", "[0.12, 0.13, 0.14]", "[]"], ids=["fewer", "more", "empty"]
)
def test_from_yaml_tau_scan_wrong_number_raises(tmp_path, tau_scan):
    # One value per entry of scan.tods, checked before the data are read: here there
    # are none, and the error is still the one of tau_scan.
    path = tmp_path / "map.yaml"
    path.write_text(_TWO_SCANS + _TAU_SCAN + f"{tau_scan}\n")

    with pytest.raises(
        ValueError, match=r"tau_scan` has \d+ values, but `scan.tods` has 2"
    ):
        MapConfig.from_yaml(path)


def test_from_yaml_sections(tmp_path):
    text = (
        "scan:\n"
        "  tods: tod\n"
        "  beammap: beammap.dat\n"
        "calibration:\n"
        "  skydip: cal\n"
        "  T_atm: 270\n"
        "  tau_atm: 0.16\n"
        "filtering:\n"
        "  steps:\n"
        "    - type: baseline\n"
        "      deg: 2\n"
        "mapmaking:\n"
        "  tol: 1.0e-5\n"
        "  min_hits_frac: 0.2\n"
        "  error_from: data\n"
        "output:\n"
        "  path: map.fits\n"
        "  if_exists: overwrite\n"
        "  header:\n"
        "    OBJECT: 3C84\n"
        "  plot: plots/map.png\n"
    )

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert config.calibration.skydip == [(tmp_path / "cal").resolve()]
    assert config.calibration.T_atm == 270.0
    assert config.filtering.steps[0].deg == 2
    assert config.mapmaking.tol == 1e-5
    assert config.mapmaking.min_hits_frac == 0.2
    assert config.mapmaking.error_from == "data"
    assert config.output.if_exists == "overwrite"
    assert config.output.header == {"OBJECT": "3C84"}
    assert config.output.plot == (tmp_path / "plots" / "map.png").resolve()


@pytest.mark.parametrize(
    "text, match",
    [
        ("", r"is empty"),
        ("output:\n  path: map.fits\n", r"`scan` is missing or empty"),
        (
            "scan:\n  beammap: beammap.dat\noutput:\n  path: map.fits\n",
            r"`scan.tods` is missing or empty",
        ),
        (
            "scan:\n  tods: tod\noutput:\n  path: map.fits\n",
            r"without `scan.beammap` the detectors have no offsets",
        ),
        (
            "scan:\n  tods: [{ra_offset: 1}]\n  beammap: beammap.dat\n",
            r"`scan.tods\[\].path` is missing or empty",
        ),
        (
            MAP_YAML.replace("  path: out/map.fits\n", "  if_exists: overwrite\n"),
            "output.path",
        ),
        (MAP_YAML.replace("nperseg: 128", "nperseg: 127"), r"must be even"),
        (MAP_YAML + "geometry:\n  nx: 40\n", r"both numbers or both `auto`"),
        (
            MAP_YAML + "geometry:\n  center: [1, 2, 3]\n",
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
        "odd_nperseg",
        "only_nx",
        "bad_center",
    ],
)
def test_from_yaml_invalid_file_raises(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        MapConfig.from_yaml(write_map_yaml(tmp_path, text))


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (MAP_YAML + "filterng:\n  steps: []\n", r"unknown sections: `filterng`"),
        (
            MAP_YAML.replace(
                "  beammap: beammap.dat\n", "  beammap: beammap.dat\n  typo: 1\n"
            ),
            r"unknown keys in `scan`: `typo`",
        ),
        (
            MAP_YAML.replace("  tods: tod\n", "  tods:\n    - {path: tod, ra: 1}\n"),
            r"unknown keys in `scan.tods\[\]`: `ra`",
        ),
    ],
    ids=["section", "scan_key", "tod_dirs_key"],
)
def test_from_yaml_unknown_key_raises(tmp_path, text, match):
    # The docstring of MapConfig: unknown keys are an error, so that a typo does not
    # go unnoticed (here the misspelled section would leave the TOD unfiltered).
    with pytest.raises(ValueError, match=match):
        MapConfig.from_yaml(write_map_yaml(tmp_path, text))


def test_from_yaml_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        MapConfig.from_yaml(tmp_path / "missing.yaml")


def test_from_yaml_missing_data_raises(tmp_path):
    path = tmp_path / "map.yaml"
    path.write_text(MAP_YAML)

    with pytest.raises(NotADirectoryError):
        MapConfig.from_yaml(path)


# -----------------------------------------------------------------------------
# MapConfig.from_dict
# -----------------------------------------------------------------------------


def test_from_dict_same_as_from_yaml(tmp_path):
    # Check that the parsed file gives the same configuration as the file, with the
    # relative paths resolved from `folder`.
    path = write_map_yaml(tmp_path)

    config = MapConfig.from_dict(yaml.safe_load(MAP_YAML), tmp_path)
    expected = MapConfig.from_yaml(path)

    np.testing.assert_array_equal(config.scan.tod.signal, expected.scan.tod.signal)
    assert config.geometry == expected.geometry
    assert config.output == expected.output
    assert config.noise == expected.noise
    assert config.yaml_text is None


def test_from_dict_changed_keys(tmp_path):
    # Check that the keys changed after the file is read are the ones used, as the GUI
    # of ichnoof does for each axial offset: another scan and another output file.
    write_map_yaml(tmp_path)
    write_scan_dir(tmp_path / "second", make_scan(seed=1))
    raw = yaml.safe_load(MAP_YAML)
    raw["scan"]["tods"] = "second/tod"  # write_scan_dir writes in folder/tod
    raw["output"]["path"] = "out/second.fits"

    config = MapConfig.from_dict(raw, tmp_path, yaml_text="text")

    np.testing.assert_array_equal(config.scan.tod.signal, make_scan(seed=1).tod.signal)
    assert config.output.path == (tmp_path / "out" / "second.fits").resolve()
    assert config.yaml_text == "text"


def test_from_dict_does_not_modify_raw(tmp_path):
    # The same dictionary is used for several maps: its paths must not be resolved,
    # nor nx and ny removed from `geometry`, in place.
    text = MAP_YAML + (
        "calibration:\n  skydip: cal\n  T_atm: 267\n  tau_atm: 0.16\n"
        "geometry:\n  nx: 40\n  ny: 40\n"
        "frequency:\n  path: band.dat\n"
    )
    write_map_yaml(tmp_path, text)
    _band_file(tmp_path / "band.dat")
    raw = yaml.safe_load(text)
    before = copy.deepcopy(raw)

    MapConfig.from_dict(raw, tmp_path)

    assert raw == before


def test_from_dict_name_in_errors(tmp_path):
    raw = yaml.safe_load(MAP_YAML)
    del raw["output"]

    with pytest.raises(ValueError, match=r"^oof\.yaml: `output` is missing"):
        MapConfig.from_dict(raw, tmp_path, name="oof.yaml")


# -----------------------------------------------------------------------------
# calibration.gain and output.unit
# -----------------------------------------------------------------------------

_CALIBRATION = "calibration:\n  skydip: cal\n  T_atm: 267\n  tau_atm: 0.16\n"


def _map_yaml(unit=None, calibration=""):
    """MAP_YAML with ``output.unit`` (the last section) and a calibration section."""
    text = MAP_YAML + (f"  unit: {unit}\n" if unit is not None else "")
    return text + calibration


@pytest.mark.parametrize(
    "gain",
    ["0.028", "28 mK/Jy", "\n    value: 0.028"],
    ids=["number", "string", "mapping"],
)
def test_calibration_gain_forms(tmp_path, gain):
    # A number in K/Jy, a string with a unit and a mapping all become an AntennaGain.
    text = _map_yaml("mJy/beam", _CALIBRATION + f"  gain: {gain}\n")

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert isinstance(config.calibration.gain, AntennaGain)
    assert config.calibration.gain.value == pytest.approx(0.028, rel=1e-12)


def test_calibration_gain_mapping_with_errors(tmp_path):
    # The mapping as the gain block of a file of `tolomeo gain`, with the source.
    gain = (
        "\n    value: 0.02795\n    stat_error: 0.00035\n    model_error: 0.0014"
        "\n    source:\n      name: MARS\n      flux: 60.0"
    )
    text = _map_yaml("mJy/beam", _CALIBRATION + f"  gain: {gain}\n")

    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    assert config.calibration.gain == AntennaGain(
        value=0.02795,
        stat_error=0.00035,
        model_error=0.0014,
        source=Calibrator(name="MARS", flux=60.0),
    )


def test_calibration_gain_from_its_file(tmp_path, monkeypatch):
    # The path of a file of `tolomeo gain`, relative to the folder of the YAML file
    # and not to the working directory.
    gain = AntennaGain(value=0.0535, stat_error=5e-4, source=Calibrator(name="URANUS"))
    (tmp_path / "gain").mkdir()
    write_gain(tmp_path / "gain" / "uranus.yaml", gain)
    text = _map_yaml("mJy/beam", _CALIBRATION + "  gain: gain/uranus.yaml\n")
    path = write_map_yaml(tmp_path, text)
    monkeypatch.chdir(tmp_path / "gain")

    config = MapConfig.from_yaml(path)

    assert config.calibration.gain == gain


def test_calibration_gain_missing_file_raises(tmp_path):
    text = _map_yaml("mJy/beam", _CALIBRATION + "  gain: missing.yaml\n")

    with pytest.raises(FileNotFoundError):
        MapConfig.from_yaml(write_map_yaml(tmp_path, text))


@pytest.mark.parametrize(
    "gain",
    ["-0.5", "3 Hz", "\n    value: 0.028\n    stat_err: 0.001"],
    ids=["negative", "not-a-gain", "unknown-key"],
)
def test_calibration_gain_invalid_raises(tmp_path, gain):
    text = _map_yaml("mJy/beam", _CALIBRATION + f"  gain: {gain}\n")

    with pytest.raises(ValidationError):
        MapConfig.from_yaml(write_map_yaml(tmp_path, text))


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
    config = MapConfig.from_yaml(write_map_yaml(tmp_path, _map_yaml(unit, calibration)))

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
        MapConfig.from_yaml(write_map_yaml(tmp_path, _map_yaml(unit, calibration)))


def test_calibration_gain_wrong_type_raises(tmp_path):
    # A list is neither a number, nor a string, nor a mapping: a ValidationError of
    # the field, not a TypeError from inside the conversion.
    text = _map_yaml("mJy/beam", _CALIBRATION + "  gain: [0.028]\n")

    with pytest.raises(ValidationError, match="must be a number in K/Jy"):
        MapConfig.from_yaml(write_map_yaml(tmp_path, text))
