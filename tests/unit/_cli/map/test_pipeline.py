import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation
from astropy.io import fits
from astropy.time import Time

from tests.common import (
    DEC0,
    DETECTOR_IDS,
    MAP_YAML,
    MJD_START,
    PIXEL_SIZE,
    RA0,
    make_scan,
    make_two_passes,
    round_beam,
    write_map_yaml,
    write_skydip,
)
from tolomeo._cli.map import pipeline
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
from tolomeo._cli.map.pipeline import MapPipeline
from tolomeo.calibration import (
    AntennaGain,
    Calibrator,
    antenna_temperature,
    equalize_gains,
    skydip_responsivity,
)
from tolomeo.coordinates._ephemeris import _SRT_LOCATION
from tolomeo.instrument import Bandpass
from tolomeo.io import read_map, read_skydip
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import (
    MapResult,
    binned_map,
    destripe,
    destriped_map,
    estimate_inverse_noise,
    gls_map,
    remove_baselines,
)
from tolomeo.masks import RadiusMask
from tolomeo.processing import Baseline, FilteringConfig

GEOMETRY = MapGeometry(nx=36, ny=30, pixel_size=PIXEL_SIZE, center=(RA0, DEC0))


def _config(tmp_path, **kwargs):
    """A MapConfig of a synthetic scan, with the given fields replaced."""
    fields = {
        "scan": make_scan(),
        "output": MapOutputConfig(path=tmp_path / "out" / "map.fits"),
        "geometry": GEOMETRY,
        "noise": NoiseConfig(nperseg=128, leave_one_out=False),  # a single scan
        # loose: on this short scan the CG does not get much below 1e-2
        "mapmaking": MapMakingConfig(tol=5e-2),
        "workers": 1,
    }
    return MapConfig(**(fields | kwargs))


def _skydip_dir(tmp_path):
    """A folder with two skydip files of the detectors of make_scan()."""
    folder = tmp_path / "cal"
    folder.mkdir()
    el = np.linspace(np.deg2rad(20), np.deg2rad(80), 100)
    t_sky = 267.0 * (1 - np.exp(-0.16 / np.sin(el)))
    signal = 5.0 - 2.0 * t_sky[:, None] * np.ones(len(DETECTOR_IDS))
    for name in ["a.fits", "b.fits"]:
        write_skydip(folder / name, el, signal, DETECTOR_IDS)
    return folder


# the atmosphere of the skydips of _skydip_dir
_ATMOSPHERE = {"T_atm": 267.0, "tau_atm": 0.16}


# -----------------------------------------------------------------------------
# MapPipeline
# -----------------------------------------------------------------------------


def test_run_writes_the_map(tmp_path):
    config = _config(tmp_path, yaml_text="name: test\n")

    result = MapPipeline(config).run()

    assert isinstance(result, MapResult)
    with fits.open(config.output.path) as hdul:
        names = [hdu.name for hdu in hdul]
        assert names == ["SCI", "HITS", "WEIGHTS", "MAPMAKING", "CONFIG"]
        np.testing.assert_array_equal(hdul["SCI"].data, result.image)


@pytest.mark.parametrize(
    "filtering",
    [None, FilteringConfig(steps=[], mask=RadiusMask(radius=0.5))],
    ids=["none", "no_steps"],
)
def test_run_without_steps_does_not_filter(tmp_path, monkeypatch, filtering):
    # Without the section, or without steps, _clean is not called: no filtering,
    # and none of its messages.
    monkeypatch.setattr(
        MapPipeline, "_clean", lambda *args: pytest.fail("the TOD was filtered")
    )

    MapPipeline(_config(tmp_path, filtering=filtering)).run()


def test_run_with_steps_filters(tmp_path, monkeypatch):
    calls = []
    clean = MapPipeline._clean

    def spy(self, scan, geometry):
        calls.append(scan)
        return clean(self, scan, geometry)

    monkeypatch.setattr(MapPipeline, "_clean", spy)
    config = _config(tmp_path, filtering=FilteringConfig(steps=[Baseline()]))

    MapPipeline(config).run()

    assert len(calls) == 1


def test_run_uses_the_solver_of_the_config(tmp_path):
    # Check that mapmaking.solver and mapmaking.residual_norm reach gls_map, and that the solver is
    # written in the FITS map.
    mapmaking = MapMakingConfig(tol=5e-2, solver="minres", residual_norm="m_inverse")
    config = _config(tmp_path, mapmaking=mapmaking)

    result = MapPipeline(config).run()

    assert result.solver.name == "minres"
    with fits.open(config.output.path) as hdul:
        assert hdul["MAPMAKING"].header["SOLVER"] == "minres"


def test_run_refuses_an_existing_output(tmp_path):
    # Check that it stops before the cleaning, which works in place on the scan.
    config = _config(tmp_path)
    config.output.path.parent.mkdir()
    config.output.path.touch()
    original = config.scan.tod.signal.copy()

    with pytest.raises(FileExistsError, match=r"already exists"):
        MapPipeline(config).run()

    np.testing.assert_array_equal(config.scan.tod.signal, original)


def test_run_overwrites_when_asked(tmp_path):
    output = MapOutputConfig(path=tmp_path / "map.fits", if_exists="overwrite")
    output.path.touch()

    MapPipeline(_config(tmp_path, output=output)).run()

    assert output.path.stat().st_size > 0


def test_run_numbers_the_map_when_asked(tmp_path):
    # the existing map is kept, the new one goes next to it
    output = MapOutputConfig(path=tmp_path / "map.fits", if_exists="number")
    output.path.write_bytes(b"old")

    result = MapPipeline(_config(tmp_path, output=output)).run()

    assert output.path.read_bytes() == b"old"
    np.testing.assert_array_equal(
        read_map(tmp_path / "map_001.fits").image, result.image
    )


_GBT = EarthLocation.from_geodetic(-79.8398, 38.4331, 807.0)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, _SRT_LOCATION),
        (
            {"location": LocationConfig(lon=-79.8398, lat=38.4331, height=807.0)},
            _GBT,
        ),
        ({"location": None}, None),
    ],
    ids=["default", "other", "none"],
)
def test_run_passes_the_location_to_write_map(tmp_path, monkeypatch, kwargs, expected):
    # write_map gets the EarthLocation of `config.location` (SRT by default), or None
    # without it: OBSGEO-X/Y/Z of an azel map, or its warning, are tested with
    # write_map.
    received = {}
    monkeypatch.setattr(
        "tolomeo._cli.map.pipeline.write_map", lambda **kw: received.update(kw)
    )

    MapPipeline(_config(tmp_path, **kwargs)).run()

    if expected is None:
        assert received["location"] is None
    else:
        np.testing.assert_allclose(
            [c.to_value(u.m) for c in received["location"].geocentric],
            [c.to_value(u.m) for c in expected.geocentric],
            rtol=0,
            atol=1e-6,
        )


def test_header(tmp_path):
    # The header of the map has only the telescope, the instrument and output.header,
    # which comes last.
    config = _config(
        tmp_path,
        output=MapOutputConfig(
            path=tmp_path / "map.fits", header={"INSTRUME": "other", "NDET": 99}
        ),
    )

    header = MapPipeline(config)._header(config.scan)

    assert header["TELESCOP"][0] == "SRT"
    assert header["INSTRUME"] == "other"
    assert header["NDET"] == 99
    assert set(header) == {"TELESCOP", "INSTRUME", "NDET"}


def test_mapmaking_keywords(tmp_path):
    config = _config(
        tmp_path,
        mapmaking=MapMakingConfig(tol=1e-4, maxiter=50, min_hits_frac=0.2),
    )
    inv_noise = estimate_inverse_noise(config.scan, nperseg=128, workers=1)

    keywords = MapPipeline(config)._mapmaking_keywords(config.scan, inv_noise)

    assert keywords["NDET"][0] == config.scan.tod.n_det
    assert keywords["NPERSEG"][0] == 128  # the value used, not the one of the config
    assert keywords["GLSTOL"][0] == 1e-4
    assert keywords["MAXITER"][0] == 50
    assert keywords["MINHITS"][0] == 0.2
    assert keywords["PATCH"][0] is False
    assert "PATCHMOD" not in keywords


def test_mapmaking_keywords_with_patch(tmp_path):
    config = _config(tmp_path, patch=PatchConfig(mode="spline", where="both"))
    inv_noise = estimate_inverse_noise(config.scan, nperseg=128, workers=1)

    keywords = MapPipeline(config)._mapmaking_keywords(config.scan, inv_noise)

    assert keywords["PATCH"][0] is True
    assert keywords["PATCHMOD"][0] == "spline"
    assert keywords["PATCHWHR"][0] == "both"
    assert "MINHITS" not in keywords


def test_calibration_keywords_without_calibration(tmp_path):
    config = _config(tmp_path)

    assert MapPipeline(config)._calibration_keywords() is None


def test_calibration_keywords(tmp_path):
    # One value each: the keywords have no number. Without tau_scan the opacity of the
    # correction, TAUSCAN, is the one of the skydips.
    calibration = CalibrationConfig(skydip=tmp_path, T_atm=270, tau_atm=0.1)
    config = _config(tmp_path, calibration=calibration)

    keywords = MapPipeline(config)._calibration_keywords()

    assert {name: value for name, (value, _) in keywords.items()} == {
        "OPACORR": True,
        "TATM": 270.0,
        "TAUATM": 0.1,
        "TAUSCAN": 0.1,
    }


def test_calibration_keywords_one_value_per_skydip(tmp_path):
    calibration = CalibrationConfig(
        skydip=tmp_path, T_atm=[267.0, 265.0], tau_atm=[0.16, 0.18], tau_scan=0.12
    )
    config = _config(tmp_path, calibration=calibration)

    keywords = MapPipeline(config)._calibration_keywords()

    assert {name: value for name, (value, _) in keywords.items()} == {
        "OPACORR": True,
        "TATM1": 267.0,
        "TATM2": 265.0,
        "TAUATM1": 0.16,
        "TAUATM2": 0.18,
        "TAUSCAN": 0.12,
    }


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"tau_scan": 0.05}, {"TAUSCAN": 0.05}),
        ({"tau_scan": [0.05, 0.07]}, {"TAU1": 0.05, "TAU2": 0.07}),
        ({"correct_opacity": False}, {}),
    ],
    ids=["one_for_all", "one_per_scan", "without_correction"],
)
def test_calibration_keywords_opacity_of_the_correction(tmp_path, kwargs, expected):
    # The opacity that the correction used: one keyword for a single value, one per
    # scan for a list, none without the correction.
    calibration = CalibrationConfig(skydip=tmp_path, T_atm=267.0, tau_atm=0.1, **kwargs)
    config = _config(tmp_path, calibration=calibration)

    keywords = MapPipeline(config)._calibration_keywords()

    taus = {name: value for name, (value, _) in keywords.items() if "TAU" in name}
    assert taus == {"TAUATM": 0.1} | expected


def test_run_writes_the_seeds(tmp_path):
    # Null seeds too: the ones drawn are in the FITS file, so the map can be made again.
    scan = make_scan()
    scan.tod.flags[300:320] = False  # a hole to fill
    config = _config(
        tmp_path,
        scan=scan,
        patch=PatchConfig(where="both", seed=None),
        noise=NoiseConfig(nperseg=128, leave_one_out=False, seed=None),
        mapmaking=MapMakingConfig(tol=5e-2, error_sims=2, seed=None),
    )

    result = MapPipeline(config).run()

    header = fits.getheader(config.output.path, "MAPMAKING")
    assert (header["PATCHSD"],) == result.fill_seeds.patch
    assert header["FILLSD"] == result.fill_seeds.source
    seed = fits.getval(config.output.path, "SIMSEED", extname="ERROR")
    assert seed == result.noise_sims.seed
    assert len({header["PATCHSD"], header["FILLSD"], seed}) == 3


def test_gls_map_passes_the_options(tmp_path, monkeypatch):
    # Check that every field of config.mapmaking, but the method, reaches gls_map.
    options = MapMakingConfig(
        method="gls",
        solver="minres",
        residual_norm="m_inverse",
        tol=1e-4,
        maxiter=50,
        min_hits_frac=0.2,
        error_sims=3,
        error_from="data",
        seed=7,
    )
    assert options.model_fields_set == set(MapMakingConfig.model_fields)
    config = _config(tmp_path, mapmaking=options, workers=2)
    received = {}
    monkeypatch.setattr(
        "tolomeo._cli.map.pipeline.gls_map", lambda **kwargs: received.update(kwargs)
    )

    MapPipeline(config)._gls_map(config.scan, None, None)

    expected = options.model_dump(exclude={"method"}) | {"workers": 2}
    assert received.items() >= expected.items()


# what `destriper` and `mapmaking.method` change
_MASK = RadiusMask(radius=0.4)
_DESTRIPER = DestriperConfig(mask=_MASK, tol=1e-4)
_BINNED = MapMakingConfig(method="binned")


def _config_of_two_passes(tmp_path, **kwargs):
    """
    A config with a calibration and without ``noise``, on a scan with an atmosphere that
    the detectors see with different gains, and with some flagged samples.
    """
    scan = make_two_passes()
    rng = np.random.default_rng(7)
    atmosphere = np.cumsum(rng.normal(0.0, 0.5, scan.tod.n_samples))[:, None]
    scan.tod.signal[:] += atmosphere * np.array([1.05, 0.9, 1.0, 1.05])
    scan.tod.flags[300:320] = False
    calibration = CalibrationConfig(skydip=_skydip_dir(tmp_path), **_ATMOSPHERE)
    fields = {"scan": scan, "calibration": calibration, "noise": NoiseConfig()}
    return _config(tmp_path, **(fields | kwargs))


def _calibrated(config):
    responsivity = skydip_responsivity(
        read_skydip(config.calibration.skydip), **_ATMOSPHERE
    )
    return antenna_temperature(
        config.scan, responsivity, tau_atm=_ATMOSPHERE["tau_atm"]
    )


def _destriped(config):
    """The scan with equal gains, its weights and its offsets, without the pipeline."""
    scan = equalize_gains(_calibrated(config), GEOMETRY, mask=_MASK)
    weights = estimate_inverse_noise(scan, mask=_MASK, geometry=GEOMETRY, workers=1)
    return scan, weights, destripe(scan, GEOMETRY, weights, mask=_MASK, tol=1e-4)


def test_run_binned(tmp_path):
    config = _config_of_two_passes(tmp_path, mapmaking=_BINNED)

    result = MapPipeline(config).run()

    expected = binned_map(_calibrated(config), GEOMETRY)
    np.testing.assert_allclose(result.image, expected.image, rtol=1e-10)
    header = fits.getheader(config.output.path, "MAPMAKING")
    assert header["SOLVER"] == "binned"
    assert header["DESTRIPE"] is False
    assert not {"NPERSEG", "GLSTOL", "MAXITER"} & set(header)


def test_run_destriper_binned(tmp_path):
    # The offsets are removed once, with the weights of the scan that has them.
    mapmaking = _BINNED.model_copy(update={"error_sims": 2, "seed": 3})
    config = _config_of_two_passes(tmp_path, destriper=_DESTRIPER, mapmaking=mapmaking)

    result = MapPipeline(config).run()

    scan, weights, baselines = _destriped(config)
    expected = destriped_map(scan, GEOMETRY, baselines, weights, error_sims=2, seed=3)
    np.testing.assert_allclose(result.image, expected.image, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(result.error, expected.error, rtol=1e-6)
    header = fits.getheader(config.output.path, "MAPMAKING")
    assert header["NPERSEG"] == weights.nperseg
    assert (header["SOLVER"], header["DESTRIPE"]) == ("binned", True)
    assert fits.getval(config.output.path, "ERRFROM", extname="ERROR") == "data"
    assert not {"GLSTOL", "MAXITER"} & set(header)


def test_run_destriper_gls(tmp_path):
    # The patch and the noise of `noise` come after the offsets are removed.
    config = _config_of_two_passes(
        tmp_path,
        destriper=_DESTRIPER,
        patch=PatchConfig(where="both"),
        noise=NoiseConfig(nperseg=64, leave_one_out=False),
        mapmaking=MapMakingConfig(tol=1e-3),
    )

    result = MapPipeline(config).run()

    scan, _, baselines = _destriped(config)
    clean = remove_baselines(scan, baselines).patch(where="both")
    inv_noise = estimate_inverse_noise(clean, nperseg=64)
    expected = gls_map(clean, GEOMETRY, inv_noise, tol=1e-3)
    np.testing.assert_allclose(result.image, expected.image, rtol=1e-6, atol=1e-9)
    header = fits.getheader(config.output.path, "MAPMAKING")
    assert header["NPERSEG"] == 64
    assert (header["SOLVER"], header["DESTRIPE"]) == ("cg", True)
    assert header["DSITER"] == baselines.n_iter
    assert header["GLSTOL"] == 1e-3


def test_prepare_does_not_depend_on_the_method(tmp_path):
    # Also with `method: binned` the offsets are removed: `tolomeo gain` fits this scan.
    config = _config_of_two_passes(tmp_path, destriper=_DESTRIPER, mapmaking=_BINNED)

    scan, inv_noise = MapPipeline(config)._prepare()

    with_offsets, _, baselines = _destriped(config)
    expected = remove_baselines(with_offsets, baselines)
    np.testing.assert_allclose(scan.tod.signal, expected.tod.signal, atol=1e-9)
    expected_noise = MapPipeline(config)._estimate_noise(expected)
    np.testing.assert_allclose(
        inv_noise.inv_noiseps, expected_noise.inv_noiseps, rtol=1e-6
    )


@pytest.mark.parametrize("method", ["binned", "gls"])
def test_run_passes_the_workers_to_every_step(tmp_path, monkeypatch, method):
    # Check that config.workers reaches every function of the run that has `workers`.
    received = {}

    def spy(name):
        function = getattr(pipeline, name)

        def spied(*args, **kwargs):
            received[name] = kwargs["workers"]
            return function(*args, **kwargs)

        return spied

    names = ["read_skydip", "estimate_inverse_noise", "destripe"]
    names.append({"binned": "destriped_map", "gls": "gls_map"}[method])
    for name in names:
        monkeypatch.setattr(pipeline, name, spy(name))
    options = {"mapmaking": MapMakingConfig(method=method), "workers": 2}
    if method == "gls":
        options |= {"patch": PatchConfig(where="both"), "noise": NoiseConfig()}
    config = _config_of_two_passes(tmp_path, destriper=_DESTRIPER, **options)

    MapPipeline(config).run()

    assert received == dict.fromkeys(names, 2)


def test_equalize_gains_only_if_asked(tmp_path):
    destriper = DestriperConfig(equalize_gains=False)
    config = _config_of_two_passes(tmp_path, destriper=destriper, mapmaking=_BINNED)

    assert MapPipeline(config)._equalize_gains(config.scan) is config.scan


def test_destripe_passes_the_options(tmp_path, monkeypatch):
    # Check that every field of config.destriper, but `equalize_gains`, reaches destripe.
    options = DestriperConfig(
        equalize_gains=False,
        common_mode=False,
        n_modes=2,
        baseline_length=0.5,
        mask=_MASK,
        residual_norm="m_inverse",
        tol=1e-3,
        maxiter=40,
    )
    assert options.model_fields_set == set(DestriperConfig.model_fields)
    config = _config_of_two_passes(tmp_path, destriper=options, mapmaking=_BINNED)
    received = {}
    monkeypatch.setattr(
        "tolomeo._cli.map.pipeline.destripe",
        lambda *args, **kwargs: received.update(kwargs),
    )

    MapPipeline(config)._destripe(config.scan, None)

    expected = {name: getattr(options, name) for name in DestriperConfig.model_fields}
    del expected["equalize_gains"]
    assert received == expected | {"workers": 1}


def test_destriped_map_passes_the_options(tmp_path, monkeypatch):
    options = {"min_hits_frac": 0.2, "error_sims": 3, "seed": 7}
    config = _config_of_two_passes(
        tmp_path,
        destriper=_DESTRIPER,
        mapmaking=MapMakingConfig(method="binned", **options),
        workers=2,
    )
    received = {}
    monkeypatch.setattr(
        "tolomeo._cli.map.pipeline.destriped_map",
        lambda *args, **kwargs: received.update(kwargs),
    )

    MapPipeline(config)._destriped_map(config.scan, None, None)

    assert received == options | {"workers": 2}


def test_patch_without_patch_returns_the_scan(tmp_path):
    config = _config(tmp_path)

    assert MapPipeline(config)._patch(config.scan) is config.scan


def test_patch_passes_where(tmp_path, monkeypatch):
    # Check that every field of config.patch, `where` included, and config.workers reach
    # Scan.patch.
    config = _config(tmp_path, patch=PatchConfig(where="both", seed=3))
    received = {}

    def fake_patch(self, **kwargs):
        received.update(kwargs)
        return self

    monkeypatch.setattr("tolomeo.scan.Scan.patch", fake_patch)
    MapPipeline(config)._patch(config.scan)

    assert received == {
        "mode": "constrained",
        "where": "both",
        "side": "previous",
        "seed": 3,
        "background": None,  # no mask in patch nor in filtering
        "workers": 1,
    }


def _received_by_patch(config, monkeypatch):
    """The keyword arguments that MapPipeline._patch passes to Scan.patch."""
    received = {}

    def fake_patch(self, **kwargs):
        received.update(kwargs)
        return self

    monkeypatch.setattr("tolomeo.scan.Scan.patch", fake_patch)
    MapPipeline(config)._patch(config.scan)
    return received


@pytest.mark.parametrize(
    "filtering_mask", [None, RadiusMask(radius=0.7)], ids=["alone", "with_filtering"]
)
def test_patch_builds_the_mask(tmp_path, monkeypatch, filtering_mask):
    # Check that the background of Scan.patch is patch.mask, built on the scan that
    # _patch receives, whatever the mask of the filtering.
    mask = RadiusMask(radius=0.5)
    config = _config(
        tmp_path,
        patch=PatchConfig(mask=mask),
        filtering=FilteringConfig(mask=filtering_mask),
    )

    received = _received_by_patch(config, monkeypatch)

    np.testing.assert_array_equal(
        received["background"], mask.build(config.scan, GEOMETRY)
    )


def test_patch_does_not_borrow_the_mask_of_filtering(tmp_path, monkeypatch):
    # Without patch.mask there is no background, also with a mask in the filtering.
    config = _config(
        tmp_path,
        patch=PatchConfig(),
        filtering=FilteringConfig(mask=RadiusMask(radius=0.7)),
    )

    received = _received_by_patch(config, monkeypatch)

    assert received["background"] is None


def test_patch_spline_does_not_build_the_mask(tmp_path, monkeypatch):
    # Check that with mode spline patch.mask is not built, with a warning.
    config = _config(
        tmp_path, patch=PatchConfig(mode="spline", mask=RadiusMask(radius=0.5))
    )
    monkeypatch.setattr(
        RadiusMask, "build", lambda *args: pytest.fail("the mask was built")
    )

    with pytest.warns(UserWarning, match="ignored with `mode: spline`"):
        received = _received_by_patch(config, monkeypatch)

    assert received["background"] is None


def test_patch_spline_with_the_mask_of_filtering_does_not_warn(tmp_path, monkeypatch):
    # Check that a mask in the filtering does not make the spline warn: only
    # patch.mask does.
    config = _config(
        tmp_path,
        patch=PatchConfig(mode="spline"),
        filtering=FilteringConfig(mask=RadiusMask(radius=0.5)),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        received = _received_by_patch(config, monkeypatch)

    assert received["background"] is None


def test_calibrate_without_calibration_returns_the_scan(tmp_path):
    config = _config(tmp_path)

    assert MapPipeline(config)._calibrate(config.scan) is config.scan


def test_calibrate_with_skydips(tmp_path):
    # The skydips give a responsivity of -2 per kelvin for every detector.
    calibration = CalibrationConfig(
        skydip=_skydip_dir(tmp_path), correct_opacity=False, **_ATMOSPHERE
    )
    config = _config(tmp_path, calibration=calibration)

    scan = MapPipeline(config)._calibrate(config.scan)

    np.testing.assert_allclose(scan.tod.signal, config.scan.tod.signal / -2.0)
    assert scan.tod.unit == "K"


def test_calibrate_with_the_opacity_of_the_scan(tmp_path):
    # The responsivity comes from the skydips with their opacity (0.16 in
    # _skydip_dir), the correction uses the one of the scan: with 0 the transmission
    # is 1, as without the correction.
    skydips = _skydip_dir(tmp_path)
    calibration = CalibrationConfig(skydip=skydips, tau_scan=0.0, **_ATMOSPHERE)
    config = _config(tmp_path, calibration=calibration)

    scan = MapPipeline(config)._calibrate(config.scan)

    np.testing.assert_allclose(scan.tod.signal, config.scan.tod.signal / -2.0)


@pytest.mark.parametrize("tau_scan", [0.07, [0.07, 0.08]], ids=["one", "per_scan"])
def test_calibrate_passes_the_opacity_of_the_scan(tmp_path, monkeypatch, tau_scan):
    # antenna_temperature gets tau_scan, not the tau_atm of the skydips, also when it
    # gives one value per scan.
    received = {}

    def spy(scan, responsivity, tau_atm=None):
        received["tau"] = tau_atm
        return scan

    monkeypatch.setattr("tolomeo._cli.map.pipeline.antenna_temperature", spy)
    calibration = CalibrationConfig(
        skydip=_skydip_dir(tmp_path), tau_scan=tau_scan, **_ATMOSPHERE
    )
    config = _config(tmp_path, calibration=calibration)

    MapPipeline(config)._calibrate(config.scan)

    assert received["tau"] == tau_scan


def test_estimate_noise_does_not_borrow_the_mask_of_filtering(tmp_path):
    # Without noise.mask no sample is left out of the spectra, also with a mask in
    # the filtering.
    config = _config(tmp_path, filtering=FilteringConfig(mask=RadiusMask(radius=0.5)))

    inv_noise = MapPipeline(config)._estimate_noise(config.scan)

    expected = estimate_inverse_noise(
        config.scan, nperseg=128, geometry=GEOMETRY, workers=1
    )
    np.testing.assert_allclose(inv_noise.inv_noiseps, expected.inv_noiseps)


def test_estimate_noise_passes_the_source_fill(tmp_path):
    # noise.source_fill and noise.seed arrive at estimate_inverse_noise: the spectra are
    # those of a direct call, and not those of the defaults.
    mask = RadiusMask(radius=0.5)
    noise = {"nperseg": 128, "mask": mask}
    fill = {"source_fill": "linear", "seed": 5}
    config = _config(tmp_path, noise=NoiseConfig(**noise, **fill, leave_one_out=False))

    inv_noise = MapPipeline(config)._estimate_noise(config.scan).inv_noiseps

    kwargs = {**noise, "geometry": GEOMETRY, "workers": 1}
    expected = estimate_inverse_noise(config.scan, **kwargs, **fill)
    defaults = estimate_inverse_noise(config.scan, **kwargs)
    np.testing.assert_array_equal(inv_noise, expected.inv_noiseps)
    assert not np.allclose(inv_noise, defaults.inv_noiseps)


def test_estimate_noise_leave_one_out_without_the_mask_of_filtering(tmp_path):
    # Check that with noise.leave_one_out the mask of the filtering is not passed:
    # estimate_inverse_noise would refuse it.
    scan = make_two_passes()
    calibrated = scan.model_copy(
        update={"tod": scan.tod.model_copy(update={"unit": "K"})}
    )
    config = _config(
        tmp_path,
        scan=calibrated,
        filtering=FilteringConfig(mask=RadiusMask(radius=0.5)),
        noise=NoiseConfig(nperseg=128, leave_one_out=True),
    )

    inv_noise = MapPipeline(config)._estimate_noise(config.scan)

    expected = estimate_inverse_noise(
        config.scan, nperseg=128, geometry=GEOMETRY, leave_one_out=True, workers=1
    )
    np.testing.assert_allclose(inv_noise.inv_noiseps, expected.inv_noiseps)


def test_estimate_noise_single_scan_without_a_mask(tmp_path):
    # Check that with one scan the leave-one-out gives way, with a warning, to the
    # spectra of all the good samples: neither it nor the mask of the filtering.
    config = _config(
        tmp_path,
        filtering=FilteringConfig(mask=RadiusMask(radius=0.5)),
        noise=NoiseConfig(nperseg=128, leave_one_out=True),
    )

    with pytest.warns(UserWarning, match="estimated without a mask"):
        inv_noise = MapPipeline(config)._estimate_noise(config.scan)

    expected = estimate_inverse_noise(config.scan, nperseg=128, workers=1)
    np.testing.assert_allclose(inv_noise.inv_noiseps, expected.inv_noiseps)


# -----------------------------------------------------------------------------
# output.unit
# -----------------------------------------------------------------------------


def _run_in(folder, **kwargs):
    """Run the pipeline with the output in ``folder``; return the map and its header."""
    output = MapOutputConfig(path=folder / "map.fits", **kwargs.pop("output", {}))
    config = _config(folder, output=output, **kwargs)
    result = MapPipeline(config).run()
    return result, fits.getheader(config.output.path, 0)


def test_run_converts_to_output_unit_without_calibration(tmp_path):
    # A phase can change its angular unit without the skydips: the map in mrad is
    # 1000 times the map in rad, and BUNIT says so.
    in_rad, _ = _run_in(tmp_path / "rad")
    in_mrad, header = _run_in(tmp_path / "mrad", output={"unit": "mrad"})

    np.testing.assert_allclose(in_mrad.image, 1000 * in_rad.image, rtol=1e-12)
    assert in_mrad.unit == header["BUNIT"] == "mrad"
    assert in_mrad.gain is None
    assert "GAIN" not in header


def test_run_converts_to_jy_per_beam_with_the_gain(tmp_path):
    # With a gain of 0.5 K/Jy, 1 K is 2 Jy/beam; the gain goes in the header.
    gain = AntennaGain(value=0.5, stat_error=0.01, source=Calibrator(name="MARS"))
    skydips = _skydip_dir(tmp_path)
    in_kelvin, _ = _run_in(
        tmp_path / "k", calibration=CalibrationConfig(skydip=skydips, **_ATMOSPHERE)
    )
    in_jy, header = _run_in(
        tmp_path / "jy",
        calibration=CalibrationConfig(skydip=skydips, gain=gain, **_ATMOSPHERE),
        output={"unit": "Jy/beam"},
    )

    np.testing.assert_allclose(in_jy.image, 2 * in_kelvin.image, rtol=1e-12)
    assert in_jy.unit == header["BUNIT"] == "Jy beam-1"
    assert in_jy.gain == gain
    gain_header = fits.getheader(tmp_path / "jy" / "map.fits", "GAIN")
    assert gain_header["VALUE"] == 0.5
    assert gain_header["STATERR"] == 0.01
    assert gain_header["SOURCE"] == "MARS"
    calibration = fits.getheader(tmp_path / "jy" / "map.fits", "CALIB")
    assert calibration["TATM"] == _ATMOSPHERE["T_atm"]


def test_run_writes_the_frequency(tmp_path):
    # The frequency of the TOD goes to the map and to FREQ: a map read back can be
    # converted to a brightness temperature.
    scan = make_scan()
    scan = scan.model_copy(
        update={"tod": scan.tod.model_copy(update={"frequency": 90.0})}
    )

    result, header = _run_in(tmp_path, scan=scan)

    assert result.frequency == header["FREQ"] == 90.0


def test_run_keeps_the_band_of_the_yaml_file(tmp_path):
    # A passband in the YAML file goes to the TOD and to the map, which keeps it;
    # FREQ is its center, 90 GHz for this symmetric band.
    (tmp_path / "band.dat").write_text("80 0.5\n90 1.0\n100 0.5\n")
    text = MAP_YAML + "frequency:\n  path: band.dat\n"
    config = MapConfig.from_yaml(write_map_yaml(tmp_path, text))

    result = MapPipeline(config).run()

    assert isinstance(result.frequency, Bandpass)
    assert fits.getheader(config.output.path, 0)["FREQ"] == pytest.approx(90.0)


def test_run_map_read_back_converts_to_brightness_temperature(tmp_path):
    # The whole way, as from a notebook: a calibrated map written by the pipeline,
    # without a frequency, read back and converted to T_b with the gain of 15
    # December, which has the solid angle of its beam and its frequency.
    skydips = CalibrationConfig(skydip=_skydip_dir(tmp_path), **_ATMOSPHERE)
    _run_in(tmp_path, calibration=skydips)
    gain = AntennaGain(value=0.0603, frequency=90.0, beam=round_beam(379.0))

    read = read_map(tmp_path / "map.fits")
    brightness = read.to("K", gain=gain, temperature_type="brightness")

    assert read.temperature_type == "antenna"
    assert read.frequency is None
    np.testing.assert_allclose(brightness.image, 7.4806 * read.image, rtol=1e-4)
    assert brightness.temperature_type == "brightness"
    assert brightness.frequency == 90.0


def test_run_writes_the_time_of_the_first_sample(tmp_path):
    # MJD-OBS and DATE-OBS come from MapResult.observation, through write_map.
    _, header = _run_in(tmp_path)

    assert header["MJD-OBS"] == MJD_START
    assert header["DATE-OBS"] == Time(MJD_START, format="mjd").isot
