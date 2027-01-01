from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import EarthLocation
from astropy.io import fits
from astropy.time import Time

from tests.common import DEC0, RA0
from tolomeo.calibration import AntennaGain, Beam, Calibrator, CalibratorFit
from tolomeo.coordinates._ephemeris import _SRT_LOCATION
from tolomeo.instrument import Bandpass
from tolomeo.io import convert_map, header_table, read_map, write_map
from tolomeo.io._map import check_fits_suffix
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import (
    FillSeeds,
    MapResult,
    NoiseSims,
    Observation,
    SolverInfo,
)
from tolomeo.scan import DestriperInfo

rng = np.random.default_rng(3)

NX, NY = 6, 4


def _map_result(
    frame="radec",
    projection="sin",
    weights=True,
    unit="K",
    temperature_type="antenna",
    frequency=None,
    source_name=None,
    mjd=None,
    mean_elevation=None,
    error=False,
):
    """
    A MapResult with random maps on a small grid. The solver is ``"minres"``, not the
    default of ``gls_map``, so that a reader that ignores ``SOLVER`` shows up.
    """
    geometry = MapGeometry(
        nx=NX,
        ny=NY,
        pixel_size=12.5,
        center=(RA0, DEC0),
        projection=projection,
        frame=frame,
    )
    return MapResult(
        image=rng.standard_normal((NY, NX)),
        hits=rng.integers(0, 100, (NY, NX)),
        geometry=geometry,
        weights=rng.random((NY, NX)) if weights else None,
        error=rng.random((NY, NX)) if error else None,
        unit=unit,
        temperature_type=temperature_type,
        frequency=frequency,
        solver=SolverInfo(name="minres", n_iter=17, residual=3.5e-7, converged=False),
        noise_sims=(
            NoiseSims(n_sims=30, n_failed=2, seed=7, error_from="data")
            if error
            else None
        ),
        observation=Observation(
            source_name=source_name, mjd=mjd, mean_elevation=mean_elevation
        ),
    )


def _assert_same_map(read, result):
    np.testing.assert_array_equal(read.image, result.image)
    np.testing.assert_array_equal(read.hits, result.hits)
    if result.weights is None:
        assert read.weights is None
    else:
        np.testing.assert_array_equal(read.weights, result.weights)
    if result.error is None:
        assert read.error is None
    else:
        np.testing.assert_array_equal(read.error, result.error)
    assert read.noise_sims == result.noise_sims
    assert read.fill_seeds == result.fill_seeds
    assert read.solver == result.solver
    assert read.unit == result.unit
    assert read.temperature_type == result.temperature_type
    assert read.frequency == result.frequency
    assert read.observation == result.observation
    assert read.gain == result.gain

    geometry, expected = read.geometry, result.geometry
    assert (geometry.nx, geometry.ny) == (expected.nx, expected.ny)
    assert np.isclose(geometry.pixel_size, expected.pixel_size, rtol=1e-12)
    np.testing.assert_allclose(geometry.center, expected.center, rtol=1e-12)
    assert geometry.projection == expected.projection
    assert geometry.frame == expected.frame


# -----------------------------------------------------------------------------
# check_fits_suffix
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["map.fits", "map.FIT", "map.fts", "map.fits.gz"])
def test_check_fits_suffix_valid(name):
    check_fits_suffix(Path(name))


@pytest.mark.parametrize("name", ["map.txt", "map", "map.fits.zip"])
def test_check_fits_suffix_invalid_raises(name):
    with pytest.raises(ValueError, match=r"must end with one of"):
        check_fits_suffix(Path(name))


# -----------------------------------------------------------------------------
# write_map / read_map
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("projection", ["sin", "tan", "zea"])
def test_map_round_trip_radec(tmp_path, projection):
    result = _map_result(projection=projection)
    path = tmp_path / "map.fits"

    write_map(result, path)

    _assert_same_map(read_map(path), result)


def test_write_map_azel_location(tmp_path):
    # An azel map gives the position of the telescope, SRT by default: horizontal
    # coordinates depend on where they are measured.
    elsewhere = EarthLocation.from_geodetic(
        lon=-79.84 * u.deg, lat=38.43 * u.deg, height=800 * u.m
    )
    default, other = tmp_path / "default.fits", tmp_path / "other.fits"
    write_map(_map_result(frame="azel"), default)
    write_map(_map_result(frame="azel"), other, location=elsewhere)

    for path, location in [(default, _SRT_LOCATION), (other, elsewhere)]:
        header = fits.getheader(path)
        for axis in "XYZ":
            expected = getattr(location, axis.lower()).to_value(u.m)
            assert header[f"OBSGEO-{axis}"] == pytest.approx(expected)


def test_write_map_azel_without_location_warns(tmp_path):
    path = tmp_path / "map.fits"

    with pytest.warns(RuntimeWarning, match="location"):
        write_map(_map_result(frame="azel"), path, location=None)

    assert "OBSGEO-X" not in fits.getheader(path)


@pytest.mark.parametrize("location", [_SRT_LOCATION, None])
def test_write_map_radec_has_no_location(tmp_path, location):
    # A radec map does not depend on where it was measured: no position, and no
    # warning without one.
    path = tmp_path / "map.fits"
    write_map(_map_result(), path, location=location)

    assert "OBSGEO-X" not in fits.getheader(path)


def test_map_round_trip_azel(tmp_path):
    # Check that the centre and the projection of an azel map, which are not in its
    # WCS, are read back from FRAME, OBSRA, OBSDEC and PROJ.
    result = _map_result(frame="azel", projection="tan")
    path = tmp_path / "map.fits"

    write_map(result, path)

    _assert_same_map(read_map(path), result)


def test_map_round_trip_without_weights_and_unit(tmp_path):
    result = _map_result(weights=False, unit=None, temperature_type=None)
    path = tmp_path / "map.fits.gz"

    write_map(result, path)

    _assert_same_map(read_map(path), result)


def test_map_round_trip_with_the_error(tmp_path):
    # ERROR follows WEIGHTS and has the unit of the map.
    path = tmp_path / "map.fits"
    result = _map_result(error=True)

    write_map(result, path)

    _assert_same_map(read_map(path), result)
    with fits.open(path) as hdul:
        assert [hdu.name for hdu in hdul] == [
            "SCI",
            "HITS",
            "WEIGHTS",
            "ERROR",
            "MAPMAKING",
        ]
        assert hdul["ERROR"].header["BUNIT"] == "K"
        assert hdul["ERROR"].header["TEMPTYPE"] == "antenna"
        assert hdul["ERROR"].header["NSIMS"] == 30
        assert hdul["ERROR"].header["NFAILED"] == 2
        assert hdul["ERROR"].header["SIMSEED"] == 7
        assert hdul["ERROR"].header["ERRFROM"] == "data"


@pytest.mark.parametrize(
    "seeds, names",
    [
        (FillSeeds(), []),
        (FillSeeds(patch=(0,), source=1), ["PATCHSD", "FILLSD"]),
        (FillSeeds(patch=(4, 0)), ["PATCHSD1", "PATCHSD2"]),
    ],
    ids=["none", "both", "two_patches"],
)
def test_map_round_trip_of_the_fill_seeds(tmp_path, seeds, names):
    path = tmp_path / "map.fits"
    result = _map_result().model_copy(update={"fill_seeds": seeds})

    write_map(result, path)

    assert read_map(path).fill_seeds == seeds
    header = fits.getheader(path, "MAPMAKING")
    assert [name for name in header if name.startswith(("PATCHSD", "FILLSD"))] == names
    assert fits.getval(path, "NUMPY") == np.__version__


@pytest.mark.parametrize(
    "destriper, names",
    [
        (None, ["DESTRIPE"]),
        (
            DestriperInfo(n_modes=2, n_iter=136, residual=9.8e-7, converged=True),
            ["DESTRIPE", "DSMODES", "DSITER", "DSRESID", "DSCONV"],
        ),
        (
            DestriperInfo(
                n_modes=0,
                n_iter=300,
                residual=1e-3,
                converged=False,
                baseline_length=2.5,
            ),
            ["DESTRIPE", "DSMODES", "DSLENGTH", "DSITER", "DSRESID", "DSCONV"],
        ),
    ],
    ids=["none", "two_modes", "baseline_length"],
)
def test_map_round_trip_of_the_destriper(tmp_path, destriper, names):
    path = tmp_path / "map.fits"

    write_map(_map_result().model_copy(update={"destriper": destriper}), path)

    assert read_map(path).destriper == destriper
    header = fits.getheader(path, "MAPMAKING")
    assert [name for name in header if name.startswith(("DESTRIPE", "DS"))] == names
    assert header["DESTRIPE"] is (destriper is not None)


def test_read_map_written_before_the_destriper_keywords(tmp_path):
    path = tmp_path / "map.fits"
    write_map(_map_result(error=True), path)
    fits.delval(path, "DESTRIPE", extname="MAPMAKING")
    fits.delval(path, "ERRFROM", extname="ERROR")

    result = read_map(path)

    assert result.destriper is None
    assert result.noise_sims == NoiseSims(n_sims=30, n_failed=2, seed=7)


def test_read_map_without_the_seed_of_the_simulations(tmp_path):
    # A file written before SIMSEED: the seed is not known.
    path = tmp_path / "map.fits"
    write_map(_map_result(error=True), path)
    fits.delval(path, "SIMSEED", extname="ERROR")

    noise_sims = NoiseSims(n_sims=30, n_failed=2, seed=None, error_from="data")
    assert read_map(path).noise_sims == noise_sims


def test_map_round_trip_of_a_binned_map(tmp_path):
    # Its error does not come from simulations: the header must not say it does.
    path = tmp_path / "map.fits"
    result = _map_result(weights=False, error=True).model_copy(
        update={
            "solver": SolverInfo(name="binned", n_iter=0, residual=0.0),
            "noise_sims": None,
        }
    )

    write_map(result, path)

    _assert_same_map(read_map(path), result)
    header = fits.getheader(path, "ERROR")
    assert "NSIMS" not in header
    assert "simulations" not in str(header["COMMENT"])


def test_map_round_trip_converted_unit(tmp_path):
    # Check that the unit given by MapResult.to is written as BUNIT and read back.
    result = _map_result().to("mJy/beam", gain=0.5)
    path = tmp_path / "map.fits"

    write_map(result, path)

    read = read_map(path)
    _assert_same_map(read, result)
    assert read.unit == "mJy beam-1"


_GAIN_KEYWORDS = {
    "STATERR",
    "MODELERR",
    "FREQ",
    "MJD",
    "MEANEL",
    "SOURCE",
    "FLUX",
    "FLUXERR",
    "TB",
    "TBERR",
    "DIAMETER",
    "SPECIDX",
}

# a gain with every field that the GAIN extension keeps
_FULL_GAIN = AntennaGain(
    value=0.028,
    stat_error=3.5e-4,
    model_error=1.4e-3,
    frequency=89.39,
    mjd=60765.9201,
    mean_elevation=35.0,
    source=Calibrator(
        name="MARS",
        flux=150.0,
        flux_error=7.5,
        t_b=210.0,
        t_b_error=4.0,
        diameter=6.0,
        spectral_index=2.0,
    ),
)


def test_write_map_gain_extension(tmp_path):
    # The gain goes in an extension of its own, GAIN, with only a header: its errors,
    # its frequency, its time and its calibrator, each only if known, and none of it
    # in the header of the map. A comment longer than the card would be truncated
    # with a VerifyWarning, an error in the tests.
    path, bare, none = (tmp_path / f"{name}.fits" for name in ("map", "bare", "none"))

    write_map(_map_result().to("Jy/beam", gain=_FULL_GAIN), path)
    write_map(_map_result().to("Jy/beam", gain=0.028), bare)
    write_map(_map_result(), none)

    with fits.open(path) as hdul:
        assert hdul["GAIN"].data is None
        header = hdul["GAIN"].header
        assert header["VALUE"] == 0.028
        assert header["STATERR"] == 3.5e-4
        assert header["MODELERR"] == 1.4e-3
        assert header["FREQ"] == 89.39
        assert header["MJD"] == 60765.9201
        assert header["MEANEL"] == 35.0
        assert header["SOURCE"] == "MARS"
        assert header["FLUX"] == 150.0
        assert header["FLUXERR"] == 7.5
        assert header["TB"] == 210.0
        assert header["TBERR"] == 4.0
        assert header["DIAMETER"] == 6.0
        assert header["SPECIDX"] == 2.0
        assert not {"VALUE", "GAIN", "GAINSTAT", "GAINCAL"} & set(hdul["SCI"].header)
    header = fits.getheader(bare, "GAIN")
    assert header["VALUE"] == 0.028
    assert not _GAIN_KEYWORDS & set(header)
    with fits.open(none) as hdul:
        assert "GAIN" not in hdul


def test_map_round_trip_of_a_gain_with_every_field(tmp_path):
    path = tmp_path / "map.fits"

    write_map(_map_result().to("mJy/beam", gain=_FULL_GAIN), path)

    assert read_map(path).gain == _FULL_GAIN


def test_map_round_trip_gain_over_a_band(tmp_path):
    # A gain measured over a band is written with the center of the band, and read
    # back with it.
    band = Bandpass(
        frequency=np.array([80.0, 90.0, 100.0]), efficiency=np.array([0.5, 1.0, 0.5])
    )
    gain = AntennaGain(value=0.028, frequency=band)
    path = tmp_path / "map.fits"

    write_map(_map_result(frequency=90.0).to("mJy/beam", gain=gain), path)

    assert fits.getheader(path, "GAIN")["FREQ"] == pytest.approx(band.center)
    assert read_map(path).gain.frequency == pytest.approx(band.center)


def test_map_round_trip_gain(tmp_path):
    # Check that the gain, with its errors and its calibrator, is read back.
    gain = AntennaGain(
        value=0.028,
        stat_error=3.5e-4,
        model_error=1.4e-3,
        source=Calibrator(name="MARS"),
    )
    result = _map_result().to("mJy/beam", gain=gain)
    path = tmp_path / "map.fits"

    write_map(result, path)

    read = read_map(path)
    _assert_same_map(read, result)
    assert read.gain == gain


def test_map_round_trip_of_a_measured_gain(tmp_path):
    # The fit of the calibrator stays out of the file: the gain read back has
    # everything else.
    fit = CalibratorFit(
        x0=0.0, y0=0.0, offset=0.0, dilution=1.0, chi2_red=1.0, n_pixels=400
    )
    measured = AntennaGain(
        value=0.028,
        stat_error=3.5e-4,
        source=Calibrator(name="3C84", flux=23.87, diameter=0.0),
        fit=fit,
    )
    path = tmp_path / "map.fits"

    write_map(_map_result().to("mJy/beam", gain=measured), path)

    assert read_map(path).gain == measured.model_copy(update={"fit": None})


def test_map_round_trip_source_name(tmp_path):
    # Check that the source is written as OBJECT in every image HDU and read back.
    result = _map_result(source_name="CRAB")
    path = tmp_path / "map.fits"

    write_map(result, path)

    with fits.open(path) as hdul:
        assert all(hdu.header["OBJECT"] == "CRAB" for hdu in hdul[:3])
    _assert_same_map(read_map(path), result)


def test_write_map_extra_header_replaces_object(tmp_path):
    path = tmp_path / "map.fits"

    write_map(_map_result(source_name="CRAB"), path, extra_header={"OBJECT": "M1"})

    assert fits.getheader(path, 0)["OBJECT"] == "M1"


def test_write_map_header_and_extensions(tmp_path):
    path = tmp_path / "map.fits"

    write_map(
        _map_result(),
        path,
        extra_header={"OBJECT": "3C84"},
        config="name: run\nnote: però\n",
    )

    with fits.open(path) as hdul:
        names = [hdu.name for hdu in hdul]
        assert names == ["SCI", "HITS", "WEIGHTS", "MAPMAKING", "CONFIG"]
        assert hdul["MAPMAKING"].header["NITER"] == 17
        assert hdul["MAPMAKING"].header["SOLVER"] == "minres"
        assert not {"NITER", "RESID", "CONVERGD", "SOLVER"} & set(hdul["SCI"].header)
        assert hdul["SCI"].header["BUNIT"] == "K"
        assert hdul["HITS"].header["BUNIT"] == "count"
        assert all(hdu.header["OBJECT"] == "3C84" for hdu in hdul[:3])
        # the characters that are not ASCII are written as escape sequences
        assert list(hdul["CONFIG"].data["LINE"]) == ["name: run", "note: per\\xf2"]


def test_write_map_mapmaking_extension(tmp_path):
    # The keywords of the solver come first, then those of the run, in their order.
    path = tmp_path / "map.fits"

    write_map(
        _map_result(),
        path,
        mapmaking={"NPERSEG": (128, "Samples per noise block"), "GLSTOL": 1e-3},
    )

    header = fits.getheader(path, "MAPMAKING")
    keys = [key for key in header if key not in ("XTENSION", "BITPIX", "NAXIS")]
    solver = ["NITER", "RESID", "CONVERGD", "SOLVER"]
    assert keys[-7:] == [*solver, "DESTRIPE", "NPERSEG", "GLSTOL"]
    assert header["NPERSEG"] == 128
    assert header.comments["NPERSEG"] == "Samples per noise block"


def test_write_map_calibration_extension(tmp_path):
    # The keywords of the calibration go in CALIB, which a map without them does not
    # have.
    path, none = tmp_path / "map.fits", tmp_path / "none.fits"
    calibration = {"TATM": (267.0, "[K] Atmosphere temperature"), "TAU1": 0.12}

    write_map(_map_result(), path, calibration=calibration)
    write_map(_map_result(), none)

    with fits.open(path) as hdul:
        assert hdul["CALIB"].data is None
        assert hdul["CALIB"].header["TATM"] == 267.0
        assert hdul["CALIB"].header["TAU1"] == 0.12
        assert "TATM" not in hdul["SCI"].header
    with fits.open(none) as hdul:
        assert "CALIB" not in hdul


def test_read_map_without_mapmaking_raises(tmp_path):
    # A map written before the MAPMAKING extension existed is not read.
    path, old = tmp_path / "map.fits", tmp_path / "old.fits"
    write_map(_map_result(), path)
    with fits.open(path) as hdul:
        fits.HDUList([hdu for hdu in hdul if hdu.name != "MAPMAKING"]).writeto(old)

    with pytest.raises(ValueError, match="not a tolomeo map"):
        read_map(old)


def test_write_map_does_not_overwrite(tmp_path):
    path = tmp_path / "map.fits"
    write_map(_map_result(), path)

    with pytest.raises(FileExistsError, match="map.fits"):
        write_map(_map_result(), path)

    write_map(_map_result(), path, if_exists="overwrite")


def test_write_map_numbers_the_file_when_asked(tmp_path):
    path = tmp_path / "map.fits"
    path.write_bytes(b"old")

    write_map(_map_result(), path, if_exists="number")

    assert path.read_bytes() == b"old"
    assert read_map(tmp_path / "map_001.fits").solver == _map_result().solver


def test_write_map_invalid_suffix_raises(tmp_path):
    with pytest.raises(ValueError, match=r"must end with one of"):
        write_map(_map_result(), tmp_path / "map.npy")


def test_read_map_not_a_tolomeo_map_raises(tmp_path):
    # Check that a FITS image without the keywords of tolomeo is refused.
    path = tmp_path / "other.fits"
    fits.PrimaryHDU(np.zeros((NY, NX))).writeto(path)

    with pytest.raises(ValueError, match=r"is not a tolomeo map: missing"):
        read_map(path)


def test_read_map_without_data_raises(tmp_path):
    path = tmp_path / "empty.fits"
    fits.PrimaryHDU().writeto(path)

    with pytest.raises(ValueError, match=r"the primary HDU has no data"):
        read_map(path)


def test_map_round_trip_mjd(tmp_path):
    # MJD-OBS and DATE-OBS are written in every image HDU, and MJD-OBS is read back.
    result = _map_result(mjd=60765.9201)
    path = tmp_path / "map.fits"

    write_map(result, path)

    with fits.open(path) as hdul:
        for hdu in hdul[:3]:
            assert hdu.header["MJD-OBS"] == 60765.9201
            assert hdu.header["DATE-OBS"] == Time(60765.9201, format="mjd").isot
    _assert_same_map(read_map(path), result)


def test_write_map_without_mjd(tmp_path):
    path = tmp_path / "map.fits"

    write_map(_map_result(), path)

    header = fits.getheader(path, 0)
    assert "MJD-OBS" not in header
    assert "DATE-OBS" not in header


def test_write_map_extra_header_replaces_mjd(tmp_path):
    path = tmp_path / "map.fits"

    write_map(_map_result(mjd=60765.9201), path, extra_header={"MJD-OBS": 60000.5})

    assert fits.getheader(path, 0)["MJD-OBS"] == 60000.5


def test_map_round_trip_gain_mjd(tmp_path):
    # The date of the calibrator is written as MJD of GAIN and read back with the
    # gain.
    gain = AntennaGain(value=0.028, source=Calibrator(name="MARS"), mjd=60765.9201)
    result = _map_result().to("mJy/beam", gain=gain)
    path = tmp_path / "map.fits"

    write_map(result, path)

    assert fits.getheader(path, "GAIN")["MJD"] == 60765.9201
    assert read_map(path).gain == gain


def test_map_round_trip_mean_elevation(tmp_path):
    # MEANEL is written in every image HDU and read back.
    result = _map_result(mean_elevation=47.25)
    path = tmp_path / "map.fits"

    write_map(result, path)

    with fits.open(path) as hdul:
        for hdu in hdul[:3]:
            assert hdu.header["MEANEL"] == 47.25
    _assert_same_map(read_map(path), result)


def test_write_map_without_mean_elevation(tmp_path):
    path = tmp_path / "map.fits"

    write_map(_map_result(), path)

    assert "MEANEL" not in fits.getheader(path, 0)
    assert read_map(path).observation.mean_elevation is None


def test_map_round_trip_gain_elevation(tmp_path):
    # The elevation of the calibrator is written as MEANEL of GAIN, apart from MEANEL
    # of the map itself, and both are read back where they belong.
    gain = AntennaGain(
        value=0.028,
        source=Calibrator(name="MARS"),
        mjd=60765.9201,
        mean_elevation=35.0,
    )
    result = _map_result(mean_elevation=60.0).to("mJy/beam", gain=gain)
    path = tmp_path / "map.fits"

    write_map(result, path)

    assert fits.getheader(path, "GAIN")["MEANEL"] == 35.0
    assert fits.getheader(path, 0)["MEANEL"] == 60.0
    read = read_map(path)
    assert read.gain == gain
    assert read.observation.mean_elevation == 60.0


def test_map_round_trip_temperature_type(tmp_path):
    # The temperature scale is written as TEMPTYPE and read back.
    result = _map_result(temperature_type="brightness")
    path = tmp_path / "map.fits"

    write_map(result, path)

    assert fits.getheader(path, 0)["TEMPTYPE"] == "brightness"
    _assert_same_map(read_map(path), result)


@pytest.mark.parametrize(
    "unit, expected", [("K", "antenna"), ("mK", "antenna"), ("rad", None)]
)
def test_read_map_without_temptype(tmp_path, unit, expected):
    # A map written before TEMPTYPE existed: in a temperature it is the T_A* of the
    # calibration on the skydips, otherwise it has no temperature scale.
    path = tmp_path / "map.fits"
    write_map(_map_result(unit=unit, temperature_type=None), path)

    assert "TEMPTYPE" not in fits.getheader(path, 0)
    assert read_map(path).temperature_type == expected


def test_map_round_trip_frequency(tmp_path):
    # The frequency is written as FREQ, in GHz, and read back; a map without it has
    # no FREQ.
    path, none = tmp_path / "map.fits", tmp_path / "none.fits"
    result = _map_result(frequency=90.0)

    write_map(result, path)
    write_map(_map_result(), none)

    assert fits.getheader(path, 0)["FREQ"] == 90.0
    _assert_same_map(read_map(path), result)
    assert "FREQ" not in fits.getheader(none, 0)
    assert read_map(none).frequency is None


def test_map_with_a_band_writes_its_center(tmp_path):
    # A band is written as its center in FREQ, and the map read back has it.
    band = Bandpass(
        frequency=np.array([80.0, 90.0, 100.0]), efficiency=np.array([0.5, 1.0, 0.5])
    )
    path = tmp_path / "map.fits"

    write_map(_map_result(frequency=band), path)

    assert fits.getheader(path, 0)["FREQ"] == pytest.approx(band.center)
    assert read_map(path).frequency == pytest.approx(band.center)


def test_map_round_trip_gain_beam(tmp_path):
    # The beam of the gain is written in the header of the map as BMAJ, BMIN and BPA,
    # in degrees as in AIPS and CASA, with HALOAMP and HALOFWHM for its halo, not in
    # GAIN, and read back.
    beam = Beam(
        fwhm_major=22.6, fwhm_minor=17.4, angle=30.0, halo_height=0.15, halo_fwhm=55.0
    )
    gain = AntennaGain(value=0.028, frequency=90.0, beam=beam)
    result = _map_result().to("mJy/beam", gain=gain)
    path = tmp_path / "map.fits"

    write_map(result, path)

    header = fits.getheader(path, 0)
    assert header["BMAJ"] == pytest.approx(22.6 / 3600, rel=1e-12)
    assert header["BMIN"] == pytest.approx(17.4 / 3600, rel=1e-12)
    # 30 deg from x (West) towards y (North) is 60 deg from North towards West
    assert header["BPA"] == pytest.approx(-60.0)
    assert header["HALOAMP"] == 0.15
    assert header["HALOFWHM"] == pytest.approx(55.0 / 3600, rel=1e-12)
    assert not {"BMAJ", "BMIN", "BPA"} & set(fits.getheader(path, "GAIN"))
    read = read_map(path).gain
    assert read.model_copy(update={"beam": None}) == gain.model_copy(
        update={"beam": None}
    )
    assert read.beam.model_dump() == pytest.approx(beam.model_dump(), rel=1e-12)


def test_map_round_trip_gain_beam_without_halo(tmp_path):
    # A beam without halo writes neither HALOAMP nor HALOFWHM, and is read back with a
    # halo of height 0; a major axis along x, from East to West, has BPA -90.
    beam = Beam(fwhm_major=20.0, fwhm_minor=12.0)
    gain = AntennaGain(value=0.028, beam=beam)
    path = tmp_path / "map.fits"

    write_map(_map_result().to("mJy/beam", gain=gain), path)

    header = fits.getheader(path, 0)
    assert header["BPA"] == -90.0
    assert "HALOAMP" not in header
    assert "HALOFWHM" not in header
    read = read_map(path).gain.beam
    assert read.model_dump() == pytest.approx(beam.model_dump(), rel=1e-12)


def test_write_map_gain_without_beam(tmp_path):
    # A gain without a beam writes none of its keywords and is read back without it.
    gain = AntennaGain(value=0.028)
    path = tmp_path / "map.fits"

    write_map(_map_result().to("mJy/beam", gain=gain), path)

    header = fits.getheader(path, 0)
    assert not {"BMAJ", "BMIN", "BPA", "HALOAMP", "HALOFWHM"} & set(header)
    assert read_map(path).gain.beam is None


@pytest.mark.parametrize(
    ("angle", "bpa"),
    [(0.0, -90.0), (45.0, -45.0), (-45.0, 45.0), (89.0, -1.0), (-90.0, 0.0)],
)
def test_map_beam_position_angle(tmp_path, angle, bpa):
    # BPA goes from North towards East, the angle of the beam from x (West) towards y
    # (North): BPA is the angle minus 90 deg, between -90 and 90, and back.
    beam = Beam(fwhm_major=20.0, fwhm_minor=12.0, angle=angle)
    path = tmp_path / "map.fits"

    gain = AntennaGain(value=0.028, beam=beam)
    write_map(_map_result().to("mJy/beam", gain=gain), path)

    assert fits.getheader(path, 0)["BPA"] == pytest.approx(bpa)
    assert read_map(path).gain.beam.angle == pytest.approx(angle)


# -----------------------------------------------------------------------------
# header_table
# -----------------------------------------------------------------------------


def test_header_table_of_the_gain(tmp_path):
    # One row per keyword, in the order of the header, with the unit taken out of the
    # brackets at the start of the comment; the keywords of the structure stay out.
    path = tmp_path / "map.fits"
    write_map(_map_result().to("mJy/beam", gain=_FULL_GAIN), path)

    table = header_table(path, "GAIN")

    assert table.colnames == ["keyword", "value", "unit", "description"]
    assert list(table["keyword"]) == [
        "VALUE",
        "STATERR",
        "MODELERR",
        "FREQ",
        "MJD",
        "MEANEL",
        "SOURCE",
        "FLUX",
        "FLUXERR",
        "TB",
        "TBERR",
        "DIAMETER",
        "SPECIDX",
    ]
    value, source = table[0], table[6]
    assert (value["unit"], value["description"]) == ("K/Jy", "Antenna gain")
    assert value["value"] == "0.028"
    assert (source["value"], source["unit"]) == ("MARS", "")
    assert source["description"] == "Source the gain was measured on"


def test_header_table_of_the_map_without_its_structure(tmp_path):
    # The primary HDU, by name or by index: neither SIMPLE, BITPIX nor NAXISn.
    path = tmp_path / "map.fits"
    write_map(_map_result(), path)

    by_name, by_index = header_table(path, "SCI"), header_table(path, 0)

    keywords = set(by_name["keyword"])
    assert not {"SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTNAME"} & keywords
    assert "BUNIT" in keywords
    assert list(by_index["keyword"]) == list(by_name["keyword"])


def test_header_table_missing_extension_raises(tmp_path):
    path = tmp_path / "map.fits"
    write_map(_map_result(), path)

    with pytest.raises(KeyError, match="GAIN"):
        header_table(path, "GAIN")


def test_header_table_keeps_a_boolean_among_numbers(tmp_path):
    # A column of numbers and a boolean would turn True into 1.0: the values are text.
    path = tmp_path / "map.fits"
    calibration = {"TATM": (267.0, "[K] Atmosphere temperature"), "OPACORR": True}
    write_map(_map_result(), path, calibration=calibration)

    table = header_table(path, "CALIB")

    assert list(table["value"]) == ["267.0", "True"]


# -----------------------------------------------------------------------------
# convert_map
# -----------------------------------------------------------------------------

# a gain with a beam, which goes in SCI, and a source, which goes in GAIN
_BEAM_GAIN = AntennaGain(
    value=0.05,
    stat_error=5e-4,
    frequency=89.39,
    beam=Beam(fwhm_major=14.2, fwhm_minor=12.1, angle=4.8),
    source=Calibrator(name="URANUS"),
)


def _write_run_map(path):
    """A map in K as `tolomeo map` writes it: CALIB, the run in MAPMAKING, CONFIG."""
    result = _map_result(frequency=89.39)
    write_map(
        result,
        path,
        extra_header={"TELESCOP": "SRT"},
        calibration={"TATM": (263.7, "[K] Atmosphere temperature")},
        mapmaking={"NPERSEG": 32768},
        config="noise:\n  nperseg: auto\n",
    )
    return result


def test_convert_map_keeps_the_rest_of_the_file(tmp_path):
    # K to mJy/beam with a gain of 0.05 K/Jy multiplies the image by 2e4 and divides
    # the weights by its square; GAIN comes after WEIGHTS, the beam goes in SCI and
    # TEMPTYPE leaves it, and everything else of the file stays.
    path, output = tmp_path / "map.fits", tmp_path / "jy.fits"
    result = _write_run_map(path)

    converted = convert_map(path, output, "mJy/beam", gain=_BEAM_GAIN)

    with fits.open(output) as hdul:
        names = [hdu.name for hdu in hdul]
        assert names == [
            "SCI",
            "HITS",
            "WEIGHTS",
            "GAIN",
            "CALIB",
            "MAPMAKING",
            "CONFIG",
        ]
        np.testing.assert_allclose(hdul["SCI"].data, 2e4 * result.image, rtol=1e-12)
        np.testing.assert_allclose(
            hdul["WEIGHTS"].data, result.weights / 2e4**2, rtol=1e-12
        )
        np.testing.assert_array_equal(hdul["HITS"].data, result.hits)
        sci = hdul["SCI"].header
        assert sci["BUNIT"] == "mJy beam-1"
        assert "TEMPTYPE" not in sci
        assert sci["BMAJ"] == pytest.approx(14.2 / 3600, rel=1e-12)
        assert sci["TELESCOP"] == "SRT"
        assert hdul["GAIN"].header["VALUE"] == 0.05
        assert hdul["CALIB"].header["TATM"] == 263.7
        assert hdul["MAPMAKING"].header["NPERSEG"] == 32768
        assert list(hdul["CONFIG"].data["LINE"]) == ["noise:", "  nperseg: auto"]
    read = read_map(output)
    assert converted.unit == read.unit == "mJy beam-1"
    assert read.gain.value == 0.05
    assert read.gain.source.name == "URANUS"


def test_convert_map_without_a_gain(tmp_path):
    # K to mK needs no gain, and no GAIN is written.
    path, output = tmp_path / "map.fits", tmp_path / "mk.fits"
    result = _write_run_map(path)

    convert_map(path, output, "mK")

    with fits.open(output) as hdul:
        assert "GAIN" not in hdul
        assert hdul["SCI"].header["BUNIT"] == "mK"
        assert hdul["SCI"].header["TEMPTYPE"] == "antenna"
        np.testing.assert_allclose(hdul["SCI"].data, 1e3 * result.image, rtol=1e-12)


def test_convert_map_converts_the_error(tmp_path):
    # The data and the unit of ERROR change with those of SCI, and GAIN goes after it.
    path, output = tmp_path / "map.fits", tmp_path / "jy.fits"
    result = _map_result(error=True)
    write_map(result, path)

    convert_map(path, output, "mJy/beam", gain=_BEAM_GAIN)

    with fits.open(output) as hdul:
        assert [hdu.name for hdu in hdul][:5] == [
            "SCI",
            "HITS",
            "WEIGHTS",
            "ERROR",
            "GAIN",
        ]
        np.testing.assert_allclose(hdul["ERROR"].data, 2e4 * result.error, rtol=1e-12)
        assert hdul["ERROR"].header["BUNIT"] == "mJy beam-1"
        assert "TEMPTYPE" not in hdul["ERROR"].header
        assert hdul["ERROR"].header["NSIMS"] == 30  # not changed by the conversion
        assert hdul["ERROR"].header["NFAILED"] == 2


def test_convert_map_replaces_the_gain(tmp_path):
    # A map in mJy/beam has GAIN already: in Jy/beam it keeps one, in its place.
    path, output = tmp_path / "map.fits", tmp_path / "jy.fits"
    write_map(_map_result().to("mJy/beam", gain=_BEAM_GAIN), path)

    convert_map(path, output, "Jy/beam")

    with fits.open(path) as before, fits.open(output) as after:
        assert [hdu.name for hdu in after] == [hdu.name for hdu in before]
        np.testing.assert_allclose(
            after["SCI"].data, before["SCI"].data / 1e3, rtol=1e-12
        )
        assert after["GAIN"].header["VALUE"] == 0.05


def test_convert_map_to_itself_raises(tmp_path):
    path = tmp_path / "map.fits"
    _write_run_map(path)

    with pytest.raises(ValueError, match="another file"):
        convert_map(path, path, "mK", if_exists="overwrite")


def test_convert_map_leaves_the_map_and_an_existing_output(tmp_path):
    path, output = tmp_path / "map.fits", tmp_path / "mk.fits"
    _write_run_map(path)
    before = path.read_bytes()
    output.write_bytes(b"old")

    with pytest.raises(FileExistsError):
        convert_map(path, output, "mK")
    convert_map(path, tmp_path / "other.fits", "mK")

    assert path.read_bytes() == before
    assert output.read_bytes() == b"old"


def test_convert_map_without_the_gain_it_needs_raises(tmp_path):
    path = tmp_path / "map.fits"
    _write_run_map(path)

    with pytest.raises(ValueError, match="gain"):
        convert_map(path, tmp_path / "jy.fits", "mJy/beam")
