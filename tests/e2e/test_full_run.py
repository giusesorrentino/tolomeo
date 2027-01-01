# End-to-end tests for the command line.
#
# These tests simulate a realistic use case: synthetic MISTRAL files (subscans,
# beammap and skydips) and a YAML configuration are written to a folder, the command
# `tolomeo` is run on them, and the test verifies that the FITS map is written, with
# the sky in kelvin and the keywords of the run, and the image if it is asked for.

import shutil

import numpy as np
import pytest
from astropy.io import fits

from tests.common import (
    DEC0,
    DETECTOR_IDS,
    N_DET,
    RA0,
    make_scan,
    pixelized_source,
    with_signal,
    write_map_yaml,
    write_scan_dir,
    write_skydip,
)
from tolomeo._cli import main
from tolomeo.map import MapGeometry

AMPLITUDE = 5.0  # K
RESPONSIVITY = -2.0  # raw units per kelvin
T_ATM, TAU_ATM = 267.0, 0.16
GEOMETRY = MapGeometry(nx=36, ny=30, pixel_size=10.0, center=(RA0, DEC0))

MAP_YAML = f"""\
scan:
  tods:
    - path: tod
  beammap: beammap.dat
geometry:
  nx: {GEOMETRY.nx}
  ny: {GEOMETRY.ny}
  pixel_size: {GEOMETRY.pixel_size} arcsec
  center: [{np.rad2deg(RA0)}, {np.rad2deg(DEC0)}]
calibration:
  skydip: cal
  T_atm: {T_ATM}
  tau_atm: {TAU_ATM}
  correct_opacity: false
filtering:
  mask:
    type: radius
    radius: 1.0
  steps:
    - type: baseline
    - type: common_mode
noise:
  nperseg: 128
  leave_one_out: false  # a single scan
  mask:  # the one of filtering is not used by the noise
    type: radius
    radius: 1.0
mapmaking:
  workers: 1
output:
  path: out/map.fits
  header:
    OBJECT: synthetic
"""


def _write_observation(folder, text):
    """
    Write the subscans of a raster over a pixelized source, in raw units, the
    skydips and the YAML ``text``; return the sky in kelvin and the YAML path.
    """
    scan = make_scan(noise_rms=0.05)
    sky, signal = pixelized_source(scan, GEOMETRY, AMPLITUDE)
    scan = with_signal(scan, RESPONSIVITY * (signal + scan.tod.signal))

    _write_cal_dir(folder)
    return sky, write_map_yaml(folder, text, scan)


def _write_cal_dir(folder):
    """Write a skydip of detectors with the same responsivity in ``folder/cal``."""
    cal_dir = folder / "cal"
    cal_dir.mkdir(parents=True)
    el = np.linspace(np.deg2rad(20), np.deg2rad(80), 200)
    t_sky = T_ATM * (1 - np.exp(-TAU_ATM / np.sin(el)))
    skydip = 3.0 + RESPONSIVITY * t_sky[:, None] * np.ones(len(DETECTOR_IDS))
    write_skydip(cal_dir / "skydip.fits", el, skydip, DETECTOR_IDS)


def test_full_run(tmp_path):
    # Verify that the command makes the map of the sky, in kelvin, and writes it with
    # the keywords of the run and the YAML file.
    sky, config = _write_observation(tmp_path, MAP_YAML)

    code = main(["map", str(config)])

    assert code == 0
    with fits.open(tmp_path / "out" / "map.fits") as hdul:
        names = [hdu.name for hdu in hdul]
        assert names == ["SCI", "HITS", "WEIGHTS", "CALIB", "MAPMAKING", "CONFIG"]

        mapmaking = hdul["MAPMAKING"].header
        assert mapmaking["CONVERGD"]
        assert mapmaking["SOLVER"] == "cg"  # the default
        assert mapmaking["NPERSEG"] == 128
        assert mapmaking["GLSTOL"] == 1e-3
        assert mapmaking["NDET"] == len(DETECTOR_IDS)

        header = hdul["SCI"].header
        assert header["BUNIT"] == "K"
        assert header["OBJECT"] == "synthetic"
        assert header["TELESCOP"] == "SRT"
        assert list(hdul["CONFIG"].data["LINE"]) == MAP_YAML.splitlines()

        image, hits = hdul["SCI"].data, hdul["HITS"].data
        observed = hits >= 5
        assert np.abs(image[observed] - sky[observed]).max() < 0.02 * AMPLITUDE


def _write_crossed_scans(folder, text):
    """
    As ``_write_observation``, with two scans, ``folder/tod`` along RA and
    ``folder/dec/tod`` along Dec, and with what the destriper removes: an atmosphere that
    changes by about 1 K in a subscan, and an offset per subscan and detector.
    """
    rng = np.random.default_rng(5)
    scans = []
    for k in range(2):
        scan = make_scan(noise_rms=0.02, n_subscans=12, seed=k)
        coords = scan.pointing
        if k == 1:  # turned by 90 degrees around the centre, after the first
            ra = RA0 + (coords.dec - DEC0) / np.cos(DEC0)
            dec = DEC0 + (coords.ra - RA0) * np.cos(DEC0)
            coords = coords.model_copy(update={"ra": ra, "dec": dec})
            scan.tod.time[:] += 1 / 24
        scan = scan.model_copy(update={"pointing": coords})

        sky, signal = pixelized_source(scan, GEOMETRY, AMPLITUDE)
        atmosphere = np.cumsum(rng.normal(0.0, 0.06, scan.tod.n_samples))[:, None]
        segments = scan.tod.segments
        offsets = rng.normal(0.0, 3.0, (len(segments) - 1, N_DET))
        offsets = np.repeat(offsets, np.diff(segments), axis=0)
        signal += atmosphere + offsets + scan.tod.signal
        scans.append(with_signal(scan, RESPONSIVITY * signal))

    _write_cal_dir(folder)
    write_scan_dir(folder / "dec", scans[1])
    return sky, write_map_yaml(folder, text, scans[0])


@pytest.mark.parametrize("method", ["binned", "gls"])
def test_full_run_with_the_destriper(tmp_path, method):
    # Verify that the sky comes back, in kelvin, with an atmosphere and offsets much
    # larger than the noise, and that the FITS file says how the map was made.
    text = MAP_YAML.split("filtering:\n")[0].replace(
        "    - path: tod\n", "    - path: tod\n    - path: dec/tod\n"
    )
    text += "destriper:\n  mask:\n    type: radius\n    radius: 0.9\n"
    text += "output:\n  path: out/map.fits\n"
    text += f"mapmaking:\n  method: {method}\n  workers: 1\n"
    if method == "gls":
        text += "  tol: 1.0e-5\npatch:\n  where: both\nnoise:\n  nperseg: 128\n"
    sky, config = _write_crossed_scans(tmp_path, text)

    code = main(["map", str(config)])

    assert code == 0
    with fits.open(tmp_path / "out" / "map.fits") as hdul:
        header = hdul["MAPMAKING"].header
        assert header["SOLVER"] == {"binned": "binned", "gls": "cg"}[method]
        assert header["DESTRIPE"]
        assert header["DSMODES"] == 1
        assert header["DSCONV"]
        assert hdul["SCI"].header["BUNIT"] == "K"

        image, hits = hdul["SCI"].data, hdul["HITS"].data
        observed = hits >= 5
        assert np.abs(image[observed] - sky[observed]).max() < 0.02 * AMPLITUDE


@pytest.mark.skipif(shutil.which("latex") is None, reason="the plot style needs LaTeX")
def test_full_run_with_plot(tmp_path):
    # Verify that the image of the map is written when `output.plot` is set.
    text = MAP_YAML.replace(
        "  path: out/map.fits\n", "  path: out/map.fits\n  plot: out/map.png\n"
    )
    _, config = _write_observation(tmp_path, text)

    code = main(["map", str(config)])

    assert code == 0
    assert (tmp_path / "out" / "map.png").stat().st_size > 0
