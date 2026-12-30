from itertools import pairwise

import numpy as np
from astropy.io import fits

from tolomeo.calibration import Beam
from tolomeo.calibration._gain import _model_map
from tolomeo.coordinates import Pointing
from tolomeo.coordinates._transforms import radec2latlon
from tolomeo.io import write_map
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import MapResult, Observation, SolverInfo
from tolomeo.mapmaking._pointing import _pointing_matrix
from tolomeo.scan import Scan, TimeOrderedData

# --- BASE GLOBAL CONSTANTS ---
ARCSEC = np.deg2rad(1 / 3600)  # one arcsec in radians
ARCMIN = 60 * ARCSEC

SAMPLE_RATE = 244.0  # Hz
MJD_START = 60600.0  # modified Julian date of the first sample

# centre of the synthetic field (radians), near 3C84
RA0 = np.deg2rad(52.0)
DEC0 = np.deg2rad(41.5)
SOURCE_NAME = "FAKE"  # the SOURCE keyword of the headers

# detectors: beammap ids and offsets from the boresight (radians)
DETECTOR_IDS = [3, 7, 12, 20]
OFFSETS_LON = np.array([-20.0, 10.0, 0.0, 25.0]) * ARCSEC
OFFSETS_LAT = np.array([15.0, -10.0, 0.0, 5.0]) * ARCSEC

# raster: subscans along RA, one row of Dec after the other
N_SUBSCANS = 8
SUBSCAN_LEN = 256
SCAN_HALF_WIDTH = 90 * ARCSEC  # half length of a subscan on the sky
ROW_STEP = 15 * ARCSEC  # distance in Dec between two subscans

# default map grid of the tests
PIXEL_SIZE = 10.0  # arcsec

N_DET = len(DETECTOR_IDS)


def raster(n_subscans=N_SUBSCANS, subscan_len=SUBSCAN_LEN, gap=0.0):
    """
    Boresight of a raster around (RA0, DEC0), and the time of every sample.

    Return ``ra``, ``dec`` (radians), ``time`` (MJD) and ``segments``. The subscans go
    back and forth along RA, one Dec row each; ``gap`` seconds of nothing separate two
    subscans in time.
    """
    n_samples = n_subscans * subscan_len
    along = np.linspace(-SCAN_HALF_WIDTH, SCAN_HALF_WIDTH, subscan_len)

    ra = np.empty(n_samples)
    dec = np.empty(n_samples)
    seconds = np.empty(n_samples)

    for k in range(n_subscans):
        rows = slice(k * subscan_len, (k + 1) * subscan_len)
        sweep = along if k % 2 == 0 else along[::-1]
        ra[rows] = RA0 + sweep / np.cos(DEC0)
        dec[rows] = DEC0 + (k - (n_subscans - 1) / 2) * ROW_STEP
        seconds[rows] = (np.arange(subscan_len) + k * subscan_len) / SAMPLE_RATE
        seconds[rows] += k * gap

    segments = np.arange(n_subscans + 1, dtype=np.int64) * subscan_len
    return ra, dec, MJD_START + seconds / 86400, segments


def gaussian_source(scan, amplitude, fwhm=30 * ARCSEC, center=(RA0, DEC0)):
    """Signal of a Gaussian source seen by every detector, ``(n_samples, n_det)``."""
    coords = scan.pointing
    lat, lon = radec2latlon(
        coords.ra,
        coords.dec,
        center[0],
        center[1],
        "sin",
        coords.par_angle,
        scan.offsets["lon"],
        scan.offsets["lat"],
        frame="radec",
    )
    sigma = fwhm / np.sqrt(8 * np.log(2))
    return (amplitude * np.exp(-(lat**2 + lon**2) / (2 * sigma**2))).T


def pixelized_source(scan, geometry, amplitude, fwhm=30 * ARCSEC):
    """
    Gaussian source at the centre of ``geometry``, sampled at the centres of its pixels.

    Return the sky ``(ny, nx)`` and the signal it gives to every detector of ``scan``,
    ``(n_samples, n_det)``: the value of the pixel the sample falls in, 0 outside the
    map. A sky constant inside every pixel has no pixelization error, so a map made
    from this signal must give the sky back.
    """
    pixel_size = geometry.pixel_size * ARCSEC
    y, x = np.mgrid[: geometry.ny, : geometry.nx]
    r2 = ((x - geometry.nx / 2 + 0.5) ** 2 + (y - geometry.ny / 2 + 0.5) ** 2) * (
        pixel_size**2
    )
    sigma = fwhm / np.sqrt(8 * np.log(2))
    sky = amplitude * np.exp(-r2 / (2 * sigma**2))

    pixels, valid = _pointing_matrix(scan.pointing, scan.offsets, geometry)
    return sky, np.where(valid, sky.ravel()[pixels], 0.0)


def round_beam(area):
    """
    A round beam without halo whose solid angle is ``area``, in square arcsec: the
    FWHM of :math:`\\Omega = \\pi\\,\\mathrm{FWHM}^2 / (4 \\ln 2)`.
    """
    fwhm = np.sqrt(4 * np.log(2) * area / np.pi)
    return Beam(fwhm_major=fwhm, fwhm_minor=fwhm)


def make_scan(
    *,
    n_subscans=N_SUBSCANS,
    subscan_len=SUBSCAN_LEN,
    n_det=N_DET,
    noise_rms=1.0,
    par_angle=0.0,
    gap=0.0,
    seed=0,
):
    """
    Synthetic ``Scan``: a raster with white noise of rms ``noise_rms`` in every
    detector.

    All the samples are good. ``par_angle`` (radians) is the same at every sample.
    """
    rng = np.random.default_rng(seed)
    ra, dec, time, segments = raster(n_subscans, subscan_len, gap)
    n_samples = ra.size

    coords = Pointing(
        ra=ra,
        dec=dec,
        par_angle=np.full(n_samples, par_angle),
        az=np.linspace(1.0, 1.1, n_samples),
        el=np.full(n_samples, 0.8),
        source_ra=np.full(n_samples, RA0),
        source_dec=np.full(n_samples, DEC0),
        source_name=SOURCE_NAME,
    )
    tod = TimeOrderedData(
        signal=noise_rms * rng.standard_normal((n_samples, n_det)),
        time=time,
        flags=np.ones(n_samples, dtype=bool),
        segments=segments,
    )
    return Scan(
        tod=tod,
        pointing=coords,
        offsets={"lon": OFFSETS_LON[:n_det].copy(), "lat": OFFSETS_LAT[:n_det].copy()},
        channel_ids=DETECTOR_IDS[:n_det],
    )


def make_two_passes(**kwargs):
    """
    Two passes of the raster of ``make_scan`` over the same field, one after the
    other, as two scans read together: the second starts when the first ends.

    ``kwargs`` go to both ``make_scan``; the noise of the second pass has another
    seed, so the two are independent.
    """
    first = make_scan(**kwargs)
    second = make_scan(**(kwargs | {"seed": kwargs.get("seed", 0) + 1}))
    n_first = first.tod.signal.shape[0]
    shift = n_first / SAMPLE_RATE / 86400  # days

    def join(a, b):
        return np.concatenate([a, b])

    tod = first.tod.model_copy(
        update={
            "signal": join(first.tod.signal, second.tod.signal),
            "time": join(first.tod.time, second.tod.time + shift),
            "flags": join(first.tod.flags, second.tod.flags),
            "segments": join(first.tod.segments, second.tod.segments[1:] + n_first),
            "chunks": join(first.tod.chunks, second.tod.chunks[1:] + n_first),
        }
    )
    names = ["ra", "dec", "par_angle", "az", "el", "source_ra", "source_dec"]
    first_coords, second_coords = first.pointing, second.pointing
    coords = first_coords.model_copy(
        update={
            name: join(getattr(first_coords, name), getattr(second_coords, name))
            for name in names
        }
    )
    return first.model_copy(update={"tod": tod, "pointing": coords})


def with_signal(scan, signal):
    """Copy of ``scan`` with ``signal`` instead of its TOD."""
    return scan.model_copy(
        update={"tod": scan.tod.model_copy(update={"signal": np.asarray(signal)})}
    )


# -----------------------------------------------------------------------------
# MISTRAL FITS files
# -----------------------------------------------------------------------------


def _angle_column(name, values, unit="rad"):
    return fits.Column(name=name, format="D", unit=unit, array=values)


def write_subscan(path, scan, start, stop, angle_unit="rad"):
    """Write the samples ``start .. stop`` of ``scan`` as a MISTRAL FITS subscan."""
    coords = scan.pointing
    rows = slice(start, stop)

    data_table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="time", format="D", array=scan.tod.time[rows]),
            fits.Column(
                name="flag_track",
                format="I",
                array=scan.tod.flags[rows].astype(np.int16),
            ),
            _angle_column("raj2000", coords.ra[rows], angle_unit),
            _angle_column("decj2000", coords.dec[rows], angle_unit),
            _angle_column("par_angle", coords.par_angle[rows], angle_unit),
            _angle_column("az", coords.az[rows], angle_unit),
            _angle_column("el", coords.el[rows], angle_unit),
        ],
        name="DATA TABLE",
    )
    ph_table = fits.BinTableHDU.from_columns(
        [
            fits.Column(
                name=f"chp_{det:03d}", format="D", array=scan.tod.signal[rows, j]
            )
            for j, det in enumerate(scan.channel_ids)
        ],
        name="PH TABLE",
    )
    # the position of the source goes in the primary header, as MISTRAL writes it
    primary = fits.PrimaryHDU()
    if coords.source_ra is not None:
        primary.header["HIERARCH RightAscension"] = float(coords.source_ra[start])
        primary.header["HIERARCH Declination"] = float(coords.source_dec[start])
    if coords.source_name is not None:
        primary.header["SOURCE"] = coords.source_name
    fits.HDUList([primary, data_table, ph_table]).writeto(path)


def write_beammap(path, ids, lon, lat, flags=None):
    """Write a beammap: id, lon and lat offsets in degrees, two unused columns, flag."""
    flags = np.zeros(len(ids)) if flags is None else np.asarray(flags)
    rows = np.column_stack(
        [
            ids,
            np.rad2deg(lon),
            np.rad2deg(lat),
            np.ones(len(ids)),
            np.ones(len(ids)),
            flags,
        ]
    )
    np.savetxt(path, rows, header="id lon(deg) lat(deg) tcal1 tcal2 flag")


def write_scan_dir(folder, scan):
    """
    Write ``scan`` as MISTRAL files: one FITS file per subscan in ``folder/tod`` and a
    beammap ``folder/beammap.dat``. Return the two paths.
    """
    tod_dir = folder / "tod"
    tod_dir.mkdir(parents=True)

    for k, (start, stop) in enumerate(pairwise(scan.tod.segments)):
        write_subscan(tod_dir / f"subscan_{k:03d}.fits", scan, start, stop)

    beammap = folder / "beammap.dat"
    write_beammap(beammap, scan.channel_ids, scan.offsets["lon"], scan.offsets["lat"])
    return tod_dir, beammap


def write_skydip(path, el, signal, channel_ids, flags=None):
    """Write a skydip FITS file: elevation (radians) and one column per detector."""
    flags = np.ones(el.size, dtype=np.int16) if flags is None else flags
    data_table = fits.BinTableHDU.from_columns(
        [
            _angle_column("el", el),
            fits.Column(name="flag_track", format="I", array=flags),
        ],
        name="DATA TABLE",
    )
    ph_table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name=f"chp_{det:03d}", format="D", array=signal[:, j])
            for j, det in enumerate(channel_ids)
        ],
        name="PH TABLE",
    )
    fits.HDUList([fits.PrimaryHDU(), data_table, ph_table]).writeto(path)


# -----------------------------------------------------------------------------
# YAML of the command line
# -----------------------------------------------------------------------------

# smallest working configuration of `tolomeo`, for the files written by `write_map_yaml`.
# On the short scans of make_scan() the CG does not get much below a residual of 1e-2,
# so the tolerance is loose: these tests check the command line, not the solution
MAP_YAML = """\
scan:
  tods: tod
  beammap: beammap.dat
noise:
  nperseg: 128
  leave_one_out: false  # a single scan
mapmaking:
  tol: 5.0e-2
output:
  path: out/map.fits
"""


def write_map_yaml(folder, text=MAP_YAML, scan=None):
    """
    Write ``scan`` as MISTRAL files in ``folder`` (see :func:`write_scan_dir`) and
    ``text`` as ``folder/map.yaml``; return the path of the YAML file.

    ``scan`` defaults to ``make_scan()``. The paths in ``text`` are relative to
    ``folder``, as the command line reads them.
    """
    write_scan_dir(folder, make_scan() if scan is None else scan)
    path = folder / "map.yaml"
    path.write_text(text)
    return path


def model_params(
    amplitude,
    x0=0.0,
    y0=0.0,
    fwhm_x=12.0,
    fwhm_y=12.0,
    phi=0.0,
    offset=0.0,
    eta=0.0,
    rho=3.0,
):
    """Parameters of _model_map by name: a round beam of 12 arcsec without halo."""
    return [amplitude, x0, y0, fwhm_x, fwhm_y, phi, offset, eta, rho]


def fourier_grid(n, pixel):
    """Frequencies of an n x n grid of pixels of side ``pixel``, as _model_map wants."""
    freqs = np.fft.fftfreq(n, d=pixel)
    return np.meshgrid(freqs, freqs)


def square_geometry(n, pixel):
    """A geometry of ``n`` x ``n`` pixels of side ``pixel`` arcsec, centred at 0."""
    return MapGeometry(nx=n, ny=n, pixel_size=pixel, center=(0.0, 0.0))


def binned_map(image, pixel, noise):
    """A binned map of ``image``, 100 samples of rms ``10 * noise`` in every pixel."""
    hits = np.full(image.shape, 100, dtype=np.int64)
    return MapResult(
        image=image,
        hits=hits,
        geometry=square_geometry(image.shape[0], pixel),
        solver=SolverInfo(name="binned", n_iter=0, residual=0.0),
        error=np.full(image.shape, noise),
    )


def synthetic_map(params, diameter, pixel=2.0, n=64, noise=0.005, seed=1):
    """A map of _model_map with white noise of rms ``noise``."""
    kx, ky = fourier_grid(n, pixel)
    rng = np.random.default_rng(seed)
    return _model_map(params, kx, ky, diameter, pixel) + noise * rng.standard_normal(
        (n, n)
    )


def write_calibrator_map(
    path,
    amplitude,
    diameter,
    mjd=60600.9,
    calibration=None,
    pixel=2.0,
    n=64,
    noise=0.005,
    mean_elevation=45.0,
):
    """
    Write the FITS map, in K, of a calibrator: a disc of ``diameter`` arcsec and
    amplitude ``amplitude`` (before the beam) at the centre, in a round beam of 12
    arcsec without halo, sampled on ``n`` x ``n`` pixels of ``pixel`` arcsec, with
    white noise of rms ``noise``, observed at ``mjd`` and at the mean elevation
    ``mean_elevation`` (degrees). ``calibration`` holds the keywords of its
    ``"CALIB"`` extension, as the ones of ``tolomeo map``.
    """
    freqs = np.fft.fftfreq(n, d=pixel)
    kx, ky = np.meshgrid(freqs, freqs)
    params = [amplitude, 0.0, 0.0, 12.0, 12.0, 0.0, 0.0, 0.0, 3.0]
    rng = np.random.default_rng(1)
    image = _model_map(params, kx, ky, diameter, pixel)
    image = image + noise * rng.standard_normal((n, n))
    result = MapResult(
        image=image,
        hits=np.full((n, n), 100, dtype=np.int64),
        geometry=MapGeometry(nx=n, ny=n, pixel_size=pixel, center=(0.0, 0.0)),
        solver=SolverInfo(name="cg", n_iter=1, residual=0.0),
        weights=np.full((n, n), noise**-2),
        unit="K",
        observation=Observation(mjd=mjd, mean_elevation=mean_elevation),
    )
    write_map(result, path, calibration=calibration)
    return path
