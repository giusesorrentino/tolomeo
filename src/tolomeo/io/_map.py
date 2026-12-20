"""Write a map to FITS, and read it back."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation
from astropy.io import fits
from astropy.time import Time

from .._lib.messages import _warn
from .._lib.units import _ARCSEC_PER_DEG, _is_temperature
from .._typing import IfExists
from ..calibration._gain import AntennaGain, Beam, Calibrator
from ..coordinates._ephemeris import _SRT_LOCATION
from ..instrument._bandpass import _as_frequency
from ..map import MapGeometry, MapResult
from ._output import output_path

__all__ = ["check_fits_suffix", "read_map", "write_map"]

_SUFFIXES = (".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fts.gz")


def check_fits_suffix(path: Path) -> None:
    """Raise ``ValueError`` if ``path`` does not end with a FITS suffix (``_SUFFIXES``)."""
    if not path.name.lower().endswith(_SUFFIXES):
        raise ValueError(f"`path` must end with one of {_SUFFIXES}, got {path.name!r}.")


def write_map(
    result: MapResult,
    path: str | Path,
    *,
    extra_header: dict | None = None,
    config: str | None = None,
    location: EarthLocation | None = _SRT_LOCATION,
    if_exists: IfExists = "error",
) -> None:
    """
    Write a map, its hit count and its weights to a FITS file.

    * Primary HDU (``EXTNAME = "SCI"``): ``result.image`` with the WCS of
      ``result.geometry`` and the keywords ``OBJECT`` (``result.source_name``, if
      known), ``MJD-OBS`` and ``DATE-OBS`` (``result.mjd`` and the same time as UTC,
      if known), ``MEANEL`` (``result.mean_elevation``, if known), these four also in
      the other image HDUs, ``BUNIT`` (if ``result.unit`` is known), ``TEMPTYPE``
      (``result.temperature_type``, if known), ``FREQ`` (``result.frequency``, in
      GHz, if known: the center of a band, which is not written, see the
      ``CONFIG`` HDU for where it comes from), ``GAIN``,
      ``GAINSTAT``, ``GAINMODL``, ``GAINCAL``, ``GAINMJD`` and ``GAINEL``
      (``result.gain``: value, statistical error and error from the calibrator model
      in ``K/Jy``, calibrator, MJD and mean elevation of its observation; each only
      if known), ``NITER``, ``RESID``,
      ``CONVERGD``, ``SOLVER``, ``TOLOMEO`` (version of the package), those of
      ``extra_header``, and ``FRAME``, ``OBSRA``, ``OBSDEC`` and
      ``PROJ`` (frame, centre in degrees and projection of the geometry, which
      :func:`read_map` needs for an ``"azel"`` map, whose WCS has neither the centre
      nor the projection), and for an ``"azel"`` map ``OBSGEO-X``, ``OBSGEO-Y`` and
      ``OBSGEO-Z`` (``location``).
    * ``"HITS"``: ``result.hits``, with the WCS and ``BUNIT = "count"``.
    * ``"WEIGHTS"``: ``result.weights``, with the WCS; only if they are not None.
    * ``"CONFIG"``: a table with one column, ``LINE``, that holds the lines of
      ``config``; only if it is given.

    Parameters
    ----------
    result : :class:`~tolomeo.map.MapResult`
        The map: ``image`` and ``hits`` of shape ``(ny, nx)``.
    path : str or :class:`~pathlib.Path`
        Output file; it must end with a FITS suffix (``.fits``, ``.fit``, ``.fts``,
        optionally ``.gz``).
    extra_header : dict, optional
        More header keywords, added to the image HDUs (``SCI``, ``HITS`` and
        ``WEIGHTS``) after ``OBJECT``: ``{"OBJECT": "Jupiter"}`` replaces the name of
        the source.
    config : str, optional
        Text that says how the map was made, for example the YAML file of the run. It
        is stored line by line, so that the FITS file is enough to know it. Characters
        that are not ASCII are written as escape sequences (``\\xe8``).
    location : :class:`~astropy.coordinates.EarthLocation`, optional
        Position of the telescope, written for an ``"azel"`` map as ``OBSGEO-X``,
        ``OBSGEO-Y`` and ``OBSGEO-Z``, geocentric (ITRS) in metres: horizontal
        coordinates depend on where they are measured. Not written for a ``"radec"``
        map. None writes nothing. Defaults to the Sardinia Radio Telescope, the
        position that the ephemerides of tolomeo use (``_SRT_LOCATION`` of
        ``coordinates/_ephemeris.py``).
    if_exists : {"error", "overwrite", "number", "timestamp"}
        What to do if ``path`` exists (see :func:`output_path`): raise
        :class:`FileExistsError`, replace it, or write next to it with ``_001``,
        ``_002``, ... or with the UTC time ``_YYYYmmdd-HHMMSS`` before the extension. Defaults to
        ``"error"``.

    Raises
    ------
    FileExistsError
        If ``path`` exists and ``if_exists`` is ``"error"``.
    ValueError
        If ``path`` does not end with a FITS suffix.

    Warns
    -----
    RuntimeWarning
        If ``location`` is None for an ``"azel"`` map, which then does not say where
        it was measured.
    """
    path = output_path(Path(path), if_exists)
    check_fits_suffix(path)

    geometry = result.geometry

    # header shared by the image HDUs: the WCS, the source, the time and the keywords
    # of the caller, which can replace OBJECT, MJD-OBS and DATE-OBS
    base = geometry.to_wcs().to_header()
    if result.source_name is not None:
        base["OBJECT"] = (result.source_name, "Observed source")
    if result.mjd is not None:
        mjd = result.mjd
        base["MJD-OBS"] = (mjd, "MJD of the first sample")
        base["DATE-OBS"] = (Time(mjd, format="mjd").isot, "UTC of the first sample")
    if result.mean_elevation is not None:
        base["MEANEL"] = (
            result.mean_elevation,
            "[deg] mean elevation of the boresight",
        )
    base.update(extra_header or {})

    # what read_map needs to rebuild the geometry: the WCS of an azel map has neither
    # the centre nor the projection
    base["FRAME"] = (geometry.frame, "Frame of the map: radec or azel")
    base["OBSRA"] = (np.rad2deg(geometry.center[0]), "[deg] RA of the map centre")
    base["OBSDEC"] = (np.rad2deg(geometry.center[1]), "[deg] Dec of the map centre")
    base["PROJ"] = (geometry.projection, "Projection of the map")

    if geometry.frame == "azel":
        if location is None:
            _warn(
                f"No `location` for the azel map {path.name}: OBSGEO-X/Y/Z are not "
                "written, so the map does not say where it was measured.",
                RuntimeWarning,
            )
        else:
            base["OBSGEO-X"] = (
                location.x.to_value(u.m),
                "[m] Observatory geocentric X (ITRS)",
            )
            base["OBSGEO-Y"] = (
                location.y.to_value(u.m),
                "[m] Observatory geocentric Y (ITRS)",
            )
            base["OBSGEO-Z"] = (
                location.z.to_value(u.m),
                "[m] Observatory geocentric Z (ITRS)",
            )

    try:
        base["TOLOMEO"] = (version("tolomeo"), "Version of tolomeo")
    except PackageNotFoundError:
        pass

    # the keywords of the solver describe the map, not the hits or the weights
    hdr = base.copy()
    if result.unit is not None:
        hdr["BUNIT"] = (result.unit, "Unit of the map")
    if result.temperature_type is not None:
        hdr["TEMPTYPE"] = (result.temperature_type, "Temperature scale of BUNIT")
    if result.frequency is not None:
        hdr["FREQ"] = (
            _as_frequency(result.frequency),
            "[GHz] Frequency of the observation",
        )
    gain = result.gain
    if gain is not None:
        hdr["GAIN"] = (gain.value, "[K/Jy] Gain of the conversion to/from Jy/beam")
        if gain.stat_error is not None:
            hdr["GAINSTAT"] = (gain.stat_error, "[K/Jy] Statistical error of GAIN")
        if gain.model_error is not None:
            hdr["GAINMODL"] = (
                gain.model_error,
                "[K/Jy] Error of GAIN from the calibrator model",
            )
        if gain.source is not None and gain.source.name is not None:
            hdr["GAINCAL"] = (gain.source.name, "Source GAIN was measured on")
        if gain.mjd is not None:
            hdr["GAINMJD"] = (gain.mjd, "MJD of the calibrator of GAIN")
        if gain.mean_elevation is not None:
            hdr["GAINEL"] = (
                gain.mean_elevation,
                "[deg] mean elevation of the calibrator",
            )
        if gain.beam is not None:
            hdr["BMAJ"] = (
                gain.beam.fwhm_major / _ARCSEC_PER_DEG,
                "[deg] FWHM of the core of the beam, major axis",
            )
            hdr["BMIN"] = (
                gain.beam.fwhm_minor / _ARCSEC_PER_DEG,
                "[deg] FWHM of the core of the beam, minor axis",
            )
            hdr["BPA"] = (
                gain.beam.angle % 180 - 90,
                "[deg] major axis of the core, from N to E",
            )
            if gain.beam.halo_height > 0:
                hdr["HALOAMP"] = (
                    gain.beam.halo_height,
                    "height of the halo over the peak of the beam",
                )
                hdr["HALOFWHM"] = (
                    gain.beam.halo_fwhm / _ARCSEC_PER_DEG,
                    "[deg] FWHM of the halo of the beam",
                )
    hdr["NITER"] = (result.n_iter, "Iterations of the solver")
    hdr["RESID"] = (result.residual, "Final relative residual")
    hdr["CONVERGD"] = (result.converged, "The solver reached the tolerance")
    hdr["SOLVER"] = (result.solver, "Solver of the map: cg or minres")
    hdr["EXTNAME"] = "SCI"

    hdus = [fits.PrimaryHDU(result.image, header=hdr)]

    hits_hdr = base.copy()
    hits_hdr["BUNIT"] = ("count", "Samples used in the pixel")
    hdus.append(fits.ImageHDU(result.hits, header=hits_hdr, name="HITS"))

    if result.weights is not None:
        weights_hdr = base.copy()
        weights_hdr["COMMENT"] = "Sum of the zero-lag noise weights of the samples."
        hdus.append(fits.ImageHDU(result.weights, header=weights_hdr, name="WEIGHTS"))

    if config is not None:
        # FITS strings are ASCII: anything else becomes an escape sequence
        lines = [
            line.encode("ascii", "backslashreplace").decode("ascii")
            for line in config.splitlines()
        ] or [""]
        width = max(1, max(len(line) for line in lines))
        column = fits.Column(name="LINE", format=f"{width}A", array=np.array(lines))
        hdus.append(fits.BinTableHDU.from_columns([column], name="CONFIG"))

    fits.HDUList(hdus).writeto(path, overwrite=if_exists == "overwrite")


def read_map(path: str | Path) -> MapResult:
    """
    Read a map written by :func:`write_map`.

    Parameters
    ----------
    path : str or :class:`~pathlib.Path`
        FITS file with the map in the primary HDU and the ``"HITS"`` extension.

    Returns
    -------
    :class:`~tolomeo.map.MapResult`
        ``image`` (float64) and ``hits`` (int64) of shape ``(ny, nx)``, ``n_iter`` and
        ``residual`` from the header, and the geometry rebuilt from the header: the
        pixel size from ``CDELT2``, the frame from ``FRAME``, and the centre and the
        projection from ``CRVAL1``, ``CRVAL2`` and ``CTYPE1`` for ``"radec"``, from
        ``OBSRA``, ``OBSDEC`` and ``PROJ`` for ``"azel"``. A file without ``FRAME``,
        written before it existed, is read as ``"radec"``. ``weights``, ``converged``,
        ``solver``, ``unit`` and ``source_name`` come from the ``"WEIGHTS"`` extension
        and the keywords ``CONVERGD``, ``SOLVER``, ``BUNIT`` and ``OBJECT``; a file
        without them gives None, True, ``"cg"`` (the only solver there was), None and
        None. ``mjd``, ``mean_elevation`` and ``gain`` come from ``MJD-OBS``,
        ``MEANEL`` and the ``GAIN*`` keywords; a file without them gives None.
        ``frequency`` comes from ``FREQ``, None without it. ``temperature_type``
        comes from ``TEMPTYPE``; a file without it, written
        before it existed, gives ``"antenna"`` if ``BUNIT`` is a temperature (the
        :math:`T_A^*` of the calibration on the skydips), None otherwise.

    Notes
    -----
    ``CRPIX`` is not read: the geometry assumes the projection center in the middle
    of the grid, as :meth:`~tolomeo.map.MapGeometry.to_wcs` writes it. A
    FITS file from another program, with a different ``CRPIX``, would get a wrong
    geometry. A file that is not a tolomeo map raises ``ValueError``.
    """
    path = Path(path).resolve()

    check_fits_suffix(path)

    with fits.open(path) as hdul:
        data = hdul[0].data

        if data is None:
            raise ValueError(
                f"{path} is not a tolomeo map: the primary HDU has no data."
            )
        try:
            image = data.astype(np.float64)
            hits = hdul["HITS"].data.astype(np.int64)
            header = hdul[0].header
            n_iter = header["NITER"]
            residual = header["RESID"]

            frame = header.get("FRAME", "radec")  # files written before: radec
            if frame == "azel":
                center = (np.deg2rad(header["OBSRA"]), np.deg2rad(header["OBSDEC"]))
                projection = header["PROJ"]
            else:
                center = (np.deg2rad(header["CRVAL1"]), np.deg2rad(header["CRVAL2"]))
                projection = header["CTYPE1"][-3:].lower()

            ny, nx = image.shape
            geometry = MapGeometry(
                nx=nx,
                ny=ny,
                pixel_size=abs(header["CDELT2"]) * _ARCSEC_PER_DEG,
                center=center,
                projection=projection,
                frame=frame,
            )
        except KeyError as exc:
            raise ValueError(f"{path} is not a tolomeo map: missing {exc}") from exc

        weights = None
        if "WEIGHTS" in hdul:
            weights = hdul["WEIGHTS"].data.astype(np.float64)

        gain = None
        if header.get("GAIN") is not None:
            beam = None
            if "BMAJ" in header:
                beam = Beam(
                    fwhm_major=header.get("BMAJ") * _ARCSEC_PER_DEG,
                    fwhm_minor=header.get("BMIN") * _ARCSEC_PER_DEG,
                    angle=header.get("BPA") % 180 - 90,
                    halo_height=header.get("HALOAMP", 0),
                    halo_fwhm=header.get("HALOFWHM", 0) * _ARCSEC_PER_DEG,
                )

            # of the calibrator the header has only the name
            source = None
            if header.get("GAINCAL") is not None:
                source = Calibrator(name=header.get("GAINCAL"))

            gain = AntennaGain(
                value=header.get("GAIN"),
                stat_error=header.get("GAINSTAT"),
                model_error=header.get("GAINMODL"),
                mjd=header.get("GAINMJD"),
                mean_elevation=header.get("GAINEL"),
                beam=beam,
                source=source,
            )

        unit = header.get("BUNIT")
        temperature_type = header.get("TEMPTYPE")
        if _is_temperature(unit) and temperature_type is None:
            temperature_type = "antenna"

        return MapResult(
            image=image,
            hits=hits,
            n_iter=n_iter,
            residual=residual,
            geometry=geometry,
            weights=weights,
            converged=bool(header.get("CONVERGD", True)),
            solver=header.get("SOLVER", "cg"),
            unit=unit,
            temperature_type=temperature_type,
            frequency=header.get("FREQ"),
            source_name=header.get("OBJECT"),
            mjd=header.get("MJD-OBS"),
            mean_elevation=header.get("MEANEL"),
            gain=gain,
        )
