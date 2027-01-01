"""Write a map to FITS, and read it back."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time

from .._lib.messages import _warn
from .._lib.units import _ARCSEC_PER_DEG, _is_temperature
from .._typing import IfExists, TemperatureType
from ..calibration._gain import AntennaGain, Beam, Calibrator
from ..coordinates._ephemeris import _SRT_LOCATION
from ..instrument._bandpass import _as_frequency
from ..map import MapGeometry
from ..mapmaking import (
    DestriperInfo,
    FillSeeds,
    MapResult,
    NoiseSims,
    Observation,
    SolverInfo,
)
from ._output import output_path

__all__ = ["check_fits_suffix", "convert_map", "header_table", "read_map", "write_map"]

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
    calibration: dict | None = None,
    mapmaking: dict | None = None,
    config: str | None = None,
    location: EarthLocation | None = _SRT_LOCATION,
    if_exists: IfExists = "error",
) -> None:
    """
    Write a map, its hit count, its weights and its error to a FITS file.

    * Primary HDU (``EXTNAME = "SCI"``): ``result.image`` with the WCS of
      ``result.geometry`` and the keywords that describe the image: ``OBJECT``
      (``source_name`` of ``result.observation``, if known), ``MJD-OBS`` and
      ``DATE-OBS`` (its ``mjd`` and the same time as UTC, if known), ``MEANEL``
      (its ``mean_elevation``, if known), these four also in the other image
      HDUs, ``BUNIT`` (if ``result.unit`` is known), ``TEMPTYPE``
      (``result.temperature_type``, if known), ``FREQ`` (``result.frequency``, in
      GHz, if known: the center of a band, which is not written, see the
      ``CONFIG`` HDU for where it comes from), ``BMAJ``, ``BMIN`` and ``BPA`` (the
      core of the beam of ``result.gain``, in degrees as in AIPS: other programs
      look here for the resolution of a map in ``Jy/beam``) and, with a halo,
      ``HALOAMP`` and ``HALOFWHM``, ``TOLOMEO`` and ``NUMPY`` (versions of
      the package and of numpy: with another numpy a seed can give other numbers),
      those of
      ``extra_header``, and ``FRAME``, ``OBSRA``, ``OBSDEC`` and
      ``PROJ`` (frame, centre in degrees and projection of the geometry, which
      :func:`read_map` needs for an ``"azel"`` map, whose WCS has neither the centre
      nor the projection), and for an ``"azel"`` map ``OBSGEO-X``, ``OBSGEO-Y`` and
      ``OBSGEO-Z`` (``location``).
    * ``"HITS"``: ``result.hits``, with the WCS and ``BUNIT = "count"``.
    * ``"WEIGHTS"``: ``result.weights``, with the WCS; only if they are not None.
    * ``"ERROR"``: ``result.error``, with the WCS and the keywords of the unit and of
      the beam of ``"SCI"``, since it is in the same unit; only if it is not None.
      ``NSIMS``, ``NFAILED``, ``SIMSEED`` and ``ERRFROM`` are ``result.noise_sims``: the
      noise simulations it comes from, how many did not converge, their seed and where
      their noise comes from, ``"spectra"`` or ``"data"`` (if known).
    * ``"GAIN"``: only a header, without data, with ``result.gain``; only if it is
      not None. ``VALUE``, ``STATERR`` and ``MODELERR`` (value, statistical error
      and error from the calibrator model, in K/Jy), ``FREQ`` (frequency it was
      measured at, in GHz; the center of a band), ``MJD`` and ``MEANEL`` (MJD and
      mean elevation in degrees of the observation of the calibrator) and, of the
      calibrator, ``SOURCE`` (its name), ``FLUX`` and ``FLUXERR`` (in Jy), ``TB``
      and ``TBERR`` (in K), ``DIAMETER`` (in arcsec) and ``SPECIDX``; each only if
      known (:func:`_gain_keywords`).
    * ``"CALIB"``: only a header, with the keywords of ``calibration``; only if it
      is given.
    * ``"MAPMAKING"``: only a header, with ``NITER``, ``RESID``, ``CONVERGD`` and
      ``SOLVER`` (iterations, final relative residual, whether the solver reached
      the tolerance, and the solver: ``"cg"``, ``"minres"`` or, for a binned
      or a destriped map, ``"binned"``), ``DESTRIPE`` (whether the offsets of the
      destriper were removed from the TOD) and, if they were, ``result.destriper``:
      ``DSMODES`` (number of common modes), ``DSLENGTH`` (length of a baseline in
      seconds, only if it is not the subscan), ``DSITER``, ``DSRESID`` and ``DSCONV`` (as
      ``NITER``, ``RESID`` and ``CONVERGD``, for its solver), ``PATCHSD`` (``PATCHSD1``, ``PATCHSD2``, ... for more than one
      patch) and ``FILLSD`` (``result.fill_seeds``, those known), then the keywords
      of ``mapmaking``.
    * ``"CONFIG"``: a table with one column, ``LINE``, that holds the lines of
      ``config``; only if it is given.

    An extension with only a header is read with ``fits.getheader(path, "GAIN")``,
    or from the command line with ``fitsheader -e GAIN path``.

    Parameters
    ----------
    result : :class:`~tolomeo.mapmaking.MapResult`
        The map: ``image`` and ``hits`` of shape ``(ny, nx)``.
    path : str or :class:`~pathlib.Path`
        Output file; it must end with a FITS suffix (``.fits``, ``.fit``, ``.fts``,
        optionally ``.gz``).
    extra_header : dict, optional
        More header keywords, added to the image HDUs (``SCI``, ``HITS``, ``WEIGHTS``
        and ``ERROR``) after ``OBJECT``: ``{"OBJECT": "Jupiter"}`` replaces the name of
        the source.
    calibration : dict, optional
        Keywords of the ``"CALIB"`` extension, as ``{name: value}`` or
        ``{name: (value, comment)}``: how the TOD were calibrated (``tolomeo map``
        writes ``OPACORR``, ``TATM``, ``TAUATM`` and ``TAUSCAN``, or ``TATMn``,
        ``TAUATMn`` and ``TAUn`` for a list). Names of at most 8 characters, as every
        FITS keyword. Defaults to ``None``: no ``"CALIB"`` extension.
    mapmaking : dict, optional
        More keywords of the ``"MAPMAKING"`` extension, after those of the solver,
        in the same form as ``calibration``: how the map was made (``tolomeo map``
        writes ``NDET``, ``NPERSEG``, ``GLSTOL``, ...). Defaults to ``None``: only
        those of the solver.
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
    observation = result.observation
    if observation.source_name is not None:
        base["OBJECT"] = (observation.source_name, "Observed source")
    if observation.mjd is not None:
        mjd = observation.mjd
        base["MJD-OBS"] = (mjd, "MJD of the first sample")
        base["DATE-OBS"] = (Time(mjd, format="mjd").isot, "UTC of the first sample")
    if observation.mean_elevation is not None:
        base["MEANEL"] = (
            observation.mean_elevation,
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
    # the numbers of a seed can change with the version of numpy
    base["NUMPY"] = (np.__version__, "Version of numpy")

    # the keywords of the unit and of the beam describe the map, not the hits or the
    # weights
    hdr = base.copy()
    hdr.update(_image_keywords(result))
    hdr["EXTNAME"] = "SCI"

    hdus = [fits.PrimaryHDU(result.image, header=hdr)]

    hits_hdr = base.copy()
    hits_hdr["BUNIT"] = ("count", "Samples used in the pixel")
    hdus.append(fits.ImageHDU(result.hits, header=hits_hdr, name="HITS"))

    if result.weights is not None:
        weights_hdr = base.copy()
        weights_hdr["COMMENT"] = "Sum of the zero-lag noise weights of the samples."
        hdus.append(fits.ImageHDU(result.weights, header=weights_hdr, name="WEIGHTS"))

    if result.error is not None:
        error_hdr = base.copy()
        # in the unit of the map
        error_hdr.update(_image_keywords(result))
        comment = "Error of the pixel (1 sigma)"
        if result.noise_sims is not None:
            comment += " from noise simulations"
            error_hdr["NSIMS"] = (result.noise_sims.n_sims, "Noise simulations")
            error_hdr["NFAILED"] = (
                result.noise_sims.n_failed,
                "Simulations that did not converge",
            )
            if result.noise_sims.seed is not None:
                error_hdr["SIMSEED"] = (result.noise_sims.seed, "Simulations seed")
            if result.noise_sims.error_from is not None:
                error_hdr["ERRFROM"] = (
                    result.noise_sims.error_from,
                    "Noise of the simulations: spectra or data",
                )
        error_hdr["COMMENT"] = f"{comment}."
        hdus.append(fits.ImageHDU(result.error, header=error_hdr, name="ERROR"))

    # the records that are not images, each in an extension with only a header
    if result.gain is not None:
        hdus.append(_header_only_hdu("GAIN", _gain_keywords(result.gain)))
    if calibration is not None:
        hdus.append(_header_only_hdu("CALIB", calibration))
    solver = {
        "NITER": (result.solver.n_iter, "Iterations of the solver"),
        "RESID": (result.solver.residual, "Final relative residual"),
        "CONVERGD": (result.solver.converged, "The solver reached the tolerance"),
        "SOLVER": (result.solver.name, "Solver of the map: cg, minres or binned"),
    }
    destriper = _destriper_keywords(result.destriper)
    # one patch, PATCHSD; more than one, PATCHSD1, PATCHSD2, ...
    seeds = {}
    patches = result.fill_seeds.patch
    for n, seed in enumerate(patches, start=1):
        name = "PATCHSD" if len(patches) == 1 else f"PATCHSD{n}"
        seeds[name] = (seed, "Seed of the fill of the holes")
    if result.fill_seeds.source is not None:
        seeds["FILLSD"] = (result.fill_seeds.source, "Seed of the source fill")
    keywords = solver | destriper | seeds | (mapmaking or {})
    hdus.append(_header_only_hdu("MAPMAKING", keywords))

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
    :class:`~tolomeo.mapmaking.MapResult`
        ``image`` (float64) and ``hits`` (int64) of shape ``(ny, nx)``; ``solver`` from
        ``SOLVER``, ``NITER``, ``RESID`` and ``CONVERGD`` of the ``"MAPMAKING"``
        extension, ``fill_seeds`` from its ``PATCHSD`` and ``FILLSD``, ``destriper``
        from ``DESTRIPE`` and the ``DS...`` keywords; the geometry
        rebuilt from the header of the map: the
        pixel size from ``CDELT2``, the frame from ``FRAME``, and the centre and the
        projection from ``CRVAL1``, ``CRVAL2`` and ``CTYPE1`` for ``"radec"``, from
        ``OBSRA``, ``OBSDEC`` and ``PROJ`` for ``"azel"``. A file without ``FRAME``,
        written before it existed, is read as ``"radec"``. ``weights`` and ``error`` come
        from the ``"WEIGHTS"`` and ``"ERROR"`` extensions, ``noise_sims`` from
        ``NSIMS``, ``NFAILED``, ``SIMSEED`` and ``ERRFROM`` of the latter, ``unit`` from the keyword ``BUNIT`` and
        ``observation`` from ``OBJECT``, ``MJD-OBS`` and ``MEANEL``; a file without them
        gives None. ``gain`` comes from the
        ``"GAIN"`` extension and the beam in the header of the map
        (:func:`_read_gain`), None without that extension.
        ``frequency`` comes from ``FREQ``, None without it. ``temperature_type``
        comes from ``TEMPTYPE``; a file without it, written
        before it existed, gives ``"antenna"`` if ``BUNIT`` is a temperature (the
        :math:`T_A^*` of the calibration on the skydips), None otherwise.

    Notes
    -----
    ``CRPIX`` is not read: the geometry assumes the projection center in the middle
    of the grid, as :meth:`~tolomeo.map.MapGeometry.to_wcs` writes it. A
    FITS file from another program, with a different ``CRPIX``, would get a wrong
    geometry. A file that is not a tolomeo map raises ``ValueError``, and so does a
    map without the ``"MAPMAKING"`` extension, written before it existed.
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
            solver_header = hdul["MAPMAKING"].header
            solver = SolverInfo(
                name=solver_header["SOLVER"],
                n_iter=solver_header["NITER"],
                residual=solver_header["RESID"],
                converged=bool(solver_header["CONVERGD"]),
            )
            fill_seeds = FillSeeds(
                patch=_patch_seeds(solver_header),
                source=solver_header.get("FILLSD"),
            )
            destriper = _read_destriper(solver_header)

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

        error, noise_sims = None, None
        if "ERROR" in hdul:
            error = hdul["ERROR"].data.astype(np.float64)
            error_header = hdul["ERROR"].header
            if "NSIMS" in error_header:  # not in a binned map
                noise_sims = NoiseSims(
                    n_sims=error_header["NSIMS"],
                    n_failed=error_header.get("NFAILED", 0),
                    seed=error_header.get("SIMSEED"),
                    error_from=error_header.get("ERRFROM"),
                )

        gain = None
        if "GAIN" in hdul:
            gain = _read_gain(hdul["GAIN"].header, header)

        unit = header.get("BUNIT")
        temperature_type = header.get("TEMPTYPE")
        if _is_temperature(unit) and temperature_type is None:
            temperature_type = "antenna"

        return MapResult(
            image=image,
            hits=hits,
            weights=weights,
            error=error,
            geometry=geometry,
            unit=unit,
            temperature_type=temperature_type,
            frequency=header.get("FREQ"),
            gain=gain,
            solver=solver,
            noise_sims=noise_sims,
            fill_seeds=fill_seeds,
            destriper=destriper,
            observation=Observation(
                source_name=header.get("OBJECT"),
                mjd=header.get("MJD-OBS"),
                mean_elevation=header.get("MEANEL"),
            ),
        )


def _destriper_keywords(destriper: DestriperInfo | None) -> dict:
    """``DESTRIPE`` and, with a destriper, its ``DS...`` keywords (see `write_map`)."""
    keywords = {"DESTRIPE": (destriper is not None, "Destriper offsets removed")}
    if destriper is not None:
        keywords["DSMODES"] = (destriper.n_modes, "Common modes of the destriper")
        if destriper.baseline_length is not None:
            keywords["DSLENGTH"] = (destriper.baseline_length, "[s] Baseline length")
        keywords["DSITER"] = (destriper.n_iter, "Iterations of the destriper")
        keywords["DSRESID"] = (destriper.residual, "Final relative residual")
        keywords["DSCONV"] = (
            destriper.converged,
            "The destriper reached the tolerance",
        )
    return keywords


def _read_destriper(header: fits.Header) -> DestriperInfo | None:
    """The opposite of `_destriper_keywords`; None also for a file written before them."""
    if not header.get("DESTRIPE", False):
        return None
    return DestriperInfo(
        n_modes=header["DSMODES"],
        n_iter=header["DSITER"],
        residual=header["DSRESID"],
        converged=bool(header["DSCONV"]),
        baseline_length=header.get("DSLENGTH"),
    )


def _patch_seeds(header: fits.Header) -> tuple[int, ...]:
    """The seeds of the patches: ``PATCHSD``, or ``PATCHSD1``, ``PATCHSD2``, ..."""
    if "PATCHSD" in header:
        return (header["PATCHSD"],)
    seeds = []
    while (name := f"PATCHSD{len(seeds) + 1}") in header:
        seeds.append(header[name])
    return tuple(seeds)


def convert_map(
    path: str | Path,
    output: str | Path,
    unit: str,
    *,
    gain: float | str | u.Quantity | AntennaGain | None = None,
    temperature_type: TemperatureType | None = None,
    if_exists: IfExists = "error",
) -> MapResult:
    """
    Convert a FITS map to another unit, keeping everything else of the file.

    The map is read with :func:`read_map` and converted with
    :meth:`MapResult.to <tolomeo.mapmaking.MapResult.to>`; then a copy of the file is
    written to ``output``, in which only what the conversion changes is new:

    * the data of ``"SCI"``, of ``"WEIGHTS"`` and of ``"ERROR"``;
    * the keywords of ``"SCI"`` and of ``"ERROR"`` that describe their values: those of
      ``_IMAGE_KEYWORDS`` are removed, then those of :func:`_image_keywords` of the
      converted map are written;
    * the ``"GAIN"`` extension, replaced, or added after the images, if the
      converted map has a gain.

    The other extensions (``"HITS"``, ``"CALIB"``, ``"MAPMAKING"``, ``"CONFIG"``)
    and the other keywords of ``"SCI"`` stay as they are: they say how the map was
    made, which a conversion does not change. A map converted with
    ``write_map(read_map(path).to(...))`` would lose them, because
    :class:`~tolomeo.mapmaking.MapResult` does not keep them.

    Parameters
    ----------
    path : str or :class:`~pathlib.Path`
        FITS map written by :func:`write_map`. It is not modified.
    output : str or :class:`~pathlib.Path`
        FITS file of the converted map, another file than ``path``; it must end with
        a FITS suffix.
    unit : str
        The new unit, as a FITS unit string (``"mJy/beam"``, ``"mK"``).
    gain : float, str, :class:`~astropy.units.Quantity`, :class:`~tolomeo.calibration.AntennaGain` or None, optional
        Antenna gain of a conversion between a temperature and a flux density per
        beam, as in :meth:`MapResult.to <tolomeo.mapmaking.MapResult.to>`. Defaults to
        ``None``: the gain of the map, if it has one.
    temperature_type : {"antenna", "brightness", "cmb"} or None, optional
        Temperature scale of ``unit`` when it is a temperature, as in
        :meth:`MapResult.to <tolomeo.mapmaking.MapResult.to>`. Defaults to ``None``.
    if_exists : {"error", "overwrite", "number", "timestamp"}
        What to do if ``output`` exists (see :func:`output_path`). Defaults to
        ``"error"``.

    Returns
    -------
    :class:`~tolomeo.mapmaking.MapResult`
        The converted map, as it was written.

    Raises
    ------
    ValueError
        If ``output`` is ``path``, if it does not end with a FITS suffix, if
        ``path`` is not a tolomeo map, or if the map cannot be converted to ``unit``
        (see :meth:`MapResult.to <tolomeo.mapmaking.MapResult.to>`).
    FileExistsError
        If ``output`` exists and ``if_exists`` is ``"error"``.
    FileNotFoundError
        If ``path`` does not exist.
    """
    path = Path(path)
    # before output_path: with "error" the same file would be refused as existing
    if Path(output).resolve() == path.resolve():
        raise ValueError(
            f"`output` is the map to convert, {path}: write the converted map to "
            "another file."
        )
    output = output_path(Path(output), if_exists)
    check_fits_suffix(output)

    result = read_map(path).to(unit, gain=gain, temperature_type=temperature_type)

    with fits.open(path) as hdul:
        hdul["SCI"].data = result.image
        # the last image HDU, which GAIN follows
        last_image = "HITS"
        if "WEIGHTS" in hdul:
            hdul["WEIGHTS"].data = result.weights
            last_image = "WEIGHTS"
        if "ERROR" in hdul:
            hdul["ERROR"].data = result.error
            last_image = "ERROR"

        # the two images in the unit of the map
        for name in ("SCI", "ERROR"):
            if name not in hdul:
                continue
            header = hdul[name].header
            for key in _IMAGE_KEYWORDS:
                header.remove(key, ignore_missing=True)
            header.update(_image_keywords(result))

        if result.gain is not None:
            gain_hdu = _header_only_hdu("GAIN", _gain_keywords(result.gain))
            if "GAIN" in hdul:
                hdul[hdul.index_of("GAIN")] = gain_hdu
            else:
                hdul.insert(hdul.index_of(last_image) + 1, gain_hdu)

        hdul.writeto(output, overwrite=if_exists == "overwrite")

    return result


# the keywords of the structure of an HDU, not of its content, which header_table
# leaves out with NAXIS1, NAXIS2, ...
_STRUCTURE_KEYWORDS = (
    "SIMPLE",
    "XTENSION",
    "BITPIX",
    "NAXIS",
    "EXTEND",
    "PCOUNT",
    "GCOUNT",
    "EXTNAME",
)


def header_table(path: str | Path, extension: str | int) -> Table:
    """
    The keywords of an extension of a FITS file, as a table to read.

    Made for the extensions with only a header of a map (``"GAIN"``, ``"CALIB"``,
    ``"MAPMAKING"``, see :func:`write_map`), but it works on any HDU. The keywords of
    the structure of the HDU (``_STRUCTURE_KEYWORDS`` and ``NAXISn``) are left out.
    The unit of a keyword is the one in brackets at the start of its comment, as
    tolomeo writes it (``"[K/Jy] Antenna gain"``).

    In a notebook the table is shown as HTML; in a terminal ``print(table)``, or
    ``table.pprint_all()`` for all its rows. ``tolomeo header map.fits GAIN`` prints
    it from the command line.

    Parameters
    ----------
    path : str or :class:`~pathlib.Path`
        The FITS file.
    extension : str or int
        Name (``EXTNAME``, as ``"GAIN"``) or index (0 for the primary HDU) of the
        HDU.

    Returns
    -------
    :class:`~astropy.table.Table`
        One row per keyword, in the order of the header, with the columns
        ``keyword``, ``value`` (as text, as it is printed: ``fits.getheader`` gives
        the values to compute with), ``unit`` (empty without one) and
        ``description`` (the comment without the unit).

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    KeyError
        If the file has no such extension.
    """
    header = fits.getheader(path, extension)

    rows = []
    for card in header.cards:
        if card.keyword in _STRUCTURE_KEYWORDS or card.keyword.startswith("NAXIS"):
            continue
        comment = card.comment
        if comment.startswith("["):
            unit, _, description = comment.partition("] ")
            unit = unit[1:]  # without the "["
        else:
            unit = ""
            description = comment
        # as text: in a column of numbers numpy would turn True into 1.0
        rows.append((card.keyword, str(card.value), unit, description))

    return Table(rows=rows, names=("keyword", "value", "unit", "description"))


# the keywords of "SCI" and "ERROR" that describe their values: _image_keywords writes
# them, and convert_map removes the old ones before
_IMAGE_KEYWORDS = (
    "BUNIT",
    "TEMPTYPE",
    "FREQ",
    "BMAJ",
    "BMIN",
    "BPA",
    "HALOAMP",
    "HALOFWHM",
)


def _image_keywords(result: MapResult) -> dict:
    """
    Keywords of ``"SCI"`` that describe the values of the image of ``result``.

    ``BUNIT``, ``TEMPTYPE`` and ``FREQ`` (unit, temperature scale and frequency of
    the map; the center of a band) and, with the beam of the gain, ``BMAJ``,
    ``BMIN``, ``BPA`` and, with a halo, ``HALOAMP`` and ``HALOFWHM``; each only if
    known. They change when the map is converted to another unit: :func:`write_map`
    writes them, and :func:`convert_map` writes them again.

    Parameters
    ----------
    result : :class:`~tolomeo.mapmaking.MapResult`
        The map.

    Returns
    -------
    dict
        ``{name: (value, comment)}``, a subset of ``_IMAGE_KEYWORDS``.
    """
    keywords = {}
    if result.unit is not None:
        keywords["BUNIT"] = (result.unit, "Unit of the map")
    if result.temperature_type is not None:
        keywords["TEMPTYPE"] = (result.temperature_type, "Temperature scale of BUNIT")
    if result.frequency is not None:
        keywords["FREQ"] = (
            _as_frequency(result.frequency),
            "[GHz] Frequency of the observation",
        )
    gain = result.gain
    if gain is not None and gain.beam is not None:
        keywords["BMAJ"] = (
            gain.beam.fwhm_major / _ARCSEC_PER_DEG,
            "[deg] FWHM of the core of the beam, major axis",
        )
        keywords["BMIN"] = (
            gain.beam.fwhm_minor / _ARCSEC_PER_DEG,
            "[deg] FWHM of the core of the beam, minor axis",
        )
        keywords["BPA"] = (
            gain.beam.angle % 180 - 90,
            "[deg] major axis of the core, from N to E",
        )
        if gain.beam.halo_height > 0:
            keywords["HALOAMP"] = (
                gain.beam.halo_height,
                "height of the halo over the peak of the beam",
            )
            keywords["HALOFWHM"] = (
                gain.beam.halo_fwhm / _ARCSEC_PER_DEG,
                "[deg] FWHM of the halo of the beam",
            )
    return keywords


def _header_only_hdu(name: str, keywords: dict) -> fits.ImageHDU:
    """
    An extension named ``name`` with a header and no data (``NAXIS = 0``).

    For the records of a map that are not images: in an extension of their own they
    keep plain names (``VALUE``, not ``GAINVAL``), and the header of the map stays
    short. Read it back with ``fits.getheader(path, name)``.

    Parameters
    ----------
    name : str
        ``EXTNAME`` of the extension, as ``"GAIN"``.
    keywords : dict
        Its keywords, in order, as ``{name: value}`` or ``{name: (value, comment)}``,
        each name of at most 8 characters, as every FITS keyword: astropy writes a
        longer one as a ``HIERARCH`` card, with a warning.

    Returns
    -------
    :class:`~astropy.io.fits.ImageHDU`
        The extension, without data.
    """
    hdu = fits.ImageHDU(name=name)
    hdu.header.update(keywords)
    return hdu


def _gain_keywords(gain: AntennaGain) -> dict:
    """
    Keywords of the ``"GAIN"`` extension of :func:`write_map`.

    The beam is not among them: its core goes in the ``"SCI"`` HDU as ``BMAJ``,
    ``BMIN`` and ``BPA``, where other programs look for the resolution of a map in
    ``Jy/beam``.

    Parameters
    ----------
    gain : :class:`~tolomeo.calibration.AntennaGain`
        The gain of the map.

    Returns
    -------
    dict
        ``{name: (value, comment)}``, with the unit at the start of the comment in
        brackets (``"[K/Jy] Antenna gain"``): ``VALUE`` always, and ``STATERR``,
        ``MODELERR``, ``FREQ``, ``MJD``, ``MEANEL``, ``SOURCE``, ``FLUX``,
        ``FLUXERR``, ``TB``, ``TBERR``, ``DIAMETER`` and ``SPECIDX`` only when their
        field is known (see :func:`write_map`). ``FREQ`` is the center of a band.
    """
    keywords = {"VALUE": (gain.value, "[K/Jy] Antenna gain")}
    if gain.stat_error is not None:
        keywords["STATERR"] = (gain.stat_error, "[K/Jy] Statistical error of VALUE")
    if gain.model_error is not None:
        keywords["MODELERR"] = (
            gain.model_error,
            "[K/Jy] Error of VALUE from the calibrator model",
        )
    if gain.frequency is not None:
        keywords["FREQ"] = (
            _as_frequency(gain.frequency),
            "[GHz] Frequency the gain was measured at",
        )
    if gain.mjd is not None:
        # va chiarito che è il MJD del primo sample
        keywords["MJD"] = (gain.mjd, "MJD of the calibrator map (first sample)")
    if gain.mean_elevation is not None:
        keywords["MEANEL"] = (
            gain.mean_elevation,
            "[deg] mean elevation of the calibrator",
        )

    source = gain.source
    if source is not None:
        fields = {
            "SOURCE": (source.name, "Source the gain was measured on"),
            "FLUX": (source.flux, "[Jy] Flux density of the source"),
            "FLUXERR": (source.flux_error, "[Jy] Error of FLUX"),
            "TB": (source.t_b, "[K] Brightness temperature of the source"),
            "TBERR": (source.t_b_error, "[K] Error of TB"),
            "DIAMETER": (source.diameter, "[arcsec] Diameter of the source"),
            "SPECIDX": (source.spectral_index, "Spectral index of the source"),
        }
        # only the fields that are known: None is not a FITS value
        keywords |= {key: card for key, card in fields.items() if card[0] is not None}
    return keywords


def _read_gain(gain_header: fits.Header, sci_header: fits.Header) -> AntennaGain:
    """
    The gain of a map: its ``"GAIN"`` extension and the beam of its ``"SCI"`` HDU.

    The inverse of :func:`_gain_keywords` and of the keywords of the beam of
    :func:`write_map`. A missing keyword gives None, but the halo of the beam is zero
    without ``HALOAMP`` and ``HALOFWHM``; without ``BMAJ`` the beam is None, and
    without any keyword of the calibrator so is ``source``.

    Parameters
    ----------
    gain_header : :class:`~astropy.io.fits.Header`
        Header of the ``"GAIN"`` extension.
    sci_header : :class:`~astropy.io.fits.Header`
        Header of the ``"SCI"`` HDU, for ``BMAJ``, ``BMIN``, ``BPA``, ``HALOAMP``
        and ``HALOFWHM``.

    Returns
    -------
    :class:`~tolomeo.calibration.AntennaGain`
        Value, errors, frequency (a number: the center, when the gain was measured
        over a band), MJD, mean elevation, beam and calibrator; without ``fit``,
        which the file does not keep.
    """
    beam = None
    if "BMAJ" in sci_header:
        beam = Beam(
            fwhm_major=sci_header["BMAJ"] * _ARCSEC_PER_DEG,
            fwhm_minor=sci_header["BMIN"] * _ARCSEC_PER_DEG,
            angle=sci_header["BPA"] % 180 - 90,
            halo_height=sci_header.get("HALOAMP", 0),
            halo_fwhm=sci_header.get("HALOFWHM", 0) * _ARCSEC_PER_DEG,
        )

    fields = {
        "name": gain_header.get("SOURCE"),
        "flux": gain_header.get("FLUX"),
        "flux_error": gain_header.get("FLUXERR"),
        "t_b": gain_header.get("TB"),
        "t_b_error": gain_header.get("TBERR"),
        "diameter": gain_header.get("DIAMETER"),
        "spectral_index": gain_header.get("SPECIDX"),
    }
    source = None
    if any(value is not None for value in fields.values()):
        source = Calibrator(**fields)

    return AntennaGain(
        value=gain_header["VALUE"],
        stat_error=gain_header.get("STATERR"),
        model_error=gain_header.get("MODELERR"),
        frequency=gain_header.get("FREQ"),
        mjd=gain_header.get("MJD"),
        mean_elevation=gain_header.get("MEANEL"),
        beam=beam,
        source=source,
    )
