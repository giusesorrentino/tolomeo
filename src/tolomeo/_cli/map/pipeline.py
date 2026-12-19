import logging
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from ..._lib.messages import _warn
from ...calibration import antenna_temperature, skydip_responsivity
from ...io import output_path, read_skydip, write_map
from ...map import MapGeometry, MapResult
from ...mapmaking import InverseNoise, estimate_inverse_noise, gls_map
from ...mapmaking._noise import LeaveOneOutError
from ...masks._masks import RadiusMask
from ...plotting import plot_map
from ...processing import process_tod
from ...tod import Scan
from .config import MapConfig

logger = logging.getLogger(__name__)


class MapPipeline:
    """
    Run the whole pipeline of a ``MapConfig``.

    ``MapConfig.from_yaml`` has already read the scan (``read_scan``) and built the
    geometry (``MapGeometry``), so they are ``config.scan`` and ``config.geometry``. The
    steps of the run are methods, one per stage of ``process_tod ->
    estimate_inverse_noise -> gls_map -> write_map``, so that each one can be called (and
    tested) alone.
    """

    def __init__(self, config: MapConfig) -> None:
        self.config = config

    def run(self) -> MapResult:
        """
        Clean and map ``config.scan``, save the results and return the map.

        The TOD is filtered (:meth:`_clean`) only if ``config.filtering`` has steps:
        without the section, or without steps, nothing is run and nothing is printed.
        Call it once: the filtering is done in place on ``config.scan``. If the map or
        its image exists and ``output.if_exists`` is ``"error"`` it stops at once,
        before the slow part.

        Returns
        -------
        :class:`~tolomeo.map.MapResult`
            The map that was written to ``config.output.path``.
        """
        # before the slow part: with "error" an existing output stops the run
        out = self.config.output
        output_path(out.path, out.if_exists)
        if out.plot is not None:
            output_path(out.plot, out.if_exists)

        scan = self.config.scan
        if self.config.filtering is not None and self.config.filtering.steps:
            scan = self._clean(scan, self.config.geometry)
        scan = self._calibrate(scan)
        scan = self._patch(scan)
        inv_noise = self._estimate_noise(scan)
        # after the noise estimate: NPERSEG is the value used, also when it is automatic
        header = self._header(self.config.scan, inv_noise)
        result = self._make_map(scan, self.config.geometry, inv_noise)

        unit = self.config.output.unit
        gain = None if self.config.calibration is None else self.config.calibration.gain
        if unit is not None:
            result = result.to(unit, gain=gain)

        self._save(result, header)

        return result

    def _header(self, scan: Scan, inv_noise: InverseNoise) -> dict:
        """
        FITS keywords of the run, from ``scan``, ``inv_noise`` and the config.

        ``TELESCOP`` and ``INSTRUME`` (``scan.telescope`` and ``scan.instrument``, if
        not None), ``NDET``, ``CALIB`` and, with a calibration, ``TATM``, ``TAUATM``,
        ``OPACORR`` and, with the correction of the opacity, ``TAUSCAN`` (the opacity it
        used), ``PATCH`` and, with a ``patch`` section, ``PATCHMOD`` and ``PATCHWHR``,
        then ``NPERSEG`` (from ``inv_noise``, so it is the value used also when
        ``noise.nperseg`` is ``auto``), ``GLSTOL``, ``MAXITER`` and ``MINHITS``. The
        keywords of ``config.output.header`` come last, so they replace these if they
        have the same name. ``MJD-OBS`` and ``DATE-OBS`` are written by ``write_map``
        from ``MapResult.mjd``.
        """
        config = self.config

        header = {}
        if scan.telescope is not None:
            header["TELESCOP"] = (scan.telescope, "Telescope")
        if scan.instrument is not None:
            header["INSTRUME"] = (scan.instrument, "Instrument")

        header |= {
            "NDET": (scan.tod.n_det, "Detectors read from the beammap"),
            "CALIB": (config.calibration is not None, "Skydip calibration applied"),
        }
        if config.calibration is not None:
            header["TATM"] = (config.calibration.T_atm, "[K] Atmosphere temperature")
            header["TAUATM"] = (config.calibration.tau_atm, "Zenith opacity of skydips")
            header["OPACORR"] = (
                config.calibration.correct_opacity,
                "Divided by the transmission",
            )
            if config.calibration.correct_opacity:
                tau_correction = config.calibration.tau_correction
                comment = (
                    "Mean zenith" if isinstance(tau_correction, list) else "Zenith"
                )
                header["TAUSCAN"] = (
                    np.mean(tau_correction),
                    comment + " opacity of the transmission",
                )

        header["PATCH"] = (config.patch is not None, "Holes of the TOD filled")
        if config.patch is not None:
            header["PATCHMOD"] = (config.patch.mode, "How the holes are filled")
            header["PATCHWHR"] = (config.patch.where, "Holes filled: gap, flag, both")

        header["NPERSEG"] = (inv_noise.nperseg, "Samples per noise block")
        header["GLSTOL"] = (config.mapmaking.tol, "Tolerance of the solver")
        header["MAXITER"] = (
            config.mapmaking.maxiter,
            "Maximum iterations of the solver",
        )
        if config.mapmaking.min_hits_frac is not None:
            header["MINHITS"] = (config.mapmaking.min_hits_frac, "Min hits / max hits")

        header.update(config.output.header)
        return header

    def _calibrate(self, scan: Scan) -> Scan:
        """
        Calibrate ``scan`` with the skydip of ``config.calibration``.

        ``read_skydip``, then ``skydip_responsivity`` and ``antenna_temperature``. Without a
        ``calibration`` section it returns ``scan`` itself; otherwise a new scan, and
        ``scan`` keeps the signal before the calibration.
        """
        calibration = self.config.calibration

        if calibration is None:
            return scan

        t0 = time.perf_counter()
        logger.info("[CALIBRATION] Starting the skydip calibration")

        skydips = read_skydip(calibration.skydip)
        responsivity = skydip_responsivity(
            skydips,
            T_atm=calibration.T_atm,
            tau_atm=calibration.tau_atm,
        )

        t1 = time.perf_counter()
        logger.info(f"[CALIBRATION] Responsivity computed in {t1 - t0:.2f}s")

        # the opacity of the correction is the one during the scan
        tau = calibration.tau_correction
        scan = antenna_temperature(scan, responsivity, tau_atm=tau)

        logger.info(f"[CALIBRATION] TOD calibrated in {time.perf_counter() - t1:.2f}s")
        logger.info(f"[CALIBRATION] Completed in {time.perf_counter() - t0:.2f}s")

        return scan

    def _clean(self, scan: Scan, geometry: MapGeometry) -> Scan:
        """
        ``process_tod(scan, config.filtering, geometry=geometry, overwrite_scan=True)``.

        ``geometry`` is needed only by a ``RadiusMask``. With ``overwrite_scan=True`` the
        signal of ``scan`` is cleaned in place and the returned scan has the same arrays.
        :meth:`run` calls it only when ``config.filtering`` has steps.
        """
        t0 = time.perf_counter()
        logger.info("[PROCESSING] Starting to process the TOD")

        scan = process_tod(
            scan=scan,
            config=self.config.filtering,
            background=None,
            overwrite_scan=True,
            geometry=geometry,
        )

        logger.info(
            f"[PROCESSING] Cleaning completed in {time.perf_counter() - t0:.2f}s"
        )

        return scan

    def _patch(self, scan: Scan) -> Scan:
        """
        ``scan.patch(...)`` with the fields of ``config.patch``.

        ``mode``, ``where``, ``side`` and ``seed`` map one to one onto its arguments
        (same names); the threads are ``config.mapmaking.workers``. ``background`` is
        ``patch.mask`` built on ``scan``: the cleaned scan, whose samples are the ones
        that the patch sees (the cleaning drops those with no pointing). Without
        ``patch.mask`` there is no background: the mask of ``config.filtering`` is
        not used.
        With ``mode: spline`` the mask would be ignored, so it is not built, to save
        memory: a warning says so when ``patch.mask`` is given. Without a ``patch``
        section it returns ``scan`` itself.
        """
        patch = self.config.patch
        if patch is None:
            return scan

        t0 = time.perf_counter()
        logger.info(
            f"[PROCESSING] Starting to patch the TOD (mode {patch.mode}, "
            f"where {patch.where})"
        )

        mask = patch.mask
        background = None
        if patch.mode == "spline":
            # the spline does not estimate a spectrum: building the mask, an array as
            # large as the TOD, would only take memory
            if patch.mask is not None:
                _warn(
                    "`patch.mask` is ignored with `mode: spline`, which estimates no "
                    "spectrum: the mask is not built, to save memory."
                )
        elif mask is not None:
            geometry = self.config.geometry
            args = (scan, geometry) if isinstance(mask, RadiusMask) else (scan,)
            background = mask.build(*args)

        scan = scan.patch(
            **patch.model_dump(exclude={"mask"}),
            background=background,
            workers=self.config.mapmaking.workers,
        )

        logger.info(f"[PROCESSING] TOD patched in {time.perf_counter() - t0:.2f}s")
        return scan

    def _estimate_noise(self, scan: Scan) -> InverseNoise:
        """
        ``estimate_inverse_noise(scan, ...)`` with the fields of ``config.noise``.

        ``nperseg``, ``filters``, ``mask`` and ``leave_one_out`` map one to one onto
        its arguments (same names; ``nperseg`` None is the automatic choice). Without
        ``noise.mask`` no sample is left out (the mask of ``config.filtering`` is not
        used), unless ``noise.leave_one_out`` removes the source without a mask. When
        the leave-one-out cannot be done (a single scan), a warning says so
        and the spectra are estimated on all the good samples, without a mask. The
        threads are ``config.mapmaking.workers``.
        """
        noise = self.config.noise
        if noise.leave_one_out:
            mask = None  # NoiseConfig refuses noise.mask with the leave-one-out
        else:
            mask = noise.mask
        arguments = {
            "nperseg": noise.nperseg,
            "filters": noise.filters,
            "geometry": self.config.geometry,
            "background": None,
            "cross_spectra": False,
            "workers": self.config.mapmaking.workers,
        }
        try:
            return estimate_inverse_noise(
                scan, mask=mask, leave_one_out=noise.leave_one_out, **arguments
            )
        except LeaveOneOutError as error:
            _warn(f"{error} The noise spectra are estimated without a mask.")
            return estimate_inverse_noise(
                scan, mask=None, leave_one_out=False, **arguments
            )

    def _make_map(
        self, scan: Scan, geometry: MapGeometry, inv_noise: InverseNoise
    ) -> MapResult:
        """
        ``gls_map(scan, geometry, inv_noise, ...)`` with the fields of ``config.mapmaking``.

        ``solver``, ``residual_norm``, ``tol``, ``maxiter``, ``min_hits_frac`` and
        ``workers`` map one to one onto the arguments of ``gls_map`` (same names).
        """
        return gls_map(
            scan=scan,
            geometry=geometry,
            inv_noise=inv_noise,
            initial_map=None,
            solver=self.config.mapmaking.solver,
            residual_norm=self.config.mapmaking.residual_norm,
            tol=self.config.mapmaking.tol,
            maxiter=self.config.mapmaking.maxiter,
            min_hits_frac=self.config.mapmaking.min_hits_frac,
            workers=self.config.mapmaking.workers,
        )

    def _save(self, result: MapResult, header: dict) -> None:
        """
        Write the FITS map and, if asked, the image.

        1. Create the folder of ``config.output.path`` if it does not exist
           (``mkdir(parents=True, exist_ok=True)``).
        2. ``write_map(result, path, extra_header=header, config=config.yaml_text,
           location=location, if_exists=config.output.if_exists)``, with ``header``
           from ``_header``, ``path`` from :func:`~tolomeo.io.output_path`, so that the
           log names the file written (free, ``write_map`` keeps it), and ``location``
           the :class:`~astropy.coordinates.EarthLocation` of ``config.location``, or
           None without it: ``write_map`` then writes no ``OBSGEO-X/Y/Z`` and warns for
           an ``"azel"`` map.
        3. If ``config.output.plot`` is set: ``plot_map(result)``, ``fig.savefig(...)``
           to the file of :func:`~tolomeo.io.output_path`
           and ``plt.close(fig)`` so the figure does not stay in memory. The command
           line may run on a machine without a display: select the ``"Agg"`` backend
           (``matplotlib.use("Agg")``) before the first figure, not after.
        """
        t0 = time.perf_counter()
        out = self.config.output
        map_path = output_path(out.path, out.if_exists)
        map_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"[OUTPUT] Writing the map to {map_path}")

        location = (
            None
            if self.config.location is None
            else self.config.location.to_earth_location()
        )

        write_map(
            result=result,
            path=map_path,
            extra_header=header,
            config=self.config.yaml_text,
            location=location,
            if_exists=out.if_exists,
        )

        logger.info(f"[OUTPUT] Map written in {time.perf_counter() - t0:.2f}s")

        if out.plot is not None:
            plot_path = output_path(out.plot, out.if_exists)
            plot_path.parent.mkdir(parents=True, exist_ok=True)

            matplotlib.use("Agg")  # no display needed; before the first figure
            fig = plot_map(result=result)
            fig.savefig(plot_path, dpi=300, bbox_inches="tight")
            plt.close(fig)

            logger.info(f"[OUTPUT] Image written to {plot_path}")
