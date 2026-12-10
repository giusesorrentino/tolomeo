"""The subcommand ``tolomeo gain``: the antenna gain from the map of a calibrator."""

import logging
from importlib.metadata import PackageNotFoundError, version

from astropy.io import fits

from .._lib.gain import _gain_info
from ..calibration import AntennaGain, antenna_gain, planet_gain
from ..io import read_map, write_gain
from .gain_config import GainConfig

logger = logging.getLogger(__name__)


class GainPipeline:
    """
    Measure the antenna gain on the map of a calibrator, for ``tolomeo gain``.

    The counterpart of :class:`~tolomeo._cli.map_pipeline.MapPipeline` for ``tolomeo gain``:
    it is built from the configuration and does the work in :meth:`run`.

    Parameters
    ----------
    config : :class:`~tolomeo._cli.gain_config.GainConfig`
        The configuration, from :meth:`GainConfig.from_yaml
        <tolomeo._cli.gain_config.GainConfig.from_yaml>`.
    """

    def __init__(self, config: GainConfig) -> None:
        self.config = config

    def run(self) -> AntennaGain:
        """
        Read the map of the calibrator, fit it and return the antenna gain.

        A planet (``source.body``) goes to :func:`~tolomeo.calibration.planet_gain`,
        with the MJD of ``config.mjd`` or, without it, the one of the map (of its
        first sample, ``MJD-OBS``). A source of known flux density (``source.flux``)
        goes to :func:`~tolomeo.calibration.antenna_gain`, with its ``diameter``, 0
        (a point source) if it is not given.

        With ``output.gain`` the gain is also written with
        :func:`~tolomeo.io.write_gain`, with its provenance: the map, the source as
        in the YAML file, the frequency, the MJD, the flux density, the diameter and
        the brightness temperature (``t_b``, None for a source of known flux density)
        used, the results of the fit and, if the map was calibrated on the skydips
        by ``tolomeo map`` (``CALIB`` in its header), its calibration (``T_atm``,
        ``tau_atm``, ``correct_opacity``). An existing file stops the run before the
        map is read, unless ``output.overwrite``.

        Returns
        -------
        :class:`~tolomeo.calibration.AntennaGain`
            The gain and the parameters of the fit.

        Raises
        ------
        FileExistsError
            If ``output.gain`` exists and ``output.overwrite`` is False.
        FileNotFoundError
            If the map does not exist.
        ValueError
            If the map is not in a temperature or the fit fails, and for a planet if
            the MJD is neither in the YAML file nor in the map.
        """
        config = self.config

        # before the slow part: an existing file of the gain is not replaced
        output = config.output
        if output.gain is not None and output.gain.exists() and not output.overwrite:
            raise FileExistsError(
                f"{output.gain} already exists: set `output.overwrite: true` to "
                "replace it."
            )

        calibrator_map = read_map(self.config.map)

        source = config.source
        if source.body is not None:
            if config.mjd is None and calibrator_map.mjd is None:
                raise ValueError(
                    f"The map {config.map} has no MJD-OBS, which the ephemeris of "
                    f"{source.body} needs: give `mjd` in the YAML file."
                )

            mjd = config.mjd if config.mjd is not None else calibrator_map.mjd

            gain = planet_gain(
                sky_map=calibrator_map,
                body=source.body,
                mjd=mjd,
                frequency=config.frequency,
                t_b=source.t_b,
                t_b_error=source.t_b_error,
                fwhm=config.fit.fwhm,
                fit_radius=config.fit.radius,
            )
        elif source.flux is not None:
            diameter = 0.0 if source.diameter is None else source.diameter
            gain = antenna_gain(
                sky_map=calibrator_map,
                flux=source.flux,
                fwhm=config.fit.fwhm,
                fit_radius=config.fit.radius,
                diameter=diameter,
            )
            # antenna_gain names the source from the map (OBJECT): the name in the
            # YAML file, if given, is the calibrator
            if source.name is not None:
                gain = gain.model_copy(update={"source_name": source.name})

        if config.output.gain is not None:
            gain_info = _gain_info(gain)

            map_header = fits.getheader(config.map)
            provenance = {
                "map": str(config.map),
                "source": config.source.model_dump(exclude_none=True),
                "frequency": config.frequency,
                "mjd": gain.mjd,
                "flux": gain.flux,
                "diameter": gain.diameter,
                "t_b": gain.t_b,
                "fit": gain.model_dump(
                    include={
                        "fwhm_major",
                        "fwhm_minor",
                        "angle",
                        "halo_height",
                        "halo_fwhm",
                        "x0",
                        "y0",
                        "dilution",
                        "chi2_red",
                        "n_pixels",
                    }
                ),
            }
            if map_header.get("CALIB"):
                calibration = {
                    "T_atm": map_header.get("TATM"),
                    "tau_atm": map_header.get("TAUATM"),
                    "correct_opacity": map_header.get("OPACORR"),
                }
                provenance["calibration"] = calibration
            try:
                provenance["tolomeo"] = version("tolomeo")
            except PackageNotFoundError:
                pass

            write_gain(
                config.output.gain,
                gain_info,
                provenance,
                overwrite=config.output.overwrite,
            )

        return gain
