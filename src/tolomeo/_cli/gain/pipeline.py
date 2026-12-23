"""The subcommand ``tolomeo gain``: the antenna gain from the map of a calibrator."""

import logging
from importlib.metadata import PackageNotFoundError, version

from astropy.io import fits

from ...calibration import AntennaGain, antenna_gain, planet_gain
from ...io import output_path, read_map, write_gain
from .._yaml import BandpassConfig
from .config import GainConfig

logger = logging.getLogger(__name__)


class GainPipeline:
    """
    Measure the antenna gain on the map of a calibrator, for ``tolomeo gain``.

    The counterpart of :class:`~tolomeo._cli.map.pipeline.MapPipeline` for ``tolomeo gain``:
    it is built from the configuration and does the work in :meth:`run`.

    Parameters
    ----------
    config : :class:`~tolomeo._cli.gain.config.GainConfig`
        The configuration, from :meth:`GainConfig.from_yaml
        <tolomeo._cli.gain.config.GainConfig.from_yaml>`.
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

        With ``output.gain`` the gain, with its source and its fit, is also written with
        :func:`~tolomeo.io.write_gain`, with its provenance: the map and, if the map was
        calibrated on the skydips by ``tolomeo map`` (its ``"CALIB"`` extension), its
        calibration (``T_atm``, ``tau_atm``, ``correct_opacity`` and, with the
        correction of the opacity, ``tau_scan``, from ``TAUSCAN`` or the ``TAUn`` of
        the scans). With ``output.if_exists`` ``"error"`` an existing file stops the run
        before the map is read.

        Returns
        -------
        :class:`~tolomeo.calibration.AntennaGain`
            The gain and the parameters of the fit.

        Raises
        ------
        FileExistsError
            If ``output.gain`` exists and ``output.if_exists`` is ``"error"``.
        FileNotFoundError
            If the map does not exist.
        ValueError
            If the map is not in a temperature or the fit fails, and for a planet if
            the MJD is neither in the YAML file nor in the map.
        """
        config = self.config

        # before the slow part: with "error" an existing file of the gain stops the run
        output = config.output
        if output.gain is not None:
            output_path(output.gain, output.if_exists)

        calibrator_map = read_map(self.config.map)

        # a passband in the YAML file is read here, the file only now
        frequency = config.frequency
        if isinstance(frequency, BandpassConfig):
            frequency = frequency.to_bandpass()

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
                frequency=frequency,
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
                flux_error=source.flux_error,
                fwhm=config.fit.fwhm,
                fit_radius=config.fit.radius,
                diameter=diameter,
                frequency=frequency,
                spectral_index=source.spectral_index,
            )
            # antenna_gain names the source from the map (OBJECT): the name in the
            # YAML file, if given, is the calibrator
            if source.name is not None:
                named = gain.source.model_copy(update={"name": source.name})
                gain = gain.model_copy(update={"source": named})

        if config.output.gain is not None:
            provenance = {"map": str(config.map)}
            with fits.open(config.map) as hdul:
                if "CALIB" in hdul:
                    header = hdul["CALIB"].header
                    calibration = {
                        "T_atm": _values(header, "TATM"),
                        "tau_atm": _values(header, "TAUATM"),
                        "correct_opacity": header.get("OPACORR"),
                    }
                    # the opacity of the scans: one for all, TAUSCAN, or one per scan,
                    # TAU1, TAU2, ... (always so in the maps before TAUSCAN), as
                    # `tau_scan` in the YAML file of the map
                    tau_scan = header.get("TAUSCAN", _values(header, "TAU"))
                    if tau_scan is not None:
                        calibration["tau_scan"] = tau_scan
                    provenance["calibration"] = calibration
            try:
                provenance["tolomeo"] = version("tolomeo")
            except PackageNotFoundError:
                pass

            gain_path = output_path(config.output.gain, config.output.if_exists)
            write_gain(gain_path, gain, provenance, if_exists=config.output.if_exists)
            logger.info(f"[OUTPUT] Gain written to {gain_path}")

        return gain


def _values(header: fits.Header, name: str) -> float | list[float] | None:
    """
    A keyword of the calibration of a map that can have one value, ``name``, or more,
    ``name1``, ``name2``, ...: the value, the list if they are more than one, None
    without any.
    """
    if name in header:
        return header[name]
    numbered = [
        value
        for key, value in header.items()
        if key.startswith(name) and key[len(name) :].isdigit()
    ]
    if len(numbered) == 1:
        return numbered[0]
    return numbered or None
