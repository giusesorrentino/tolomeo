"""The subcommand ``tolomeo gain``: the antenna gain from a map or a TOD of a calibrator."""

import logging
from importlib.metadata import PackageNotFoundError, version

from astropy.io import fits

from ...calibration import (
    AntennaGain,
    antenna_gain,
    fit_planet,
    fit_source,
    planet_gain,
)
from ...instrument import Bandpass
from ...io import output_path, read_map, write_gain
from .._yaml import BandpassConfig
from ..map import MapConfig, MapPipeline
from .config import GainConfig

logger = logging.getLogger(__name__)


class GainPipeline:
    """
    Measure the antenna gain on the map, or the TOD, of a calibrator, for ``tolomeo gain``.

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
        Fit the calibrator and return the antenna gain.

        The fit is on the map (:meth:`_gain_of_map`) with ``config.map``, on the TOD
        (:meth:`_gain_of_tod`) with ``config.map_config``.

        With ``output.gain`` the gain, with its source, is also written with
        :func:`~tolomeo.io.write_gain`, with its provenance (:meth:`_provenance`). With
        ``output.if_exists`` ``"error"`` an existing file stops the run before the map or
        the TOD are read.

        Returns
        -------
        :class:`~tolomeo.calibration.AntennaGain`
            The gain and the parameters of the fit.

        Raises
        ------
        FileExistsError
            If ``output.gain`` exists and ``output.if_exists`` is ``"error"``.
        FileNotFoundError
            If the map, or the YAML file of ``map_config``, does not exist.
        ValueError
            If the map is not in a temperature, or the YAML file of ``map_config`` has no
            ``calibration``, if the fit fails, and for a planet if the MJD is neither in
            the YAML file nor in the map.
        """
        config = self.config

        # before the slow part: with "error" an existing file of the gain stops the run
        output = config.output
        if output.gain is not None:
            output_path(output.gain, output.if_exists)

        # a passband in the YAML file is read here, the file only now
        frequency = config.frequency
        if isinstance(frequency, BandpassConfig):
            frequency = frequency.to_bandpass()

        if config.map is not None:
            gain = self._gain_of_map(frequency)
        else:
            gain = self._gain_of_tod(frequency)

        # the source has the name of the map (OBJECT) or of the scan: the name in the
        # YAML file, if given, is the calibrator
        if config.source.name is not None:
            named = gain.source.model_copy(update={"name": config.source.name})
            gain = gain.model_copy(update={"source": named})

        if config.output.gain is not None:
            gain_path = output_path(config.output.gain, config.output.if_exists)
            write_gain(
                gain_path, gain, self._provenance(), if_exists=config.output.if_exists
            )
            logger.info(f"[OUTPUT] Gain written to {gain_path}")

        return gain

    def _gain_of_map(self, frequency: float | Bandpass) -> AntennaGain:
        """
        The gain from the map ``config.map``.

        A planet (``source.body``) goes to :func:`~tolomeo.calibration.planet_gain`,
        with the MJD of ``config.mjd`` or, without it, the one of the map (of its
        first sample, ``MJD-OBS``). A source of known flux density (``source.flux``)
        goes to :func:`~tolomeo.calibration.antenna_gain`, with its ``diameter``, 0
        (a point source) if it is not given.

        Parameters
        ----------
        frequency : float or :class:`~tolomeo.instrument.Bandpass`
            ``config.frequency``, with the file of the passband already read.
        """
        config = self.config
        calibrator_map = read_map(config.map)

        source = config.source
        if source.body is not None:
            mjd = config.mjd
            if mjd is None:
                mjd = calibrator_map.observation.mjd
            if mjd is None:
                raise ValueError(
                    f"The map {config.map} has no MJD-OBS, which the ephemeris of "
                    f"{source.body} needs: give `mjd` in the YAML file."
                )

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

        return gain

    def _gain_of_tod(self, frequency: float | Bandpass) -> AntennaGain:
        """
        The gain from the TOD of the scan of ``config.map_config``.

        The scan and its noise model are those that ``tolomeo map`` would give to
        ``gls_map`` with that file
        (:meth:`MapPipeline._prepare <tolomeo._cli.map.pipeline.MapPipeline._prepare>`),
        and go with a planet (``source.body``) to
        :func:`~tolomeo.calibration.fit_planet`, which takes the MJD of the first sample,
        and with a source of known flux density (``source.flux``) to
        :func:`~tolomeo.calibration.fit_source`, with its ``diameter``, 0 (a point source)
        if it is not given.

        Parameters
        ----------
        frequency : float or :class:`~tolomeo.instrument.Bandpass`
            ``config.frequency``, with the file of the passband already read. Only for a
            planet.

        Raises
        ------
        ValueError
            If the YAML file of the map has no ``calibration`` section.
        """
        config = self.config
        map_config = MapConfig.from_yaml(config.map_config)

        if map_config.calibration is None:
            raise ValueError(
                f"{config.map_config} has no `calibration` section: without it the TOD is "
                "not in kelvin, and the gain is in K/Jy."
            )

        scan, inv_noise = MapPipeline(map_config)._prepare()

        source = config.source
        if source.body is not None:
            gain, _ = fit_planet(
                scan,
                inv_noise,
                source.body,
                frequency=frequency,
                t_b=source.t_b,
                t_b_error=source.t_b_error,
                fwhm=config.fit.fwhm,
                workers=map_config.workers,
            )
        else:
            gain, _ = fit_source(
                scan,
                inv_noise,
                source.flux,
                flux_error=source.flux_error,
                diameter=0.0 if source.diameter is None else source.diameter,
                fwhm=config.fit.fwhm,
                workers=map_config.workers,
            )
        return gain

    def _provenance(self) -> dict:
        """
        Where the gain comes from, for the ``provenance`` of the file of the gain.

        ``map`` and, if it was calibrated on the skydips by ``tolomeo map`` (its
        ``"CALIB"`` extension), its ``calibration`` (``T_atm``, ``tau_atm``,
        ``correct_opacity`` and, with the correction of the opacity, ``tau_scan``, from
        ``TAUSCAN`` or the ``TAUn`` of the scans); or ``map_config``, the file that has
        them. Then ``tolomeo``, the version.
        """
        config = self.config
        if config.map is not None:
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
        else:
            provenance = {"map_config": str(config.map_config)}

        try:
            provenance["tolomeo"] = version("tolomeo")
        except PackageNotFoundError:
            pass
        return provenance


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
