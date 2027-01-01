"""
Configuration of ``tolomeo gain``: the YAML file of the antenna gain measured on the map
or on the TOD of a calibrator.

Only ``source`` and one of ``map`` and ``map_config`` are required. Example::

    map: maps/mars_20250331.fits     # in K, made by `tolomeo map` with a calibration
    # map_config: mars.yaml          # or the YAML file of `tolomeo map`: fit on the TOD
    source:                          # exactly one of `body` and `flux`
      body: mars                     # a planet: flux density from its ephemeris
      t_b: 200.5                     # optional, K: brightness temperature of the disc
      t_b_error: 4.0                 # optional, K
      # flux: 2.1 Jy                 # a source of known flux density, instead
      # flux_error: 0.05 Jy          # optional: error of `flux`
      # diameter: 6 arcsec           # optional: an extended source, a uniform disc
      # name: 3C84                   # optional: the calibrator in the file of the gain
      # spectral_index: -0.7         # optional, with `map` and a passband: `flux` is
                                     #   the one at its center, averaged with this index
    frequency: 89.39 GHz             # default: the center of the band of MISTRAL
    # frequency: band.dat            # or a passband, averaged over: its file, two
                                     #   columns, GHz and efficiency (.dat, .txt)
    # frequency:                     # or the mapping, with its throughput
    #   path: band.dat
    #   throughput_exponent: -2      #   optional, default -2
    mjd: 60765.92                    # optional, only with `map`: default its MJD-OBS
    fit:
      fwhm: 20 arcsec                # starting point of the beam (default 12)
      radius: 60 arcsec              # optional, only with `map`: half side of the fit
    output:
      gain: gains/mars.yaml          # optional: the file of the gain, else only printed
      if_exists: error               # error | overwrite | number | timestamp

Every relative path of the file is relative to the folder of the YAML file, not to the
directory where ``tolomeo`` is launched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..._lib.units import Arcsec, Jansky, Kelvin
from ..._typing import IfExists, SolarSystemBody
from .._yaml import Frequency, _load_frequency, _resolve


class SourceConfig(BaseModel):
    """
    The calibrator of ``tolomeo gain``: a planet or a source of known flux density.

    Exactly one of ``body`` and ``flux`` is given.

    Attributes
    ----------
    body : str, optional
        A body of the Solar System (``"mars"``, ``"uranus"``, ...): its flux density
        and diameter come from its ephemeris and its brightness temperature, as in
        :func:`~tolomeo.calibration.planet_gain`. Defaults to ``None``.
    t_b : float, optional
        Brightness temperature of ``body``: averaged on the disc, absolute and
        thermodynamic. A number is in kelvin; ``"200 K"`` or an
        :class:`~astropy.units.Quantity` is converted to kelvin. Defaults to ``None``:
        the model of :func:`~tolomeo.calibration.brightness_temperature` (for Mars
        the model of Lellouch & Amri is better, see there).
    t_b_error : float, optional
        Error of ``t_b``, in kelvin. Defaults to ``None``: the error of the model.
    flux : float, optional
        Total flux density of a source of known flux. A number is in Jy;
        ``"2100 mJy"`` is converted to Jy. Defaults to ``None``.
    flux_error : float, optional
        Error of ``flux``, in Jy as ``flux``. Its relative value is the one of the
        gain, the ``model_error`` of the gain file. Defaults to ``None``: not known.
    diameter : float, optional
        Diameter of the source of ``flux``, modelled as a uniform disc, as in
        :func:`~tolomeo.calibration.antenna_gain`. A number is in arcsec. Defaults to
        ``None``: a point source. The disc is a model: for a source as wide as the
        beam with another profile (a Gaussian, a shell) the gain can be wrong by some
        percent. For a planet the diameter comes from the ephemeris, so it is not
        given with ``body``.
    name : str, optional
        Name of the source of ``flux``, written as the calibrator of the gain; for a
        planet the calibrator is ``body``. Defaults to ``None``.
    spectral_index : float, optional
        Spectral index of the flux density of the source of ``flux``, with a passband
        as ``frequency``: ``flux`` is then the one at the center of the band, and the
        gain uses its average over it (see
        :func:`~tolomeo.calibration.antenna_gain`). Defaults to ``None``: ``flux`` is
        the average over the band already. For a planet the spectrum comes from its
        model, so it is not given with ``body``.
    """

    model_config = ConfigDict(extra="forbid")

    body: SolarSystemBody | None = None
    t_b: Kelvin | None = Field(default=None, gt=0)
    t_b_error: Kelvin | None = Field(default=None, ge=0)
    flux: Jansky | None = Field(default=None, gt=0)
    flux_error: Jansky | None = Field(default=None, ge=0)
    diameter: Arcsec | None = Field(default=None, ge=0)
    name: str | None = None
    spectral_index: float | None = None

    @model_validator(mode="after")
    def _body_or_flux(self) -> Self:
        """
        Refuse a source that is not one of the two kinds.

        * Neither ``body`` nor ``flux``, or both: exactly one is needed.
        * ``t_b`` or ``t_b_error`` without ``body``: they belong to a planet.
        * ``name`` with ``body``: the name of a planet is ``body``.
        * ``diameter`` with ``body``: the diameter of a planet comes from its
          ephemeris.
        * ``spectral_index`` with ``body``: the spectrum of a planet comes from its
          model.

        Raises
        ------
        ValueError
            For each of these combinations, with what to change in the YAML file.
        """
        if (self.body is None) == (self.flux is None):
            raise ValueError(
                "`source` needs exactly one of `body` (a planet) and `flux` (a source "
                "of known flux density)."
            )
        if (
            (self.t_b is not None) or (self.t_b_error is not None)
        ) and self.body is None:
            raise ValueError(
                "`t_b` and `t_b_error` are the brightness temperature of a planet: "
                "give them with `body`, not with `flux`."
            )
        if self.name is not None and self.body is not None:
            raise ValueError(
                "`name` is the name of a source of `flux`: the name of a planet is "
                "`body`."
            )
        if self.diameter is not None and self.body is not None:
            raise ValueError(
                "`diameter` is the size of a source of `flux`: the diameter of a "
                "planet comes from its ephemeris."
            )
        if self.spectral_index is not None and self.body is not None:
            raise ValueError(
                "`spectral_index` is the spectrum of a source of `flux`: the spectrum "
                "of a planet comes from its model."
            )
        return self

    @model_validator(mode="after")
    def _flux_err_without_flux(self) -> Self:
        """
        Refuse ``flux_error`` without ``flux``: the error of a planet is ``t_b_error``.

        Raises
        ------
        ValueError
            If ``flux_error`` is given and ``flux`` is not.
        """
        if self.flux is None and self.flux_error is not None:
            raise ValueError(
                "`flux_error` is the error of `flux`: give it with `flux`; for a "
                "planet the error is `t_b_error`."
            )
        return self


class FitConfig(BaseModel):
    """
    Options of the fit of the map of the calibrator (``fwhm`` and ``fit_radius`` of
    :func:`~tolomeo.calibration.antenna_gain`).

    Attributes
    ----------
    fwhm : float
        Expected FWHM of the core of the beam, the starting point of the fit; the
        fitted ones must stay between 0.4 and 2.5 times it. A number is in arcsec;
        ``"0.3 arcmin"`` is converted to arcsec. Defaults to ``12``.
    radius : float, optional
        Half side of the square of the map in the fit, only with ``map``. A number is in
        arcsec.
        Defaults to ``None``: half the diameter of the source plus five times
        ``fwhm``, which holds the source, its beam and a halo up to five times wider
        than ``fwhm``.
    """

    model_config = ConfigDict(extra="forbid")

    fwhm: Arcsec = Field(default=12.0, gt=0)
    radius: Arcsec | None = Field(default=None, gt=0)


class GainOutputConfig(BaseModel):
    """
    Where the results of ``tolomeo gain`` go.

    Attributes
    ----------
    gain : :class:`~pathlib.Path`, optional
        YAML file with the gain and where it comes from, which ``tolomeo map`` can
        read. Defaults to ``None``: the gain is only printed.
    if_exists : {"error", "overwrite", "number", "timestamp"}
        What to do if ``gain`` exists: stop before the fit, replace it, or write next
        to it with ``_001``, ``_002``, ... or with the UTC time ``_YYYYmmdd-HHMMSS``
        before the extension (:func:`~tolomeo.io.output_path`). Defaults to
        ``"error"``.
    """

    model_config = ConfigDict(extra="forbid")

    gain: Path | None = None
    if_exists: IfExists = "error"


class GainConfig(BaseModel):
    """
    The whole YAML file of ``tolomeo gain``: the antenna gain from the map or the TOD of
    a calibrator.

    Attributes
    ----------
    map : :class:`~pathlib.Path`, optional
        FITS map of the calibrator in a temperature, as written by ``tolomeo map``
        with a ``calibration`` section. Exactly one of ``map`` and ``map_config`` is
        needed.
    map_config : :class:`~pathlib.Path`, optional
        YAML file of ``tolomeo map`` of the calibrator, with a ``calibration`` section:
        its scan is cleaned and calibrated as for a map of ``gls_map``, with its
        ``destriper``, ``patch`` and ``noise``, and the source is fitted on the TOD
        (:func:`~tolomeo.calibration.fit_planet` or
        :func:`~tolomeo.calibration.fit_source`). No map is made. For a planet the file
        needs its ``scan.comoving``: the planet moves, and the fit has one position.
    source : SourceConfig
        The calibrator.
    frequency : float or :class:`~tolomeo._cli._yaml.BandpassConfig`
        Frequency of the observation, for the brightness temperature and the flux
        density of a planet: in the range of the model of the planet (see
        :func:`~tolomeo.calibration.brightness_temperature`), or any with ``t_b``. A
        number is in GHz; ``"90 GHz"`` or an :class:`~astropy.units.Quantity` is
        converted to GHz. A mapping with ``path`` and ``throughput_exponent`` is a
        passband: the flux density of the calibrator is averaged over it, and the
        gain keeps it; the path alone, a string that ends with ``.dat`` or ``.txt``,
        is the same with ``throughput_exponent`` -2. Defaults to ``89.39``, the
        center of the band of MISTRAL.
    mjd : float, optional
        Modified Julian date of the observation, for the ephemeris of a planet. Only with
        ``map``: with ``map_config`` it is the one of the first sample of the TOD.
        Defaults to ``None``: the one of the map (``observation.mjd``, ``MJD-OBS`` in its
        header), the MJD of its first sample.
    fit : FitConfig
        Options of the fit. Defaults to those of :class:`FitConfig`.
    output : GainOutputConfig
        Where the results go. Defaults to those of :class:`GainOutputConfig`: the
        gain is only printed.
    """

    model_config = ConfigDict(extra="forbid")

    map: Path | None = None
    map_config: Path | None = None
    source: SourceConfig
    frequency: Frequency = 89.39
    mjd: float | None = None
    fit: FitConfig = Field(default_factory=FitConfig)
    output: GainOutputConfig = Field(default_factory=GainOutputConfig)

    @model_validator(mode="after")
    def _map_or_map_config(self) -> Self:
        """
        Refuse a configuration without ``map`` and ``map_config``, or with both, and the
        keys that the fit on the TOD does not use.

        Raises
        ------
        ValueError
            If ``map`` and ``map_config`` are both given or both missing, or if
            ``map_config`` comes with ``mjd``, ``fit.radius`` or
            ``source.spectral_index``.
        """
        if (self.map is None) == (self.map_config is None):
            raise ValueError(
                "`tolomeo gain` needs exactly one of `map` (the FITS map of the "
                "calibrator) and `map_config` (the YAML file of `tolomeo map` of the "
                "calibrator, to fit its TOD)."
            )
        if self.map_config is not None and self.mjd is not None:
            raise ValueError(
                "`mjd` only goes with `map`: with `map_config` the time of the planet is "
                "the one of the first sample of the TOD."
            )
        if self.map_config is not None and self.fit.radius is not None:
            raise ValueError(
                "`fit.radius` only goes with `map`: with `map_config` the fit uses all "
                "the samples of the TOD, not a square of the map."
            )
        if self.map_config is not None and self.source.spectral_index is not None:
            raise ValueError(
                "`source.spectral_index` only goes with `map`: with `map_config` `flux` "
                "is used as it is, so give its average over the band."
            )
        return self

    @classmethod
    def from_yaml(cls: type[GainConfig], path: str | Path) -> GainConfig:
        """
        Read the YAML file of ``tolomeo gain``.

        A relative path in the file (``map``, ``map_config``, ``output.gain`` and the
        passband of ``frequency``)
        is resolved from the folder of the YAML file, not from the directory where
        ``tolomeo`` is launched,
        as in :meth:`MapConfig.from_yaml`. An unknown key is an error, at every level,
        because every model has ``extra="forbid"``.

        Parameters
        ----------
        path : str or :class:`~pathlib.Path`
            The YAML file.

        Returns
        -------
        GainConfig
            The validated configuration.

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        ValueError
            If the file is empty, if it does not have exactly one of ``map`` and
            ``map_config``, or if a key or a value is not valid (a
            :class:`~pydantic.ValidationError` is a ``ValueError``).
        yaml.YAMLError
            If the file is not valid YAML.
        """
        YAML_FOLDER = Path(path).expanduser().resolve().parent

        with open(path, encoding="utf-8") as yaml_file:
            raw = yaml.safe_load(yaml_file)
        if not isinstance(raw, dict):
            raise ValueError(  # noqa: TRY004
                f"{path} is empty or has no keys: it needs at least `source` and one of "
                "`map` and `map_config`."
            )

        for key in ("map", "map_config"):
            if raw.get(key) is not None:
                raw[key] = _resolve(raw[key], YAML_FOLDER)

        # `output` is optional, and so is the file of the gain in it
        if raw.get("output"):
            raw_output = raw["output"]
            if raw_output.get("gain"):
                raw_output["gain"] = _resolve(raw_output["gain"], YAML_FOLDER)

        if "frequency" in raw:
            raw["frequency"] = _load_frequency(raw["frequency"], YAML_FOLDER)

        return cls(**raw)
