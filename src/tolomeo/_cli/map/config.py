"""
Configuration of ``tolomeo map``: the YAML file of a map.

The sections follow the pipeline ``read_scan -> process_tod -> Scan.patch ->
MapGeometry -> estimate_inverse_noise -> gls_map -> write_map``; each key is an argument
of one of those functions. Only ``scan`` and ``output`` are required.

Example::

    workers: -1                      # optional, default -1: threads of every step, and
                                     #   processes that read the files. -1 = all the
                                     #   cores, -2 = all but one, null = one

    scan:
      tods:                          # one or more scans, mapped together
        - path: ~/Developer/ROMA_DATA/JUPITER/20241214-204624-MISTRAL-JUPITER_TY-2.5_TZ-7
          ra_offset: 0.0             # arcsec, added to the boresight (optional)
          dec_offset: 0.0
        # a plain string is also accepted:
        # - ~/Developer/ROMA_DATA/JUPITER/another_scan
      beammap: ~/Developer/ROMA_DATA/JUPITER/chp_offset_rel8_14DEC24_matteo.dat
      comoving: venus                # optional: a body of the Solar System, kept still
                                     #   at its position at the middle of the scan
      channels: [12]                 # optional: the detectors to read, by id (an int n
                                     #   is the first n, -n the last n, "12..40" the ids
                                     #   from 12 to 40 included); with one detector the
                                     #   beammap is optional: without it, it is at zero
                                     #   offset

    location: srt                    # optional, default srt: the telescope, for the
                                     #   ephemerides of `comoving` and the OBSGEO-X/Y/Z
                                     #   of an azel map. Also a site of astropy (its
                                     #   list is downloaded), null for none, or:
    # location:
    #   lon: 9.2451601               # degrees, positive to the east
    #   lat: 39.4930382              # degrees
    #   height: 650                  # metres, above the WGS84 ellipsoid

    frequency: 89.39 GHz             # optional: of the data, in the TOD and in the map
                                     #   (FREQ), for the brightness and CMB
                                     #   temperatures; default: not known, the one of
                                     #   calibration.gain when the map is converted
    # frequency: band.dat            # or a passband: its file, two columns, GHz and
                                     #   efficiency (.dat, .txt)
    # frequency:                     # or the mapping, with its throughput
    #   path: band.dat
    #   throughput_exponent: -2      #   optional, default -2

    geometry:                        # MapGeometry
      nx: 384
      ny: 384
      pixel_size: 4.0                # arcsec
      projection: sin                # sin | tan | zea
      center: auto                   # auto = the FITS headers, or [ra, dec] in degrees

    calibration:                     # optional, applied after `filtering`
      skydip:                        # GAIN_CAL directories, single FITS files or both,
        - ~/Developer/ROMA_DATA/JUPITER/CAL  # of the same night; one path without the
                                     #   list is also accepted
      T_atm: 267.0                   # K, of the skydips; a list gives one per skydip
      tau_atm: 0.16                  # zenith opacity of the skydips; a list gives one
                                     #   per skydip, and then tau_scan is needed
      correct_opacity: true          # also divide by exp(-tau * airmass)
      tau_scan: 0.12                 # optional: zenith opacity during the scan, the tau
                                     #   of the correction; tau_atm without it. A list
                                     #   gives one per entry of scan.tods, in order
      gain: 28 mK/Jy                 # optional, for an output.unit in Jy/beam: K/Jy, a
                                     #   string with a unit, a mapping as the `gain`
                                     #   block of a file of `tolomeo gain`, or the path
                                     #   of that file (.yaml or .yml)

    filtering:                       # optional: FilteringConfig, same keys as in its
                                     #   own YAML. Without it, or empty, the TOD is not
                                     #   filtered; without `steps`, no step is run
      mask:
        type: radius
        radius: 3.5                  # arcmin
      steps:
        - type: baseline
        - type: common_mode

    # destriper:                     # optional: destripe, for an extended source with
                                     #   scans along two directions. On the calibrated
                                     #   TOD, in place of `filtering`; `destriper:`
                                     #   alone uses the defaults
    #   equalize_gains: true         # first the same response to the atmosphere in all
                                     #   the detectors
    #   common_mode: true            # the atmosphere, the same in all the detectors
    #   n_modes: 2                   # common modes, default 1: the others have a
                                     #   coefficient per detector
    #   baseline_length: 10          # s; default: one offset per subscan
    #   mask:                        # the source, out of the gains, of the weights of
    #     type: radius               #   the detectors and of the plane of the background;
                                     #   default: none
    #     radius: 9                  # arcmin
    #   residual_norm: plain         # plain | preconditioned | m_inverse
    #   tol: 1.0e-6
    #   maxiter: 300

    patch:                           # optional, after `filtering`: Scan.patch; `patch:`
      mode: constrained              #   alone uses the defaults. constrained | spline
      where: both                    # gap | flag | both; default gap
      side: previous                 # previous | next: the subscan the new samples join
      seed: 0                        # seed of the noise of the fill; null draws a new
                                     #   one. The one used is in the FITS file (PATCHSD)
      mask:                          # optional, out of the spectrum of the fill (not
                                     #   used by spline); default: none
        type: radius
        radius: 3.5                  # arcmin

    noise:                           # arguments of estimate_inverse_noise
      nperseg: 8192                  # samples per block (even); optional, default: auto
      leave_one_out: false           # optional, default true: the source out without a
                                     #   mask; false to use the mask below
      mask:                          # optional, with leave_one_out false; default:
                                     #   none, the source stays in the spectra
        type: radius
        radius: 3.5                  # arcmin
      source_fill: constrained       # constrained | linear: what replaces the masked
                                     #   samples in the spectra
      seed: 1                        # seed of the noise of source_fill, as above (FILLSD)
      filters:                       # optional: filters of the inverse spectra, not of the TOD
        - type: bandpass             # lowpass | highpass | bandpass, as in `filtering`
          f_lower: 0.1               # Hz
          f_upper: 30
          order: 2

    mapmaking:                       # arguments of gls_map
      method: gls                    # gls | binned: how the map is made, with or
                                     #   without the destriper
      solver: cg                     # cg | minres
      residual_norm: plain           # plain | preconditioned | m_inverse
      tol: 1.0e-3
      maxiter: 300
      min_hits_frac: 0.1             # optional: only pixels with >= 0.1 * max hits
      error_sims: 30                 # optional: error of every pixel (ERROR) from 30
                                     #   simulations of the noise, each one as long as
                                     #   the map
      error_from: spectra            # spectra | data: the noise of the simulations is
                                     #   drawn from the spectra, or is the one of the
                                     #   data with a random sign in every subscan
      seed: 1                        # seed of the simulations, as above (SIMSEED)

    output:
      path: jupiter.fits             # FITS map (SCI) and hits (HITS)
      if_exists: error               # error | overwrite | number | timestamp
      header:                        # more FITS keywords. OBJECT is the SOURCE of the
        OBJECT: Jupiter              #   FITS files: set it only to replace it
      plot: jupiter.png              # optional, needs matplotlib (the plot extra)
      unit: mJy/beam                 # optional: unit of the map (default: the one of the
                                     #   TOD, K after `calibration`); Jy/beam needs
                                     #   `calibration.gain`

Every relative path of the file is relative to the folder of the YAML file, not to the
directory where ``tolomeo`` is launched.

Units: the name of a key never carries a unit. A key with a physical dimension has an
implicit unit (written in the comments above: arcsec for ``pixel_size`` and the offsets,
arcmin for ``radius``, degrees for ``center``, ``lon`` and ``lat``, metres for
``height``, kelvin for ``T_atm``, GHz for ``frequency``, Hz for the frequencies of the
filters). A plain number
is in that unit; a string with a number and a unit is converted to it with
:mod:`astropy.units`. These lines are the same::

    pixel_size: 4.0
    pixel_size: 4 arcsec
    pixel_size: 0.0666667 arcmin
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Annotated, Any, Literal, Self, get_args

import astropy.units as u
import numpy as np
import yaml
from astropy.coordinates import EarthLocation, UnknownSiteException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    TypeAdapter,
    field_validator,
    model_validator,
)

from ..._lib.messages import _warn
from ..._lib.optional import _require_matplotlib
from ..._lib.units import (
    Degrees,
    Kelvin,
    Meters,
    _conversion_factor,
    _is_flux_per_beam,
    _to_unit,
)
from ..._typing import ErrorFrom, IfExists, ResidualNorm, SolarSystemBody, Solver
from ...calibration._gain import AntennaGain, _as_gain
from ...coordinates._ephemeris import _SRT_LOCATION
from ...io import read_scan
from ...io._map import check_fits_suffix
from ...map import MapGeometry
from ...masks._masks import Mask, RadiusMask
from ...processing import FilteringConfig, FrequencyFilter
from ...scan import Scan, ScanSpec
from .._yaml import (
    BandpassConfig,
    Frequency,
    _check_keys,
    _load_frequency,
    _load_gain,
    _required,
    _resolve,
)


class LocationConfig(BaseModel):
    """
    The position of a telescope on the Earth, in geodetic coordinates on the WGS84
    ellipsoid.

    ``lon`` is positive to the east, from -180 to 360 deg, so that both conventions are
    accepted; ``lat`` is from -90 to 90 deg; ``height`` is above the ellipsoid. A number
    is in degrees for ``lon`` and ``lat`` and in metres for ``height``; a string with a
    unit (``"9.245 deg"``, ``"0.65 km"``) is converted. All three are required, and an
    unknown key is an error.
    """

    model_config = ConfigDict(extra="forbid")

    lon: Degrees = Field(ge=-180.0, le=360.0)
    lat: Degrees = Field(ge=-90.0, le=90.0)
    height: Meters

    def to_earth_location(self) -> EarthLocation:
        """
        The position as an :class:`~astropy.coordinates.EarthLocation`.

        It is what :meth:`~tolomeo.scan.Scan.make_comoving` and
        :func:`~tolomeo.io.write_map` take as ``location``.

        Returns
        -------
        :class:`~astropy.coordinates.EarthLocation`
            The telescope at ``lon``, ``lat`` and ``height`` on the WGS84 ellipsoid.
        """
        return EarthLocation.from_geodetic(
            lon=self.lon, lat=self.lat, height=self.height
        )


class NoiseConfig(BaseModel):
    """
    The noise model (arguments of ``estimate_inverse_noise``).

    ``nperseg`` is the number of samples in one block (even), or ``auto`` to choose it
    from the segments of the TOD, the runs of good samples with no gap in time.
    Defaults to ``auto``.

    ``filters`` are applied to the inverse noise spectra, not to the TOD: the same
    ``lowpass``, ``highpass`` and ``bandpass`` steps as in ``filtering``, with the same
    keys. ``mask`` leaves samples out of the spectra, with the same keys as
    ``filtering.mask``; without it no sample is left out, and a bright source enters
    the spectra (the mask of ``filtering`` is not used: give it here too).
    ``background`` and ``cross_spectra`` are not exposed yet.

    ``source_fill`` is what replaces the samples left out of the spectra, only for the
    estimate (the TOD that is mapped does not change): ``constrained``, a constrained
    realization of the noise, or ``linear``, a straight line with white noise, faster.
    ``seed`` is the seed of its noise. Default to ``constrained`` and ``1``.

    ``leave_one_out`` removes the source from the TOD of the spectra with the binned
    map of the other half of the scans, instead of a mask (see
    ``estimate_inverse_noise``). It excludes ``mask``. With a single scan it cannot
    be done: a warning says so and the spectra are estimated without a mask. Defaults
    to ``true``.
    """

    model_config = ConfigDict(extra="forbid")

    nperseg: int | None = Field(default=None, ge=2)  # None: chosen automatically
    filters: list[FrequencyFilter] = Field(default_factory=list)
    mask: Mask | None = None
    source_fill: Literal["constrained", "linear"] = "constrained"
    seed: int | None = 1
    leave_one_out: bool = True

    @field_validator("nperseg", mode="before")
    @classmethod
    def _auto_nperseg(cls, nperseg: Any) -> Any:
        """Read ``auto`` (in any case) as None, the automatic choice."""
        if isinstance(nperseg, str) and nperseg.strip().lower() == "auto":
            return None
        return nperseg

    @field_validator("nperseg")
    @classmethod
    def _even_nperseg(cls, nperseg: int | None) -> int | None:
        """Refuse an odd length: the blocks of the kernel have an even length."""
        if nperseg is not None and nperseg % 2:
            raise ValueError(f"`nperseg` must be even, got {nperseg}.")
        return nperseg

    @model_validator(mode="after")
    def _mask_or_leave_one_out(self) -> Self:
        """Refuse a mask with the leave-one-out, which does not need one."""
        if self.leave_one_out and self.mask is not None:
            raise ValueError(
                "`mask` and `leave_one_out` exclude each other: the leave-one-out "
                "removes the source without a mask."
            )
        return self


class DestriperConfig(BaseModel):
    """
    The destriper (arguments of ``destripe``), for an extended source.

    With the section, the offsets of the detectors and the common modes are found on the
    calibrated TOD, not cleaned, and removed before the map, which is the one of
    ``mapmaking.method``. All the keys but ``equalize_gains`` have the meaning and the
    defaults of ``destripe``; ``mask`` has the same keys as ``filtering.mask``, of type
    ``radius``.

    ``equalize_gains`` runs the function with the same name before: the first common mode
    is the same for all the detectors, so they need the same response to the atmosphere.
    Defaults to ``true``. ``mask`` leaves the source out of it too, and of the noise
    spectra that give the weights of the detectors, which do not use ``noise``.

    Without the section there is no destriper; ``destriper:`` alone uses the defaults.
    """

    model_config = ConfigDict(extra="forbid")

    equalize_gains: bool = True
    common_mode: bool = True
    n_modes: int = Field(default=1, ge=1)
    baseline_length: float | None = Field(default=None, gt=0)
    mask: RadiusMask | None = None
    residual_norm: ResidualNorm = "plain"
    tol: float = Field(default=1e-6, gt=0)
    maxiter: int = Field(default=300, gt=0)


class MapMakingConfig(BaseModel):
    """
    How the map is made (arguments of ``gls_map``).

    ``method`` is ``gls`` or ``binned``, the mean of the samples of every pixel: with
    ``destriper`` it is ``destriped_map``, which also takes ``min_hits_frac``,
    ``error_sims`` and ``seed``, and without it ``binned_map``, which takes none of the
    other keys. Defaults to ``gls``.

    ``solver``, ``residual_norm``, ``tol``, ``maxiter``, ``min_hits_frac``,
    ``error_sims``, ``error_from`` and ``seed`` have the meaning and the defaults of
    ``gls_map``. ``initial_map`` is not exposed yet.
    """

    model_config = ConfigDict(extra="forbid")

    method: Literal["gls", "binned"] = "gls"
    solver: Solver = "cg"
    residual_norm: ResidualNorm = "plain"
    tol: float = Field(default=1e-3, gt=0)
    maxiter: int = Field(default=300, gt=0)
    min_hits_frac: float | None = Field(default=None, ge=0, lt=1)
    error_sims: int | None = Field(default=None, ge=2)
    error_from: ErrorFrom = "spectra"
    seed: int | None = 1


class CalibrationConfig(BaseModel):
    """
    The skydip calibration (``skydip_responsivity`` and ``antenna_temperature``).

    Attributes
    ----------
    skydip : list of :class:`~pathlib.Path`
        Directories with the ``GAIN_CAL`` FITS files, single FITS files, or both (see
        ``read_skydip``); a single path becomes a list of one. They should come from
        the same night: the responsivity is the median over all their skydips, and it
        changes by tens of percent from one night to another.
    T_atm : float or list of float
        Physical temperature of the atmosphere during the skydips, for the
        responsivity. A number is in kelvin; ``"267 K"`` or an
        :class:`~astropy.units.Quantity` is converted to kelvin. A single value is used
        for all the skydips; a list gives one value per skydip, in the order in which
        ``read_skydip`` reads them. Required.
    tau_atm : float or list of float
        Zenith opacity of the atmosphere during the skydips, for the responsivity: one
        value or one per skydip, as ``T_atm``. With a list the correction of
        ``correct_opacity`` needs ``tau_scan``. Required.
    correct_opacity : bool
        If True the signal is also divided by ``exp(-tau * airmass)``, with ``tau``
        the opacity during the scan (:attr:`tau_correction`), so that the map is the
        temperature of the source above the atmosphere; if False only by the
        responsivity. Defaults to ``True``.
    tau_scan : float or list of float, optional
        Zenith opacity of the atmosphere during the scan of the source, for the
        correction of ``correct_opacity``: the opacity changes during a night, and the
        one of the skydips is not the one of the scan. A single value is used for all
        the scans; a list gives one value per entry of ``scan.tods``, in their order,
        and must have as many. Every value is non-negative. Defaults to ``None``:
        ``tau_atm``.
    gain : :class:`~tolomeo.calibration.AntennaGain`, optional
        Antenna gain that converts the map to a flux density per beam, used only with an
        ``output.unit`` in Jy/beam. A number is in K/Jy; a string has a unit
        (``"28 mK/Jy"``); a mapping has ``value`` and, if known, the other fields of an
        :class:`~tolomeo.calibration.AntennaGain` (``stat_error``, ``model_error``,
        ``source``, ``beam``, ...), as the ``gain`` block of a file of ``tolomeo gain``;
        in the YAML file, the path of that file (a string that ends with ``.yaml`` or
        ``.yml``, relative to the folder of the YAML file), which
        :meth:`MapConfig.from_dict` reads with :func:`~tolomeo.io.read_gain`.
        It must come from a calibrator mapped with the same calibration, the same
        ``correct_opacity`` above all (with and without it the maps differ by
        ``exp(-tau_atm * airmass)``), and from the same session: at 90 GHz the gain of
        SRT changes from one session to another. Defaults to ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    skydip: list[Path] = Field(min_length=1)
    # implicit unit: kelvin
    T_atm: Annotated[Kelvin, Field(gt=0)] | list[Annotated[Kelvin, Field(gt=0)]]
    tau_atm: NonNegativeFloat | list[NonNegativeFloat]
    correct_opacity: bool = True
    tau_scan: NonNegativeFloat | list[NonNegativeFloat] | None = None
    gain: AntennaGain | None = None

    @field_validator("skydip", mode="before")
    @classmethod
    def _one_or_more(cls, skydip: Any) -> Any:
        """Turn a single path into a list of one."""
        return skydip if isinstance(skydip, list | tuple) else [skydip]

    @field_validator("gain", mode="before")
    @classmethod
    def _validate_gain(cls, gain: Any) -> Any:
        try:
            return gain if isinstance(gain, dict) else _as_gain(gain)
        except TypeError as error:
            raise ValueError(
                "`calibration.gain` must be a number in K/Jy, a string with a unit "
                "('28 mK/Jy') or a mapping with `value` and, optionally, the other "
                "fields of a gain (`stat_error`, `model_error`, `source`, `beam`): "
                f"{error}"
            ) from None

    @model_validator(mode="after")
    def _tau_scan_needs_the_correction(self) -> Self:
        """Refuse ``tau_scan`` without ``correct_opacity``, which would not use it."""
        if self.tau_scan is not None and not self.correct_opacity:
            raise ValueError(
                "`tau_scan` is the opacity of the correction of `correct_opacity`: "
                "it needs `correct_opacity: true`."
            )
        return self

    @model_validator(mode="after")
    def _tau_atm_per_skydip_needs_tau_scan(self) -> Self:
        """Refuse a list of ``tau_atm`` for the correction: it has no single opacity."""
        if (
            isinstance(self.tau_atm, list)
            and self.correct_opacity
            and self.tau_scan is None
        ):
            raise ValueError(
                "`tau_atm` has one value per skydip, and none of them is the opacity "
                "during the scan: the correction of `correct_opacity` needs `tau_scan`."
            )
        return self

    @property
    def tau_correction(self) -> float | list[float] | None:
        """
        Zenith opacity of the correction: ``tau_scan`` (a value, or one per scan), or
        ``tau_atm`` without it. None without the correction (``correct_opacity``
        False).
        """
        if not self.correct_opacity:
            return None
        return self.tau_atm if self.tau_scan is None else self.tau_scan


class PatchConfig(BaseModel):
    """
    The filling of the holes of the TOD (arguments of ``Scan.patch``).

    ``mode`` is how a hole is filled: ``constrained``, a constrained realization of
    the noise, or ``spline``, a least-squares spline with white noise. ``where`` is what
    is filled: the time gaps between subscans (``gap``), the flagged samples
    (``flag``), or both. ``side`` is the subscan that the samples inserted in a gap
    join, the one before it or the one after it, and ``seed`` the seed of the noise of
    the fill. ``mask``, with the same keys as ``filtering.mask``, keeps the source out
    of the spectrum of the constrained realization (``background`` of
    ``Scan.patch``); without it there is no mask (the mask of ``filtering`` is not
    used: give it here too). The fill is still
    consistent with all the known samples, the source included. With ``spline`` no
    spectrum is estimated, so the mask is not built, and ``patch.mask`` gives a
    warning. Without the section the scan is not patched; ``patch:`` alone uses the defaults: ``constrained``, ``gap``,
    ``previous``, ``0`` and no mask of its own.
    """

    model_config = ConfigDict(extra="forbid")

    mode: Literal["constrained", "spline"] = "constrained"
    where: Literal["gap", "flag", "both"] = "gap"
    side: Literal["previous", "next"] = "previous"
    seed: int | None = 0
    mask: Mask | None = None


class MapOutputConfig(BaseModel):
    """
    Where the results go.

    Attributes
    ----------
    path : :class:`~pathlib.Path`
        FITS file of the map (see ``write_map`` for the accepted suffixes).
    if_exists : {"error", "overwrite", "number", "timestamp"}
        What to do if ``path`` or ``plot`` exists: stop before the run, replace it, or
        write next to it with ``_001``, ``_002``, ... or with the UTC time
        ``_YYYYmmdd-HHMMSS`` before the extension (:func:`~tolomeo.io.output_path`).
        The map and its image are named each on its own. Defaults to ``"error"``.
    header : dict
        More FITS keywords, written to both HDUs (``extra_header`` of ``write_map``).
    plot : :class:`~pathlib.Path`, optional
        Image of the map (``plot_map`` with its defaults); no image if None. It needs
        matplotlib, of the ``plot`` extra of tolomeo.
    unit : str, optional
        Unit of the saved map, as a FITS unit string (``"mK"``, ``"mJy/beam"``):
        :meth:`MapResult.to <tolomeo.mapmaking.MapResult.to>` converts it after the
        mapmaking. A temperature needs a ``calibration`` section, a flux density per
        beam also ``calibration.gain``; :class:`MapConfig` checks it when the file is
        read. None keeps the unit of the TOD: rad, or K with the calibration.
    """

    model_config = ConfigDict(extra="forbid")

    path: Path
    if_exists: IfExists = "error"
    header: dict[str, str | int | float | bool] = Field(default_factory=dict)
    plot: Path | None = None
    unit: str | None = None

    @field_validator("path")
    @classmethod
    def _fits_suffix(cls, path: Path) -> Path:
        """Refuse a suffix that ``write_map`` would refuse, now and not after the run."""
        check_fits_suffix(path)
        return path

    @field_validator("plot")
    @classmethod
    def _matplotlib_for_the_plot(cls, plot: Path | None) -> Path | None:
        """Refuse an image without matplotlib, now and not after the run."""
        if plot is not None:
            try:
                _require_matplotlib()
            except ModuleNotFoundError as error:
                # a ValueError is an error of the YAML file, shown without traceback
                raise ValueError(str(error)) from error
        return plot


class MapConfig(BaseModel):
    """
    The whole YAML file, read with :meth:`from_yaml`.

    Every section is a field, with the arguments of one step of the pipeline: only
    ``scan`` and ``output`` are required. An unknown key is an error, inside a section
    and at the top level, so that a typo does not go unnoticed. A relative path in the
    file is resolved from the folder of the YAML file, not from the directory where
    ``tolomeo`` is launched.

    ``workers``, outside the sections, is the one of every function that has it, with
    their convention: the processes that read the files and the threads of the other
    steps. None is one, a positive number that many, ``-1`` all the cores, ``-2`` all but
    one. Defaults to ``-1``.
    """

    model_config = ConfigDict(extra="forbid")

    scan: Scan
    location: LocationConfig | None = Field(default="srt", validate_default=True)
    # of the data, in GHz, or their passband: read_scan puts it in the TOD, and the map
    # takes it from there. None if it is not known
    frequency: Frequency | None = None
    output: MapOutputConfig
    geometry: MapGeometry
    calibration: CalibrationConfig | None = None
    filtering: FilteringConfig | None = None
    destriper: DestriperConfig | None = None
    patch: PatchConfig | None = None
    noise: NoiseConfig = Field(default_factory=NoiseConfig)
    mapmaking: MapMakingConfig = Field(default_factory=MapMakingConfig)
    workers: int | None = -1
    # text of the YAML file, written in the FITS map (None if not built from a file)
    yaml_text: str | None = None

    @model_validator(mode="after")
    def _unit_and_gain(self) -> Self:
        """
        Check, before the map is made, that it can be converted to ``output.unit``.

        * The conversion is tried on the units alone, with ``_conversion_factor`` of
          ``tolomeo._lib.units``: from the unit of the TOD at the end of the pipeline,
          ``"K"`` with a ``calibration`` section and ``"rad"`` (the raw TOD of
          MISTRAL) without, and with the value of ``calibration.gain`` if there is
          one. This refuses a temperature or a flux density per beam without the
          calibration, a flux density per beam without the gain, a unit that astropy
          cannot read and two units that do not convert into each other, and accepts
          the rest, as ``"rad"`` to ``"mrad"``. Nothing is checked without
          ``output.unit``.
        * ``calibration.gain`` with an ``output.unit`` that is not a flux density per
          beam, or with none, is refused too: the gain would not be used, and the
          FITS header would say that the map was converted.

        Raises
        ------
        ValueError
            If the conversion fails, or if the gain would not be used, with what to
            change in the YAML file.
        """
        gain = None if self.calibration is None else self.calibration.gain
        if gain is not None and not _is_flux_per_beam(self.output.unit):
            raise ValueError(
                "`calibration.gain` is given, but the map is not converted to a flux "
                f"density per beam (`output.unit` is {self.output.unit!r}): set "
                "`output.unit` to one, as 'mJy/beam', or remove the gain."
            )

        if self.output.unit is None:
            return self

        start = "rad" if self.calibration is None else "K"
        _conversion_factor(start, self.output.unit, gain=gain)

        return self

    @model_validator(mode="after")
    def _destriper_and_method(self) -> Self:
        """
        Check the sections that depend on each other: ``destriper`` and
        ``mapmaking.method`` with the rest of the YAML file.

        With ``method: binned`` the map does not use:

        * ``noise``, ``patch`` and, of ``mapmaking``, ``solver``, ``residual_norm``,
          ``tol``, ``maxiter`` and ``error_from``, which are only of ``gls_map``;
        * without ``destriper``, also ``min_hits_frac``, ``error_sims`` and ``seed``,
          which ``binned_map`` does not have.

        To write one of them is an error, so that nobody believes that it has an effect.
        The keys that are not written have their default value and are not in the
        ``model_fields_set`` of their section: they are fine.

        Raises
        ------
        ValueError
            If a key that the map does not use is written in the YAML file, or if
            ``destriper.common_mode`` is true without ``calibration``: the common mode is
            the same for all the detectors only in kelvin.

        Warns
        -----
        UserWarning
            If ``filtering`` has steps with a ``destriper``, which cannot give back the
            sky that they remove; or if, with a ``destriper`` and ``method: gls``,
            ``patch`` does not fill the flagged samples: the common mode is not measured
            there, and the TOD has a step at their edges.
        """
        if self.destriper is not None:
            if self.destriper.common_mode and self.calibration is None:
                raise ValueError(
                    "`destriper.common_mode` needs the `calibration` section: the common "
                    "mode is the same for all the detectors only in kelvin. Add it, or "
                    "set `destriper.common_mode: false`."
                )
            if self.filtering is not None and self.filtering.steps:
                _warn(
                    "The steps of `filtering` remove sky that the destriper cannot give "
                    "back: with `destriper` the TOD should not be filtered."
                )
            if self.mapmaking.method == "gls" and (
                self.patch is None or self.patch.where == "gap"
            ):
                _warn(
                    "The flagged samples are not filled: the destriper does not measure "
                    "the common mode there, and the TOD of the GLS map has a step at "
                    "their edges. Use a `patch` section with `where: both` (or `flag`)."
                )
        if self.mapmaking.method != "gls":
            ignored = {"solver", "residual_norm", "tol", "maxiter", "error_from"}
            if self.destriper is None:
                ignored |= {"min_hits_frac", "error_sims", "seed"}
            unused = ignored & self.mapmaking.model_fields_set
            if self.patch is not None:
                unused |= {"patch"}
            if self.noise.model_fields_set:
                unused |= {"noise"}

            if unused:
                listed = ", ".join(f"`{name}`" for name in sorted(unused))
                destriper = "without" if self.destriper is None else "with"
                raise ValueError(
                    f"With `mapmaking.method: {self.mapmaking.method}` and {destriper} "
                    f"`destriper` the map does not use {listed}: remove from the YAML "
                    "file what is not used."
                )

        return self

    @field_validator("location", mode="before")
    @classmethod
    def _validate_location(cls, location: Any) -> Any:
        if isinstance(location, str):
            if location.lower() == "srt":
                site = _SRT_LOCATION
            else:
                try:
                    site = EarthLocation.of_site(location)
                except UnknownSiteException as err:
                    raise ValueError(
                        f"unknown site {location!r}: give `srt`, a site of "
                        "`EarthLocation.get_site_names()`, or `lon`, `lat` and "
                        "`height`."
                    ) from err

            return {
                "lon": site.lon.deg,
                "lat": site.lat.deg,
                "height": site.height.to_value(u.m),
            }
        return location

    @classmethod
    def from_dict(
        cls: type[MapConfig],
        raw: dict[str, Any],
        folder: str | Path,
        *,
        name: str = "<dict>",
        yaml_text: str | None = None,
    ) -> MapConfig:
        """
        Build the configuration from the content of a YAML file, already parsed.

        It does what :meth:`from_yaml` does once the file is read, so that a program can
        change some keys before the scan is read: for example ``scan.tods`` and
        ``output.path``, to map several scans with the same settings, as the GUI of
        ichnoof does for the axial offsets of an out-of-focus holography.

        Parameters
        ----------
        raw : dict
            The YAML file as :func:`yaml.safe_load` returns it. It is not modified.
        folder : str or :class:`~pathlib.Path`
            Folder from which the relative paths of ``raw`` are resolved: for a YAML
            file, its folder.
        name : str
            What the error messages call the configuration: for a YAML file, its path.
            Defaults to ``"<dict>"``.
        yaml_text : str, optional
            Text stored in ``yaml_text`` and written in the FITS map. Defaults to None:
            nothing is written.

        Returns
        -------
        MapConfig
            The configuration, with the scan already read (``read_scan``, with
            ``frequency`` in its TOD) and the geometry built.

        Raises
        ------
        ValueError
            If a section or a key is missing, unknown or not valid, as in
            :meth:`from_yaml`.
        """
        # the sections are changed in place below (paths resolved, nx and ny taken out
        # of `geometry`): work on a copy, so that the caller can use `raw` again
        raw = copy.deepcopy(raw)
        folder = Path(folder).expanduser().resolve()

        # a section that is not a field would be ignored: a typo in its name must
        # not go unnoticed
        _check_keys(raw, set(cls.model_fields) - {"yaml_text"}, None, name)

        raw_scan = _required(raw, "scan", "scan", name)
        _check_keys(raw_scan, {"tods", "beammap", "channels", "comoving"}, "scan", name)

        # a typo in the name of the body shows up before the data are read
        comoving = raw_scan.get("comoving")
        bodies = get_args(SolarSystemBody)
        if comoving is not None and str(comoving).lower() not in bodies:
            raise ValueError(
                f"{name}: `scan.comoving` must be a body of the Solar System "
                f"({', '.join(bodies)}), got {comoving!r}."
            )
        raw_specs = _required(raw_scan, "tods", "scan.tods", name)
        if not isinstance(raw_specs, list):  # a single entry, without the list
            raw_specs = [raw_specs]

        specs = []
        for raw_spec in raw_specs:
            if isinstance(raw_spec, str):
                raw_spec = {"path": raw_spec}
            _check_keys(
                raw_spec,
                {"path", "ra_offset", "dec_offset"},
                "scan.tods[]",
                name,
            )
            tod_path = _resolve(
                _required(raw_spec, "path", "scan.tods[].path", name),
                folder,
            )

            # an empty `ra_offset` (or `dec_offset`) field is interpreted as zero
            ra_offset = raw_spec.get("ra_offset") or 0.0
            dec_offset = raw_spec.get("dec_offset") or 0.0

            spec = ScanSpec(
                path=tod_path,
                ra_offset=ra_offset,
                dec_offset=dec_offset,
            )
            specs.append(spec)

        beammap = raw_scan.get("beammap")
        channels = raw_scan.get("channels")
        single = isinstance(channels, (list, tuple)) and len(channels) == 1
        if beammap is None and not single:
            raise ValueError(
                f"{name}: without `scan.beammap` the detectors have no offsets, so "
                "only one can be mapped: give `scan.beammap`, or one detector as "
                "`channels: [id]`."
            )
        elif beammap is not None:
            beammap = _resolve(beammap, folder)

        # the `calibration` field is optional (without it: no calibration)
        calibration = None
        if raw.get("calibration"):
            raw_calibration = raw["calibration"]
            raw_skydips = _required(
                raw_calibration, "skydip", "calibration.skydip", name
            )
            # a single entry, without the list
            if not isinstance(raw_skydips, list):
                raw_skydips = [raw_skydips]
            if not raw_skydips:
                raise ValueError(f"{name}: `calibration.skydip` is empty.")

            skydips = []
            for raw_skydip in raw_skydips:
                # an empty entry (`- ` alone) is None in the YAML. A ValueError,
                # not a TypeError, like every other error of the YAML file
                if not isinstance(raw_skydip, str):
                    raise ValueError(  # noqa: TRY004
                        f"{name}: every entry of `calibration.skydip` must be "
                        f"a path, got {raw_skydip!r}."
                    )
                skydips.append(_resolve(raw_skydip, folder))

            raw_calibration["skydip"] = skydips

            # the file of `tolomeo gain`, from the folder of the YAML file
            if "gain" in raw_calibration:
                raw_calibration["gain"] = _load_gain(raw_calibration["gain"], folder)

            calibration = CalibrationConfig(**raw_calibration)

            tau_scan = calibration.tau_scan
            if isinstance(tau_scan, list) and len(tau_scan) != len(specs):
                raise ValueError(
                    f"{name}: `calibration.tau_scan` has "
                    f"{len(calibration.tau_scan)} values, but `scan.tods` has "
                    f"{len(specs)} scans: give one value, or one per scan."
                )

        # the `filtering` field is optional: without it, or empty, the TOD is not
        # filtered; without `steps` no step is run (no default steps)
        raw_filtering = raw.get("filtering")
        if not raw_filtering:
            filtering = None
        else:
            raw_filtering.setdefault("steps", [])
            filtering = FilteringConfig(**raw_filtering)
        if single and filtering is not None:
            for step in filtering.steps:
                if step.type == "common_mode":
                    if step.method in ("mean", "median"):
                        raise ValueError(
                            f"{name}: with one detector the common mode "
                            f"`{step.method}` is the detector itself and removes the "
                            "source too: use `corr` or no common mode."
                        )
                    elif step.method == "corr":
                        _warn(
                            f"{name}: with one detector the common mode `corr` "
                            "removes nothing: the atmosphere stays in the map."
                        )

        # the `destriper` field is optional: without it there is no destriper, and an
        # empty section (`destriper:` alone) means the default values
        destriper = None
        if "destriper" in raw:
            destriper = DestriperConfig(**(raw["destriper"] or {}))

        # the `patch` field is optional: without it the scan is not patched, and an
        # empty section (`patch:` alone) means the default values
        patch = None
        if "patch" in raw:
            patch = PatchConfig(**(raw["patch"] or {}))

        # the `noise` field is optional (uses the default values)
        raw_noise = raw.get("noise") or {}
        noise = NoiseConfig(**raw_noise)

        # the `mapmaking` field is optional (uses the default values)
        raw_mapmaking = raw.get("mapmaking") or {}
        mapmaking = MapMakingConfig(**raw_mapmaking)

        raw_output = _required(raw, "output", "output", name)

        raw_output["path"] = _resolve(
            _required(raw_output, "path", "output.path", name), folder
        )
        if raw_output.get("plot"):
            raw_output["plot"] = _resolve(raw_output["plot"], folder)

        output = MapOutputConfig(**raw_output)

        raw_location = raw.get("location", "srt")
        raw_location = cls._validate_location(raw_location)
        location = (
            None
            if raw_location is None
            else LocationConfig.model_validate(raw_location)
        )

        if comoving is not None and location is None:
            raise ValueError(
                f"{name}: `scan.comoving` needs the position of the telescope for the "
                "ephemerides, but `location` is null: give `srt` or `lon`, `lat` and "
                "`height`."
            )

        if "frequency" in raw:
            raw["frequency"] = _load_frequency(raw["frequency"], folder)

        # the value of the YAML as the field takes it: a float, a BandpassConfig or None
        frequency = TypeAdapter(Frequency | None).validate_python(raw.get("frequency"))

        # read_scan needs the band itself, read from its file
        band = frequency
        if isinstance(frequency, BandpassConfig):
            band = frequency.to_bandpass()

        # the slow part (it reads the data) comes after what does not need it
        scan = read_scan(
            tods=specs,
            beammap=beammap,
            channels=raw_scan.get("channels"),
            frequency=band,
            workers=raw.get("workers", -1),
        )

        # the body still at its position at the middle of the scan, which is also the
        # new `scan.source`: `center: auto` and the masks follow it
        if comoving is not None:
            scan = scan.make_comoving(comoving, location=location.to_earth_location())

        # the `geometry` field is optional (uses the default values)
        raw_geometry = raw.get("geometry") or {}

        center = raw_geometry.get("center") or "auto"
        if isinstance(center, str) and center.lower() == "auto":
            center = scan.source
        else:
            if not isinstance(center, (list, tuple)) or len(center) != 2:
                raise ValueError(
                    f"{name}: `geometry.center` must be `auto` or [ra, dec], "
                    f"got {center!r}."
                )
            # numbers are degrees; "83.6 deg", "5.57 hourangle", ... are converted
            center = tuple(np.deg2rad(_to_unit(c, u.deg)) for c in center)

        raw_geometry["center"] = center

        # nx and ny: both numbers, or both missing / `auto` (fitted to the scan)
        nx = raw_geometry.pop("nx", None)
        ny = raw_geometry.pop("ny", None)
        nx_auto, ny_auto = (v is None or str(v).lower() == "auto" for v in (nx, ny))

        if nx_auto != ny_auto:
            raise ValueError(
                f"{name}: `geometry.nx` and `geometry.ny` must be both numbers "
                "or both `auto`."
            )

        if nx_auto:
            geometry = MapGeometry.from_scan(scan, **raw_geometry)
        else:
            raw_geometry.pop("margin", None)  # used only when nx and ny are auto
            geometry = MapGeometry(nx=nx, ny=ny, **raw_geometry)

        return cls(
            scan=scan,
            location=location,
            geometry=geometry,
            calibration=calibration,
            filtering=filtering,
            destriper=destriper,
            patch=patch,
            noise=noise,
            mapmaking=mapmaking,
            output=output,
            yaml_text=yaml_text,
            workers=raw.get("workers", -1),
            frequency=frequency,
        )

    @classmethod
    def from_yaml(cls: type[MapConfig], path: str | Path) -> MapConfig:
        """
        Read the configuration from a YAML file.

        Relative paths in the file are resolved from its folder; the text of the file is
        kept in ``yaml_text``, to be written in the FITS map. See :meth:`from_dict`.

        Parameters
        ----------
        path : str or :class:`~pathlib.Path`
            The YAML file.

        Returns
        -------
        MapConfig
            The configuration, with the scan already read and the geometry built.

        Raises
        ------
        ValueError
            If the file is empty, or if a section or a key is missing, unknown or not
            valid.
        """
        with open(path, encoding="utf-8") as yaml_file:
            yaml_text = yaml_file.read()

        raw = yaml.safe_load(yaml_text)
        if raw is None:
            raise ValueError(
                f"{path} is empty: it needs at least the `scan` and `output` sections."
            )

        return cls.from_dict(
            raw,
            Path(path).expanduser().resolve().parent,
            name=str(path),
            yaml_text=yaml_text,
        )
