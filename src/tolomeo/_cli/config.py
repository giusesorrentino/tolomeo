"""
Configuration of the command line: the YAML file that ``tolomeo`` reads.

The sections follow the pipeline ``read_scan -> process_tod -> Scan.patch ->
MapGeometry -> estimate_inverse_noise -> gls_map -> write_map``; each key is an argument
of one of those functions. Only ``scan`` and ``output`` are required.

Example::

    scan:
      tod_dirs:                      # one or more scans, mapped together
        - path: ~/Developer/ROMA_DATA/JUPITER/20241214-204624-MISTRAL-JUPITER_TY-2.5_TZ-7
          ra_offset: 0.0             # arcsec, added to the boresight (optional)
          dec_offset: 0.0
        # a plain string is also accepted:
        # - ~/Developer/ROMA_DATA/JUPITER/another_scan
      beammap: ~/Developer/ROMA_DATA/JUPITER/chp_offset_rel8_14DEC24_matteo.dat

    geometry:                        # MapGeometry
      nx: 384
      ny: 384
      pixel_size: 4.0                # arcsec
      projection: sin                # sin | tan | zea
      center: auto                   # auto = the FITS headers, or [ra, dec] in degrees

    calibration:                     # optional, applied before `filtering`
      skydip_dir:                    # GAIN_CAL directories, single FITS files or both,
        - ~/Developer/ROMA_DATA/JUPITER/CAL  # of the same night; one path without the
                                     #   list is also accepted
      T_atm: 267.0                   # K
      tau_atm: 0.16                  # zenith opacity
      correct_opacity: true          # also divide by exp(-tau_atm * airmass)
      gain: 28 mK/Jy                 # optional, for an output.unit in Jy/beam: K/Jy, a
                                     #   string with a unit, or a mapping with `value`,
                                     #   `stat_error`, `model_error` and `calibrator`

    filtering:                       # FilteringConfig, same keys as in its own YAML
      mask:
        type: radius
        radius: 3.5                  # arcmin
      steps:
        - type: baseline
        - type: common_mode

    patch:                           # optional, after `filtering`: Scan.patch; `patch:`
      mode: constrained              #   alone uses the defaults. constrained | spline
      where: both                    # gap | flag | both; default gap
      side: previous                 # previous | next: the subscan the new samples join
      seed: 0                        # seed of the noise of the fill
      mask:                          # optional, out of the spectrum of the fill (not
                                     #   used by spline); default: the mask of filtering
        type: radius
        radius: 3.5                  # arcmin

    noise:                           # arguments of estimate_inverse_noise
      nperseg: 8192                  # samples per block (even); optional, default: auto
      leave_one_out: false           # optional, default true: the source out without a
                                     #   mask; false to use the mask below
      mask:                          # optional, with leave_one_out false; default: the
                                     #   mask of filtering
        type: radius
        radius: 3.5                  # arcmin
      filters:                       # optional: filters of the inverse spectra, not of the TOD
        - type: bandpass             # lowpass | highpass | bandpass, as in `filtering`
          f_lower: 0.1               # Hz
          f_upper: 30
          order: 2

    mapmaking:                       # arguments of gls_map
      solver: cg                     # cg | minres
      residual_norm: plain           # plain | preconditioned | m_inverse
      tol: 1.0e-3
      maxiter: 300
      min_hits_frac: 0.1             # optional: only pixels with >= 0.1 * max hits
      workers: -1                    # -1 = all the cores

    output:
      path: jupiter.fits             # FITS map (SCI) and hits (HITS)
      overwrite: false
      header:                        # more FITS keywords. OBJECT is the SOURCE of the
        OBJECT: Jupiter              #   FITS files: set it only to replace it
      plot: jupiter.png              # optional
      unit: mJy/beam                 # optional: unit of the map (default: the one of the
                                     #   TOD, K after `calibration`); Jy/beam needs
                                     #   `calibration.gain`

Every relative path of the file is relative to the folder of the YAML file, not to the
directory where ``tolomeo`` is launched.

Units: the name of a key never carries a unit. A key with a physical dimension has an
implicit unit (written in the comments above: arcsec for ``pixel_size`` and the offsets,
arcmin for ``radius``, degrees for ``center``, kelvin for ``T_atm``, Hz for the
frequencies of the filters). A plain number is in that unit; a string with a number and a
unit, separated by a space, is converted to it with :mod:`astropy.units`. These lines are
the same::

    pixel_size: 4.0
    pixel_size: 4 arcsec
    pixel_size: 0.0666667 arcmin
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Self

import astropy.units as u
import yaml
from numpy import deg2rad
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .._lib.gain import GainInfo, _gain_info
from .._lib.units import (
    Arcsec,
    GHz,
    Jansky,
    Kelvin,
    _conversion_factor,
    _is_flux_per_beam,
    _to_unit,
)
from .._typing import ResidualNorm, SolarSystemBody, Solver
from ..io import read_scan
from ..io._map import check_fits_suffix
from ..map import MapGeometry
from ..masks._masks import Mask
from ..processing import FilteringConfig, FrequencyFilter
from ..tod import Scan, ScanSpec


def _resolve(p: str, base: Path) -> Path:
    return (base / Path(p).expanduser()).resolve()


def _required(section: Any, key: str, name: str, yaml_path: str | Path) -> Any:
    """
    Return ``section[key]``; if it is missing or empty, raise a ``ValueError``
    that names the key (``name``, as written in the YAML) and the file.
    """
    if not isinstance(section, dict) or section.get(key) is None:
        raise ValueError(f"{yaml_path}: `{name}` is missing or empty.")
    return section[key]


def _check_keys(
    section: dict, known: set[str], name: str | None, yaml_path: str | Path
) -> None:
    """
    Raise a ``ValueError`` if ``section`` has a key not in ``known``.

    For the parts of the YAML that are read key by key, and not by a model that
    forbids unknown keys: there a misspelled key would be ignored. ``name`` is the
    part, as written in the YAML, or None for the sections of the file.
    """
    unknown = sorted(set(section) - known)
    if unknown:
        what = "sections" if name is None else f"keys in `{name}`"
        listed = ", ".join(f"`{key}`" for key in unknown)
        allowed = ", ".join(f"`{key}`" for key in sorted(known))
        raise ValueError(
            f"{yaml_path}: unknown {what}: {listed}; the accepted ones are {allowed}."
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
    ``filtering.mask``; without it the mask of ``filtering`` is used. ``background``
    and ``cross_spectra`` are not exposed yet; the threads are ``mapmaking.workers``.

    ``leave_one_out`` removes the source from the TOD of the spectra with the binned
    map of the other half of the scans, instead of a mask (see
    ``estimate_inverse_noise``). It excludes ``mask``, and the mask of ``filtering``
    is not used either. With a single scan it cannot be done: a warning says so and
    the spectra are estimated without a mask. Defaults to ``true``.
    """

    model_config = ConfigDict(extra="forbid")

    nperseg: int | None = Field(default=None, ge=2)  # None: chosen automatically
    filters: list[FrequencyFilter] = Field(default_factory=list)
    mask: Mask | None = None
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


class MapMakingConfig(BaseModel):
    """
    The solver (arguments of ``gls_map``).

    ``solver``, ``residual_norm``, ``tol``, ``maxiter`` and ``min_hits_frac`` have the
    meaning and the defaults of ``gls_map``. ``workers`` follows the convention of
    ``gls_map``: None is one thread, -1 is all the cores; ``estimate_inverse_noise``
    uses it too. ``initial_map`` is not exposed yet.
    """

    model_config = ConfigDict(extra="forbid")

    solver: Solver = "cg"
    residual_norm: ResidualNorm = "plain"
    tol: float = Field(default=1e-3, gt=0)
    maxiter: int = Field(default=300, gt=0)
    min_hits_frac: float | None = Field(default=None, ge=0, lt=1)
    workers: int | None = -1


class CalibrationConfig(BaseModel):
    """
    The skydip calibration (``skydip_responsivity`` and ``antenna_temperature``).

    Attributes
    ----------
    skydip_dir : list of :class:`~pathlib.Path`
        Directories with the ``GAIN_CAL`` FITS files, single FITS files, or both (see
        ``read_skydip``); a single path becomes a list of one. They should come from
        the same night: the responsivity is the median over all their skydips, and it
        changes by tens of percent from one night to another.
    T_atm : float
        Temperature of the atmosphere. A number is in kelvin; ``"267 K"`` or an
        :class:`~astropy.units.Quantity` is converted to kelvin. Defaults to ``267``.
    tau_atm : float
        Zenith opacity of the atmosphere. Defaults to ``0.16``.
    correct_opacity : bool
        If True the signal is also divided by ``exp(-tau_atm * airmass)``, so that the
        map is the temperature of the source above the atmosphere; if False only by
        the responsivity. Defaults to ``True``.
    gain : :class:`~tolomeo.calibration.GainInfo`, optional
        Antenna gain that converts the map to a flux density per beam, used only with
        an ``output.unit`` in Jy/beam. A number is in K/Jy; a string has a unit
        (``"28 mK/Jy"``); a mapping has ``value`` and, if known, ``stat_error``,
        ``model_error`` and ``calibrator``, written in the FITS header. It must come
        from a calibrator mapped with the same calibration, the same
        ``correct_opacity`` above all (with and without it the maps differ by
        ``exp(-tau_atm * airmass)``), and from the same session: at 90 GHz the gain of
        SRT changes from one session to another. Defaults to ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    skydip_dir: list[Path] = Field(min_length=1)
    T_atm: Kelvin = Field(default=267.0, gt=0)  # implicit unit: kelvin
    tau_atm: float = Field(default=0.16, ge=0)
    correct_opacity: bool = True
    gain: GainInfo | None = None

    @field_validator("skydip_dir", mode="before")
    @classmethod
    def _one_or_more(cls, skydip_dir: Any) -> Any:
        """Turn a single path into a list of one."""
        return skydip_dir if isinstance(skydip_dir, list | tuple) else [skydip_dir]

    @field_validator("gain", mode="before")
    @classmethod
    def _validate_gain(cls, gain: Any) -> Any:
        try:
            return gain if isinstance(gain, dict) else _gain_info(gain)
        except TypeError as error:
            raise ValueError(
                "`calibration.gain` must be a number in K/Jy, a string with a unit "
                "('28 mK/Jy') or a mapping with `value` and, optionally, `stat_error`, "
                f"`model_error` and `calibrator`: {error}"
            ) from None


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
    ``Scan.patch``); without it the mask of ``filtering`` is used. The fill is still
    consistent with all the known samples, the source included. With ``spline`` no
    spectrum is estimated, so the mask is not built, and ``patch.mask`` gives a
    warning. The threads are ``mapmaking.workers``. Without the section the scan is
    not patched; ``patch:`` alone uses the defaults: ``constrained``, ``gap``,
    ``previous``, ``0`` and no mask of its own.
    """

    model_config = ConfigDict(extra="forbid")

    mode: Literal["constrained", "spline"] = "constrained"
    where: Literal["gap", "flag", "both"] = "gap"
    side: Literal["previous", "next"] = "previous"
    seed: int | None = 0
    mask: Mask | None = None


class OutputConfig(BaseModel):
    """
    Where the results go.

    Attributes
    ----------
    path : :class:`~pathlib.Path`
        FITS file of the map (see ``write_map`` for the accepted suffixes).
    overwrite : bool
        Replace ``path`` if it exists.
    header : dict
        More FITS keywords, written to both HDUs (``extra_header`` of ``write_map``).
    plot : :class:`~pathlib.Path`, optional
        Image of the map (``plot_map`` with its defaults); no image if None.
    unit : str, optional
        Unit of the saved map, as a FITS unit string (``"mK"``, ``"mJy/beam"``):
        :meth:`MapResult.to <tolomeo.map.MapResult.to>` converts it after the
        mapmaking. A temperature needs a ``calibration`` section, a flux density per
        beam also ``calibration.gain``; :class:`RunConfig` checks it when the file is
        read. None keeps the unit of the TOD: rad, or K with the calibration.
    """

    model_config = ConfigDict(extra="forbid")

    path: Path
    overwrite: bool = False
    header: dict[str, str | int | float | bool] = Field(default_factory=dict)
    plot: Path | None = None
    unit: str | None = None

    @field_validator("path")
    @classmethod
    def _fits_suffix(cls, path: Path) -> Path:
        """Refuse a suffix that ``write_map`` would refuse, now and not after the run."""
        check_fits_suffix(path)
        return path


class RunConfig(BaseModel):
    """
    The whole YAML file, read with :meth:`from_yaml`.

    Every section is a field, with the arguments of one step of the pipeline: only
    ``scan`` and ``output`` are required. An unknown key is an error, inside a section
    and at the top level, so that a typo does not go unnoticed; a section with an old
    name (``cleaning``, ``gls``) raises with its new one. A relative path in the file is
    resolved from the folder of the YAML file, not from the directory where ``tolomeo``
    is launched.
    """

    model_config = ConfigDict(extra="forbid")

    scan: Scan
    output: OutputConfig
    geometry: MapGeometry
    calibration: CalibrationConfig | None = None
    filtering: FilteringConfig = Field(default_factory=FilteringConfig)
    patch: PatchConfig | None = None
    noise: NoiseConfig = Field(default_factory=NoiseConfig)
    mapmaking: MapMakingConfig = Field(default_factory=MapMakingConfig)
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
        value = None if gain is None else gain.value
        _conversion_factor(start, self.output.unit, gain=value)

        return self

    @classmethod
    def from_yaml(cls: type[RunConfig], path: str | Path) -> RunConfig:
        YAML_FOLDER = Path(path).expanduser().resolve().parent

        with open(path) as yaml_file:
            yaml_text = yaml_file.read()
            raw = yaml.safe_load(yaml_text)
            if raw is None:
                raise ValueError(
                    f"{path} is empty: it needs at least the `scan` and `output` sections."
                )

            if "cleaning" in raw:
                raise ValueError(
                    f"{path}: the `cleaning` section is now called `filtering`."
                )
            if "gls" in raw:
                raise ValueError(
                    f"{path}: the `gls` section is now called `mapmaking`."
                )

            # a section that is not a field would be ignored: a typo in its name must
            # not go unnoticed
            _check_keys(raw, set(cls.model_fields) - {"yaml_text"}, None, path)

            # old keys: n_freqs is now nperseg = 2 * (n_freqs - 1), in `noise`
            for section in ("mapmaking", "noise"):
                if isinstance(raw.get(section), dict) and "n_freqs" in raw[section]:
                    raise ValueError(
                        f"{path}: `{section}.n_freqs` is now `noise.nperseg`, "
                        "with nperseg = 2 * (n_freqs - 1) (4097 -> 8192)."
                    )

            raw_scan = _required(raw, "scan", "scan", path)
            _check_keys(raw_scan, {"tod_dirs", "beammap", "channels"}, "scan", path)
            raw_specs = _required(raw_scan, "tod_dirs", "scan.tod_dirs", path)
            if not isinstance(raw_specs, list):  # a single entry, without the list
                raw_specs = [raw_specs]

            specs = []
            for raw_spec in raw_specs:
                if isinstance(raw_spec, str):
                    raw_spec = {"path": raw_spec}
                _check_keys(
                    raw_spec,
                    {"path", "ra_offset", "dec_offset"},
                    "scan.tod_dirs[]",
                    path,
                )
                tod_path = _resolve(
                    _required(raw_spec, "path", "scan.tod_dirs[].path", path),
                    YAML_FOLDER,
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

            beammap = _resolve(
                _required(raw_scan, "beammap", "scan.beammap", path), YAML_FOLDER
            )

            # the `calibration` field is optional (without it: no calibration)
            calibration = None
            if raw.get("calibration"):
                raw_calibration = raw["calibration"]
                raw_skydip_dirs = _required(
                    raw_calibration, "skydip_dir", "calibration.skydip_dir", path
                )
                # a single entry, without the list
                if not isinstance(raw_skydip_dirs, list):
                    raw_skydip_dirs = [raw_skydip_dirs]
                if not raw_skydip_dirs:
                    raise ValueError(f"{path}: `calibration.skydip_dir` is empty.")

                skydip_dirs = []
                for raw_skydip_dir in raw_skydip_dirs:
                    # an empty entry (`- ` alone) is None in the YAML. A ValueError,
                    # not a TypeError, like every other error of the YAML file
                    if not isinstance(raw_skydip_dir, str):
                        raise ValueError(  # noqa: TRY004
                            f"{path}: every entry of `calibration.skydip_dir` must be "
                            f"a path, got {raw_skydip_dir!r}."
                        )
                    skydip_dirs.append(_resolve(raw_skydip_dir, YAML_FOLDER))

                raw_calibration["skydip_dir"] = skydip_dirs
                calibration = CalibrationConfig(**raw_calibration)

            # the `filtering` field is optional (uses the default values)
            raw_filtering = raw.get("filtering") or {}
            filtering = FilteringConfig(**raw_filtering)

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

            raw_output = _required(raw, "output", "output", path)

            raw_output["path"] = _resolve(
                _required(raw_output, "path", "output.path", path), YAML_FOLDER
            )
            if raw_output.get("plot"):
                raw_output["plot"] = _resolve(raw_output["plot"], YAML_FOLDER)

            output = OutputConfig(**raw_output)

            # the slow part (it reads the data) comes after what does not need it
            scan = read_scan(
                tod_dirs=specs, beammap_path=beammap, channels=raw_scan.get("channels")
            )

            # the `geometry` field is optional (uses the default values)
            raw_geometry = raw.get("geometry") or {}

            center = raw_geometry.get("center") or "auto"
            if isinstance(center, str) and center.lower() == "auto":
                center = scan.source
            else:
                if not isinstance(center, (list, tuple)) or len(center) != 2:
                    raise ValueError(
                        f"{path}: `geometry.center` must be `auto` or [ra, dec], "
                        f"got {center!r}."
                    )
                # numbers are degrees; "83.6 deg", "5.57 hourangle", ... are converted
                center = tuple(deg2rad(_to_unit(c, u.deg)) for c in center)

            raw_geometry["center"] = center

            # nx and ny: both numbers, or both missing / `auto` (fitted to the scan)
            nx = raw_geometry.pop("nx", None)
            ny = raw_geometry.pop("ny", None)
            nx_auto, ny_auto = (v is None or str(v).lower() == "auto" for v in (nx, ny))

            if nx_auto != ny_auto:
                raise ValueError(
                    f"{path}: `geometry.nx` and `geometry.ny` must be both numbers "
                    "or both `auto`."
                )

            if nx_auto:
                geometry = MapGeometry.from_scan(scan, **raw_geometry)
            else:
                raw_geometry.pop("margin", None)  # used only when nx and ny are auto
                geometry = MapGeometry(nx=nx, ny=ny, **raw_geometry)

        return cls(
            scan=scan,
            geometry=geometry,
            calibration=calibration,
            filtering=filtering,
            patch=patch,
            noise=noise,
            mapmaking=mapmaking,
            output=output,
            yaml_text=yaml_text,
        )


# -----------------------------------------------------------------------------
# tolomeo gain
# -----------------------------------------------------------------------------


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
    """

    model_config = ConfigDict(extra="forbid")

    body: SolarSystemBody | None = None
    t_b: Kelvin | None = Field(default=None, gt=0)
    t_b_error: Kelvin | None = Field(default=None, ge=0)
    flux: Jansky | None = Field(default=None, gt=0)
    diameter: Arcsec | None = Field(default=None, ge=0)
    name: str | None = None

    @model_validator(mode="after")
    def _body_or_flux(self) -> Self:
        """
        Refuse a source that is not one of the two kinds.

        * Neither ``body`` nor ``flux``, or both: exactly one is needed.
        * ``t_b`` or ``t_b_error`` without ``body``: they belong to a planet.
        * ``name`` with ``body``: the name of a planet is ``body``.
        * ``diameter`` with ``body``: the diameter of a planet comes from its
          ephemeris.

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
        return self


class FitConfig(BaseModel):
    """
    Options of the fit of the map of the calibrator (``fwhm`` and ``fit_radius`` of
    :func:`~tolomeo.calibration.antenna_gain`).

    Attributes
    ----------
    fwhm : float
        Expected FWHM of the beam, the starting point of the fit; the fitted ones
        must stay between 0.4 and 2.5 times it. A number is in arcsec;
        ``"0.3 arcmin"`` is converted to arcsec. Defaults to ``12``.
    radius : float, optional
        Half side of the square of the map in the fit. A number is in arcsec.
        Defaults to ``None``: half the diameter of the source plus three times
        ``fwhm``, which holds the source and its beam.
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
        YAML file with the gain and where it comes from, which ``tolomeo run`` can
        read. Defaults to ``None``: the gain is only printed.
    overwrite : bool
        Replace ``gain`` if it exists. Defaults to ``False``.
    """

    model_config = ConfigDict(extra="forbid")

    gain: Path | None = None
    overwrite: bool = False


class GainConfig(BaseModel):
    """
    The whole YAML file of ``tolomeo gain``: the antenna gain from the map of a
    calibrator.

    Attributes
    ----------
    map : :class:`~pathlib.Path`
        FITS map of the calibrator in a temperature, as written by ``tolomeo run``
        with a ``calibration`` section.
    source : SourceConfig
        The calibrator.
    frequency : float
        Frequency of the observation, for the flux density of a planet. A number is
        in GHz; ``"90 GHz"`` or an :class:`~astropy.units.Quantity` is converted to
        GHz. Defaults to ``90``.
    mjd : float, optional
        Modified Julian date of the observation, for the ephemeris of a planet.
        Defaults to ``None``: the one of the map (``MapResult.mjd``, ``MJD-OBS`` in its
        header), the MJD of its first sample.
    fit : FitConfig
        Options of the fit. Defaults to those of :class:`FitConfig`.
    output : GainOutputConfig
        Where the results go. Defaults to those of :class:`GainOutputConfig`: the
        gain is only printed.
    """

    model_config = ConfigDict(extra="forbid")

    map: Path
    source: SourceConfig
    frequency: GHz = Field(default=90.0, gt=0)
    mjd: float | None = None
    fit: FitConfig = Field(default_factory=FitConfig)
    output: GainOutputConfig = Field(default_factory=GainOutputConfig)

    @classmethod
    def from_yaml(cls: type[GainConfig], path: str | Path) -> GainConfig:
        """
        Read the YAML file of ``tolomeo gain``.

        A relative path in the file (``map`` and ``output.gain``) is resolved from the
        folder of the YAML file, not from the directory where ``tolomeo`` is launched,
        as in :meth:`RunConfig.from_yaml`. An unknown key is an error, at every level,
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
            If the file is empty, if ``map`` is missing, or if a key or a value is not
            valid (a :class:`~pydantic.ValidationError` is a ``ValueError``).
        yaml.YAMLError
            If the file is not valid YAML.
        """
        YAML_FOLDER = Path(path).expanduser().resolve().parent

        with open(path) as yaml_file:
            raw = yaml.safe_load(yaml_file)
        if raw is None:
            raise ValueError(
                f"{path} is empty: it needs at least the `map` and `source` sections."
            )

        raw["map"] = _resolve(_required(raw, "map", "map", path), YAML_FOLDER)

        # `output` is optional, and so is the file of the gain in it
        if raw.get("output"):
            raw_output = raw["output"]
            if raw_output.get("gain"):
                raw_output["gain"] = _resolve(raw_output["gain"], YAML_FOLDER)

        return cls(**raw)
