import argparse
import logging
import sys
import traceback
import warnings
from pathlib import Path
from typing import get_args

from yaml import YAMLError

from .._typing import IfExists
from .gain import GainConfig, GainPipeline
from .map import MapConfig, MapPipeline


def main(argv: list[str] | None = None) -> int:
    """
    Run the command ``tolomeo``: read the subcommand and run it.

    ``tolomeo map map.yaml`` makes a map, ``tolomeo gain gain.yaml`` measures the
    antenna gain on a calibrator. The progress messages are shown by default; ``-v``,
    written after the subcommand, adds the detailed ones and the traceback of an
    error, ``-q`` leaves only the warnings and the errors.

    Parameters
    ----------
    argv : list of str, optional
        The words after ``tolomeo``; None reads them from the command line.

    Returns
    -------
    int
        The exit code of the subcommand (see :func:`_map` and :func:`_gain`). A
        command line that cannot be read exits with 2, from ``argparse``.
    """
    args = _parser().parse_args(argv)

    # the progress messages are on the logger of the package, at INFO by default
    if args.verbose:
        logging.getLogger("tolomeo").setLevel(logging.DEBUG)
    elif args.quiet:
        logging.getLogger("tolomeo").setLevel(logging.WARNING)

    # a warning on one line, like the errors: the file and line of the code that issued
    # it mean nothing to the user of the command
    warnings.showwarning = _show_warning

    # the function of each subcommand, by the name that the user wrote
    commands = {"map": _map, "gain": _gain}
    return commands[args.command](args)


def _parser() -> argparse.ArgumentParser:
    """
    The parser of the command line.

    Two subcommands, ``map`` and ``gain``, each with the path to its YAML file and
    the options ``-v`` and ``-q``, written after the name of the subcommand.
    """
    # the options shared by the subcommands, given to each of them with `parents`.
    # add_help=False: every parser adds its own -h, and two would clash
    common = argparse.ArgumentParser(add_help=False)
    verbosity = common.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show also the detailed messages and, on an error, the traceback.",
    )
    verbosity.add_argument(
        "-q", "--quiet", action="store_true", help="Show only warnings and errors."
    )

    parser = argparse.ArgumentParser(
        prog="tolomeo", description="Maps and calibration of MISTRAL data."
    )
    # the name of the subcommand goes in args.command; without one it is an error
    subcommands = parser.add_subparsers(dest="command", required=True)

    map_parser = subcommands.add_parser(
        "map",
        parents=[common],
        help="Make a map from a YAML configuration.",
        description="Make a map from a YAML configuration.",
    )
    map_parser.add_argument(
        "config", type=Path, help="Path to the YAML file of the map."
    )

    gain_parser = subcommands.add_parser(
        "gain",
        parents=[common],
        help="Measure the antenna gain on a calibrator.",
        description="Measure the antenna gain on the map of a calibrator.",
    )
    gain_parser.add_argument(
        "input",
        type=Path,
        help="YAML file of the calibration, or FITS map of the calibrator with the "
        "options below.",
    )
    # with a FITS map: the keys of the YAML file as options. The values stay strings,
    # converted with their unit by GainConfig as in the YAML file ("20 arcsec")
    source = gain_parser.add_argument_group(
        "calibrator", "With a FITS map instead of a YAML file."
    )
    source.add_argument("--body", help="A planet, as mars or uranus.")
    source.add_argument("--flux", help="Flux density of a source, in Jy.")
    source.add_argument("--flux-error", help="Error of --flux, in Jy.")
    source.add_argument(
        "--diameter",
        help="Diameter of the source of --flux, a uniform disc, in arcsec.",
    )
    source.add_argument("--name", help="Name of the source of --flux.")
    source.add_argument(
        "--t-b", dest="t_b", help="Brightness temperature of the planet, in K."
    )
    source.add_argument("--t-b-error", dest="t_b_error", help="Error of --t-b, in K.")
    source.add_argument(
        "--spectral-index",
        dest="spectral_index",
        help="Spectral index of --flux, with --bandpass: --flux is at the center.",
    )
    band = source.add_mutually_exclusive_group()
    band.add_argument("--frequency", help="Frequency, in GHz (default 89.39).")
    band.add_argument("--bandpass", type=Path, help="File of the passband instead.")
    source.add_argument(
        "--throughput-exponent",
        dest="throughput_exponent",
        help="Exponent of the throughput of --bandpass (default -2).",
    )
    source.add_argument("--mjd", help="MJD of the observation (default: MJD-OBS).")
    source.add_argument("--fwhm", help="Starting FWHM of the beam, in arcsec.")
    source.add_argument(
        "--radius", help="Half side of the square in the fit, in arcsec."
    )
    source.add_argument("--output", type=Path, help="YAML file of the gain to write.")
    source.add_argument(
        "--if-exists",
        choices=get_args(IfExists),
        help="What to do if the file of --output exists (default error).",
    )

    return parser


def _map(args: argparse.Namespace) -> int:
    """
    Run the subcommand ``tolomeo map``: read the YAML file, make the map and write it.

    Parameters
    ----------
    args : :class:`argparse.Namespace`
        The parsed command line: ``args.config`` is the path to the YAML file of the
        map and ``args.verbose`` whether to show the traceback of an error.

    Returns
    -------
    int
        The exit code: 0 if the map was written, 2 if the configuration cannot be
        read, 1 if making the map fails.
    """
    try:
        config = MapConfig.from_yaml(args.config)
    except (ValueError, YAMLError, FileNotFoundError, NotADirectoryError) as e:
        _report(e, verbose=args.verbose)
        return 2

    try:
        MapPipeline(config).run()
    except Exception as e:  # noqa: BLE001  any failure of the run: message and exit code 1
        _report(e, verbose=args.verbose)
        return 1

    return 0


def _gain(args: argparse.Namespace) -> int:
    """
    Run the subcommand ``tolomeo gain``: measure the antenna gain on a calibrator.

    It prints the summary of the result (the gain, the source, the beam and the fit)
    and, with ``output.gain`` in the YAML file or ``--output``, writes the file of the
    gain (see :class:`~tolomeo._cli.gain.pipeline.GainPipeline`).

    Parameters
    ----------
    args : :class:`argparse.Namespace`
        The parsed command line: ``args.input`` is the YAML file of the calibration,
        or the FITS map of the calibrator with the options of the calibrator (see
        :func:`_gain_config`), and ``args.verbose`` whether to show the traceback of
        an error.

    Returns
    -------
    int
        The exit code: 0 if the gain was measured (and written), 2 if the
        configuration cannot be read, 1 if the measurement or the writing fails.
    """
    try:
        config = _gain_config(args)
    except (ValueError, YAMLError, FileNotFoundError, NotADirectoryError) as e:
        _report(e, verbose=args.verbose)
        return 2

    try:
        gain = GainPipeline(config).run()
        print(gain)
    except Exception as e:  # noqa: BLE001  any failure of the run: message and exit code 1
        _report(e, verbose=args.verbose)
        return 1

    return 0


def _gain_config(args: argparse.Namespace) -> GainConfig:
    """
    The configuration of ``tolomeo gain``, from its YAML file or from the options.

    * ``args.input`` is a ``.yaml`` or ``.yml`` file:
      :meth:`GainConfig.from_yaml <tolomeo._cli.gain.config.GainConfig.from_yaml>`.
      The options of the calibrator (``--body``, ``--flux``, ...) are refused, so
      that the YAML file alone describes the measurement and repeats it.
    * Otherwise ``args.input`` is the FITS map of the calibrator, and the options
      build the same configuration: ``source`` from ``--body``, ``--flux``,
      ``--flux-error``, ``--diameter``, ``--name``, ``--t-b``, ``--t-b-error`` and
      ``--spectral-index``; ``fit`` from ``--fwhm`` and ``--radius``; ``output`` from
      ``--output`` and ``--if-exists``; ``frequency`` from ``--frequency``, or from
      ``--bandpass`` and ``--throughput-exponent`` as the mapping ``path`` and
      ``throughput_exponent``; ``mjd`` from ``--mjd``. An option that is
      not given takes the default of the configuration, and a value with a unit
      (``"20 arcsec"``) is converted as in the YAML file. A relative path is relative
      to the directory where ``tolomeo`` is launched.

    Parameters
    ----------
    args : :class:`argparse.Namespace`
        The parsed command line of ``tolomeo gain``.

    Returns
    -------
    :class:`~tolomeo._cli.gain.config.GainConfig`
        The validated configuration.

    Raises
    ------
    ValueError
        If options of the calibrator come with a YAML file, or if the configuration
        is not valid (a :class:`~pydantic.ValidationError` is a ``ValueError``).
    FileNotFoundError
        If the YAML file does not exist.
    yaml.YAMLError
        If the YAML file cannot be read.
    """
    options = vars(args)

    source_names = (
        "body",
        "t_b",
        "t_b_error",
        "flux",
        "flux_error",
        "diameter",
        "name",
        "spectral_index",
    )
    fit_names = ("fwhm", "radius")
    top_names = ("frequency", "mjd")

    if args.input.suffix.lower() in (".yaml", ".yml"):
        names = (
            source_names
            + fit_names
            + top_names
            + ("output", "if_exists", "bandpass", "throughput_exponent")
        )
        given = [name for name in names if options[name] is not None]
        if given:
            flags = ", ".join("--" + name.replace("_", "-") for name in given)
            raise ValueError(
                f"{args.input}: {flags} only go with a FITS map: with a YAML file, "
                "write them in the file."
            )
        return GainConfig.from_yaml(args.input)

    source = {name: options[name] for name in source_names if options[name] is not None}
    fit = {name: options[name] for name in fit_names if options[name] is not None}
    top = {name: options[name] for name in top_names if options[name] is not None}

    raw = {"map": args.input.expanduser().resolve(), "source": source, "fit": fit}
    raw.update(top)

    if args.bandpass is not None:
        band = {"path": args.bandpass.expanduser().resolve()}
        if args.throughput_exponent is not None:
            band["throughput_exponent"] = args.throughput_exponent
        raw["frequency"] = band
    elif args.throughput_exponent is not None:
        raise ValueError(
            "--throughput-exponent is the one of the passband of --bandpass: give "
            "--bandpass too."
        )

    output = {}
    if args.output is not None:
        output["gain"] = args.output.expanduser().resolve()
    if args.if_exists is not None:
        output["if_exists"] = args.if_exists
    raw["output"] = output

    return GainConfig(**raw)


def _report(error: Exception, *, verbose: bool) -> None:
    """Print ``ERROR: <message>`` on stderr, after the traceback if ``verbose``."""
    if verbose:
        traceback.print_exception(error)
    print(f"ERROR: {error}", file=sys.stderr)


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    """Print a warning as ``WARNING: <message>`` on stderr (see ``main``)."""
    print(f"WARNING: {message}", file=sys.stderr)
