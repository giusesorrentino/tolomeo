import argparse
import logging
import sys
import traceback
import warnings
from pathlib import Path

from yaml import YAMLError

from .gain_config import GainConfig
from .gain_pipeline import GainPipeline
from .map_config import MapConfig
from .map_pipeline import MapPipeline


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
        "config", type=Path, help="Path to the YAML file of the calibration."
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
    and, with ``output.gain`` in the YAML file, writes the file of the gain (see
    :class:`~tolomeo._cli.gain_pipeline.GainPipeline`).

    Parameters
    ----------
    args : :class:`argparse.Namespace`
        The parsed command line: ``args.config`` is the path to the YAML file of the
        calibration and ``args.verbose`` whether to show the traceback of an error.

    Returns
    -------
    int
        The exit code: 0 if the gain was measured (and written), 2 if the
        configuration cannot be read, 1 if the measurement or the writing fails.
    """
    try:
        config = GainConfig.from_yaml(args.config)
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


def _report(error: Exception, *, verbose: bool) -> None:
    """Print ``ERROR: <message>`` on stderr, after the traceback if ``verbose``."""
    if verbose:
        traceback.print_exception(error)
    print(f"ERROR: {error}", file=sys.stderr)


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    """Print a warning as ``WARNING: <message>`` on stderr (see ``main``)."""
    print(f"WARNING: {message}", file=sys.stderr)
