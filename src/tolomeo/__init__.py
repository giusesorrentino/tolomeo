import importlib
import logging
import sys
from typing import TYPE_CHECKING


class _StdoutHandler(logging.StreamHandler):
    """
    ``StreamHandler`` that writes on the current ``sys.stdout``, like ``print``.

    ``StreamHandler(sys.stdout)`` would keep the stream of the moment of the import, and
    miss a later redirection (``contextlib.redirect_stdout``, the capture of pytest).

    A message with ``extra={"progress": fraction}`` (``_lib.messages._log_progress``)
    takes the place of the previous one on the same line, until ``fraction`` is 1. This
    works on a terminal and in a notebook; elsewhere, for example in the log file of a
    job, it is a line like the others.
    """

    _line_open = False  # True after a progress message that has not ended its line

    @property
    def stream(self):
        """The current ``sys.stdout``, looked up at every message."""
        return sys.stdout

    @stream.setter
    def stream(self, value):
        # StreamHandler.__init__ assigns the stream: ignored, it is always sys.stdout
        pass

    def emit(self, record):
        """Write a message, in place if it is a progress one."""
        progress = getattr(record, "progress", None)

        if progress is not None and (sys.stdout.isatty() or "ipykernel" in sys.modules):
            # "\r" goes back to the start of the line, which the message writes over
            self._line_open = progress < 1
            end = "" if self._line_open else "\n"
            self.stream.write("\r" + self.format(record) + end)
            self.flush()
            return

        if self._line_open:
            self.stream.write("\n")
            self._line_open = False
        super().emit(record)


# Progress and timings go to the logger "tolomeo"; every module logs on its child,
# logging.getLogger(__name__). They are shown by default, on stdout and without a
# prefix, like print. Problems the user can fix are warnings (_lib/messages.py), errors
# are exceptions.
logger = logging.getLogger("tolomeo")
_handler = _StdoutHandler()
_handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(_handler)
logger.setLevel(logging.INFO)
# not passed on to the root logger: with a handler there too (logging.basicConfig) every
# message would be printed twice
logger.propagate = False


def debug() -> None:
    """
    Show also the detailed messages of tolomeo (level ``DEBUG``).

    For example the time of every cleaning step and the numbers behind a warning on
    the baseline fits. :func:`info` goes back to the default.
    """
    logger.setLevel(logging.DEBUG)


def info() -> None:
    """
    Show the progress messages of tolomeo (level ``INFO``, the default).

    To see only the warnings: ``logging.getLogger("tolomeo").setLevel("WARNING")``.
    """
    logger.setLevel(logging.INFO)


from . import (
    beammap,
    calibration,
    coordinates,
    instrument,
    io,
    map,
    mapmaking,
    masks,
    processing,
    scan,
    transfer,
)

if TYPE_CHECKING:  # for the editors, which do not run __getattr__
    from . import plotting


def __getattr__(name: str):
    """
    Import ``tolomeo.plotting`` the first time it is used (PEP 562).

    It needs matplotlib, an optional dependency: ``import tolomeo`` works without it,
    and is faster.
    """
    if name == "plotting":
        return importlib.import_module(".plotting", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """The names of the module, with ``plotting`` also before its import."""
    return sorted({*globals(), "plotting"})


__all__ = [
    "beammap",
    "calibration",
    "coordinates",
    "debug",
    "info",
    "instrument",
    "io",
    "map",
    "mapmaking",
    "masks",
    "plotting",
    "processing",
    "scan",
    "transfer",
]
