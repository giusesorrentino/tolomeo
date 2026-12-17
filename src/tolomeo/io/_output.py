"""
What to do with an output file that already exists: the argument ``if_exists`` of the
functions that write files, and the key of the ``output`` sections of the CLI.
"""

from datetime import UTC, datetime
from pathlib import Path

from .._typing import IfExists

__all__ = ["output_path"]

# the numbers of "number" have three digits, so that the files stay in order: past
# _999 the folder needs a clean-up
_MAX_NUMBER = 999


def output_path(
    path: str | Path,
    if_exists: IfExists,
    *,
    now: datetime | None = None,
) -> Path:
    """
    The file to write to instead of ``path``, as ``if_exists`` says.

    If ``path`` does not exist it is returned as it is, whatever ``if_exists``.
    Otherwise:

    * ``"error"``: raise :class:`FileExistsError`;
    * ``"overwrite"``: return ``path``;
    * ``"number"``: add ``_001``, ``_002``, ... before the extension, the first
      number whose file does not exist: ``map.fits`` becomes ``map_001.fits``, or
      ``map_002.fits`` if that exists too;
    * ``"timestamp"``: add ``_YYYYmmdd-HHMMSS``, the time ``now`` in UTC, before the
      extension; raise :class:`FileExistsError` if that file exists as well (two
      files in the same second).

    The tag goes before the last suffix of the name (``path.suffix``), whatever it is:
    ``a.v2.fits`` becomes ``a.v2_001.fits``, and ``map.fits.gz`` becomes
    ``map.fits_001.gz``. The number is always added to ``path`` as it is given: with
    ``map_001.fits`` on disk, ``map_001.fits`` becomes ``map_001_001.fits``. Nothing
    is created on disk.

    Parameters
    ----------
    path : str or :class:`~pathlib.Path`
        The file to write.
    if_exists : {"error", "overwrite", "number", "timestamp"}
        What to do if it exists.
    now : :class:`~datetime.datetime`, optional
        The time of ``"timestamp"``, with its time zone; it is written in UTC.
        Defaults to ``None``: the current time.

    Returns
    -------
    :class:`~pathlib.Path`
        The file to write.

    Raises
    ------
    FileExistsError
        With ``"error"``, if ``path`` exists; with ``"timestamp"``, if the file with
        the time exists.
    RuntimeError
        With ``"number"``, if the files up to ``_999`` all exist: the folder needs a
        clean-up.
    """
    path = Path(path)

    # a free name, or one to replace, is kept as it is
    if not path.exists() or if_exists == "overwrite":
        return path

    if if_exists == "error":
        raise FileExistsError(
            f"{path} already exists: pass `if_exists` 'overwrite', 'number' or "
            "'timestamp' to write anyway."
        )

    if if_exists == "number":
        # the first free number; the return ends the loop
        for number in range(1, _MAX_NUMBER + 1):
            candidate = path.with_name(f"{path.stem}_{number:03d}{path.suffix}")
            if not candidate.exists():
                return candidate
        raise RuntimeError(
            f"{path.name} and its copies up to _{_MAX_NUMBER} all exist: clean up "
            f"{path.parent}."
        )

    # "timestamp": a single name, with the time in UTC
    if now is None:
        now = datetime.now(UTC)
    stamp = now.astimezone(UTC).strftime("%Y%m%d-%H%M%S")
    candidate = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
    if candidate.exists():
        raise FileExistsError(
            f"{candidate} already exists: two files in the same second."
        )
    return candidate
