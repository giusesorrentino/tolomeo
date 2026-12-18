from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from os import cpu_count
from pathlib import Path
from typing import NamedTuple

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray

from .._lib.messages import _warn
from ._scan import _read_angle, _read_channel_ids

__all__ = ["SkyDip", "read_skydip"]

# a file with fewer valid samples is skipped (as in the skydip of mistral2roma)
_MIN_SAMPLES = 20


class SkyDip(NamedTuple):
    """
    Valid samples of one skydip FITS file.

    ``el`` and ``signal`` have the same number of rows, and ``signal`` one column per
    entry of ``channel_ids``.
    """

    el: NDArray[np.float64]  # (n_samples,), radians
    signal: NDArray[np.float64]  # (n_samples, n_det), raw units
    channel_ids: NDArray[np.int64]  # (n_det,), ids of the columns of signal, sorted


def read_skydip(skydip: str | Path | Sequence[str | Path]) -> list[SkyDip]:
    """
    Read the skydip FITS files of one or more directories, or single files.

    Parameters
    ----------
    skydip : str, :class:`~pathlib.Path` or sequence of them
        Directories with the ``GAIN_CAL`` FITS files, paths of single FITS files, or a
        mix of the two. A directory gives all its FITS files; a file named explicitly
        is read whatever its extension. For one calibration they should all come from
        the same night: :func:`~tolomeo.calibration.skydip_responsivity` takes the
        median over all of them.

    Returns
    -------
    list of :class:`SkyDip`
        One per usable file, in the order of ``skydip`` and, inside a directory, of
        the file names; a file reached twice (a directory and one of its files) is read
        once. Only the samples with
        a valid elevation and ``flag_track`` set are kept. A file is skipped, with a
        warning that lists its name, if it is empty or truncated, if it lacks one of
        the two tables, if they have a different number of rows, or if it has fewer
        than 20 valid samples. Every skydip has all the detectors of its file, the
        ``chp_XXX`` columns of the ``"PH TABLE"``, in the order of their ids
        (``channel_ids``): :func:`~tolomeo.calibration.antenna_temperature` takes the
        ones of a scan by their ids.

    Raises
    ------
    NotADirectoryError
        If an entry of ``skydip`` is neither a directory nor a file.
    FileNotFoundError
        If there is no usable file.
    """
    entries = [skydip] if isinstance(skydip, (str, Path)) else list(skydip)
    entries = [Path(entry).resolve() for entry in entries]

    files = []
    for entry in entries:
        if entry.is_file():
            # a single skydip, named explicitly: its extension is not checked
            found = [entry]
        elif entry.is_dir():
            # sorting by name keeps the files in time order
            found = sorted(entry.glob("*.fit*", case_sensitive=False))
        else:
            raise NotADirectoryError(f"{entry} is neither a directory nor a file.")
        files.extend(file for file in found if file not in files)

    workers = cpu_count() or 1

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_read_skydip_file, file) for file in files]
        results = [future.result() for future in futures]

    # a file that cannot be used comes back as None
    skipped = [
        file.name for file, result in zip(files, results, strict=True) if result is None
    ]
    used = [result for result in results if result is not None]

    if skipped:
        _warn(
            f"{len(skipped)} of {len(files)} skydip files skipped: "
            f"{', '.join(skipped)}.",
            RuntimeWarning,
        )

    if not used:
        where = ", ".join(str(entry) for entry in entries)
        raise FileNotFoundError(f"No usable skydip file in {where}.")

    return used


def _read_skydip_file(file: Path) -> SkyDip | None:
    """
    Read one skydip FITS file, or return None if it has to be skipped.

    It reads every ``chp_XXX`` column of the ``"PH TABLE"``, in the order of the ids,
    as ``_read_channel_ids`` of ``_scan.py`` gives them.

    It runs in a worker process of :func:`read_skydip`, so it is defined at the top
    level of the module: a function defined inside another cannot be sent to a process.

    Parameters
    ----------
    file : :class:`~pathlib.Path`
        The FITS file, with a ``"DATA TABLE"`` (elevation, flags) and a
        ``"PH TABLE"`` (one column per detector) of the same length.

    Returns
    -------
    :class:`SkyDip` or None
        None if the file has to be skipped (see :func:`read_skydip`).
    """
    try:
        hdul = fits.open(file, memmap=False)
    except OSError:  # an empty file
        return None

    with hdul:
        try:
            if "DATA TABLE" not in hdul or "PH TABLE" not in hdul:
                return None

            pt = hdul["PH TABLE"].data
            dt = hdul["DATA TABLE"].data
        except (OSError, ValueError):  # a truncated file
            return None

        if len(dt) != len(pt):
            return None

        try:
            ids = _read_channel_ids(file)
            columns = [f"chp_{i:03d}" for i in ids]
        except ValueError:  # no chp_XXX column: the file cannot be used
            return None

        el = _read_angle(hdul["DATA TABLE"], "el")

        ok = (
            dt["flag_track"].astype(bool)
            & np.isfinite(el)
            & (el > 0)
            & (el <= np.pi / 2)
        )

        if np.count_nonzero(ok) < _MIN_SAMPLES:
            return None

        signal = np.column_stack([pt[c] for c in columns]).astype(
            np.float64, copy=False
        )

    return SkyDip(el=el[ok], signal=signal[ok], channel_ids=ids)
