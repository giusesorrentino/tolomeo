"""Write the antenna gain measured on a calibrator to a YAML file, and read it back."""

from pathlib import Path
from typing import Any

import yaml

from .._typing import IfExists
from ..calibration._gain import AntennaGain
from ..instrument._bandpass import _as_frequency
from ._output import output_path

__all__ = ["read_gain", "write_gain"]


def write_gain(
    path: str | Path,
    gain: AntennaGain,
    provenance: dict[str, Any] | None = None,
    *,
    if_exists: IfExists = "error",
) -> None:
    """
    Write an antenna gain to a YAML file, which ``tolomeo map`` can read.

    The file has two blocks:

    * ``gain``: the fields of ``gain`` that are known (``value``, ``stat_error``,
      ``model_error``, ``mjd``, ``beam``, ``source``, ``fit``, ...), read back by
      :func:`read_gain` as an :class:`~tolomeo.calibration.AntennaGain`. A
      ``frequency`` that is a band is written as its center, in GHz: the band itself
      is not written, and a gain read back has its center;
    * ``provenance``: where the gain comes from, for example the map and its
      calibration, for the people who read the file: :func:`read_gain` does not
      read it. Only if ``provenance`` is given.

    Parameters
    ----------
    path : str or :class:`~pathlib.Path`
        The YAML file.
    gain : :class:`~tolomeo.calibration.AntennaGain`
        The gain, as :func:`~tolomeo.calibration.antenna_gain` gives it.
    provenance : dict, optional
        Where the gain comes from, written as it is. Its values must be plain Python
        values (str, int, float, bool, None, and lists and dicts of them): YAML cannot
        write a numpy scalar or an astropy quantity. Defaults to ``None``: no
        ``provenance`` block.
    if_exists : {"error", "overwrite", "number", "timestamp"}
        What to do if ``path`` exists (see :func:`output_path`): raise
        :class:`FileExistsError`, replace it, or write next to it with ``_001``,
        ``_002``, ... or with the UTC time ``_YYYYmmdd-HHMMSS`` before the extension.
        Defaults to ``"error"``.

    Raises
    ------
    FileExistsError
        If ``path`` exists and ``if_exists`` is ``"error"``.
    """
    path = Path(path).expanduser().resolve()
    path = output_path(path, if_exists)

    if gain.frequency is not None:
        gain = gain.model_copy(update={"frequency": _as_frequency(gain.frequency)})
    data = {"gain": gain.model_dump(exclude_none=True)}
    if provenance is not None:
        data["provenance"] = provenance

    with open(path, "w", encoding="utf-8") as yaml_file:
        yaml.safe_dump(data, yaml_file, sort_keys=False)


def read_gain(path: str | Path) -> AntennaGain:
    """
    Read a YAML file written by :func:`write_gain`.

    Parameters
    ----------
    path : str or :class:`~pathlib.Path`
        The YAML file.

    Returns
    -------
    :class:`~tolomeo.calibration.AntennaGain`
        The ``gain`` block, with the beam, the source and the fit if the file has
        them. The
        ``provenance`` block, for the people who read the file, is not read.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file has no ``gain`` block, or if the block is not a valid
        :class:`~tolomeo.calibration.AntennaGain` (an unknown key, a gain that is not
        positive): a :class:`~pydantic.ValidationError` is a ``ValueError``.
    """
    path = Path(path).expanduser().resolve()

    with open(path, encoding="utf-8") as yaml_file:
        data = yaml.safe_load(yaml_file)

        # first the type: `in` on None (an empty file) would raise a TypeError
        if not isinstance(data, dict) or "gain" not in data:
            raise ValueError(
                f"{path} is not a file of the gain: it has no `gain` block (see "
                "write_gain)."
            )

        gain = AntennaGain(**data["gain"])

    return gain
