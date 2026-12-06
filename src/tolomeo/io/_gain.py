"""Write the antenna gain measured on a calibrator to a YAML file, and read it back."""

from pathlib import Path
from typing import Any

import yaml

from .._lib.gain import GainInfo

__all__ = ["read_gain", "write_gain"]


def write_gain(
    path: str | Path,
    gain: GainInfo,
    provenance: dict[str, Any] | None = None,
    *,
    overwrite: bool = False,
) -> None:
    """
    Write an antenna gain to a YAML file, which ``tolomeo run`` can read.

    The file has two blocks:

    * ``gain``: the fields of ``gain`` that are known (``value``, ``stat_error``,
      ``model_error``, ``calibrator``, ``mjd``), read back by :func:`read_gain` as a
      :class:`~tolomeo.calibration.GainInfo`;
    * ``provenance``: where the gain comes from, for example the map, the fit and the
      calibration of the map, for the checks of ``tolomeo run`` and for the people
      who read the file. Only if ``provenance`` is given.

    Parameters
    ----------
    path : str or :class:`~pathlib.Path`
        The YAML file.
    gain : :class:`~tolomeo.calibration.GainInfo`
        The gain. An :class:`~tolomeo.calibration.AntennaGain` is converted first
        with ``_gain_info`` of ``tolomeo._lib.gain``: this module cannot import
        ``tolomeo.calibration``, which imports ``tolomeo.io``.
    provenance : dict, optional
        Where the gain comes from, written as it is. Its values must be plain Python
        values (str, int, float, bool, None, and lists and dicts of them): YAML cannot
        write a numpy scalar or an astropy quantity. Defaults to ``None``: no
        ``provenance`` block.
    overwrite : bool, optional
        Replace ``path`` if it exists. Defaults to ``False``.

    Raises
    ------
    FileExistsError
        If ``path`` exists and ``overwrite`` is False.
    """
    path = Path(path).expanduser().resolve()
    if not overwrite and path.exists():
        raise FileExistsError(
            f"{path} already exists: pass `overwrite=True` to replace it."
        )

    data = {"gain": gain.model_dump(exclude_none=True)}
    if provenance is not None:
        data["provenance"] = provenance

    with open(path, "w") as yaml_file:
        yaml.safe_dump(data, yaml_file, sort_keys=False)


def read_gain(path: str | Path) -> tuple[GainInfo, dict[str, Any]]:
    """
    Read a YAML file written by :func:`write_gain`.

    Parameters
    ----------
    path : str or :class:`~pathlib.Path`
        The YAML file.

    Returns
    -------
    gain : :class:`~tolomeo.calibration.GainInfo`
        The ``gain`` block.
    provenance : dict
        The ``provenance`` block, empty if the file has none.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file has no ``gain`` block, or if the block is not a valid
        :class:`~tolomeo.calibration.GainInfo` (an unknown key, a gain that is not
        positive): a :class:`~pydantic.ValidationError` is a ``ValueError``.
    """
    path = Path(path).expanduser().resolve()

    with open(path) as yaml_file:
        data = yaml.safe_load(yaml_file)

        # first the type: `in` on None (an empty file) would raise a TypeError
        if not isinstance(data, dict) or "gain" not in data:
            raise ValueError(
                f"{path} is not a file of the gain: it has no `gain` block (see "
                "write_gain)."
            )

        gain = GainInfo(**data["gain"])
        provenance = data.get("provenance") or {}

    return gain, provenance
