"""Helpers to read the YAML files of the command line, shared by its configurations."""

from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from .._lib.units import GHz
from ..instrument import Bandpass
from ..io import read_bandpass, read_gain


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


class BandpassConfig(BaseModel):
    """
    A passband in a YAML file: the file of the band and its throughput.

    The key ``frequency`` of ``tolomeo gain`` and ``tolomeo map`` takes a number, a
    single frequency; the path of the file of a passband, a string that ends with
    ``.dat`` or ``.txt`` (``_BANDPASS_SUFFIXES``)::

        frequency: mistral_bandpass.dat  # two columns: GHz and efficiency

    or this mapping, which also gives the throughput::

        frequency:
          path: mistral_bandpass.dat
          throughput_exponent: -2        # optional

    :func:`_load_frequency` turns the path alone into the mapping and resolves a
    relative ``path`` from the folder of the YAML file, as the other paths.

    Attributes
    ----------
    path : :class:`~pathlib.Path`
        Text file of the band, read by :func:`~tolomeo.io.read_bandpass`.
    throughput_exponent : float
        Exponent of the throughput, as in :class:`~tolomeo.instrument.Bandpass`:
        ``-2`` for a single-mode detector, ``0`` if the efficiency was measured with
        the throughput already in it. Defaults to ``-2``.
    """

    model_config = ConfigDict(extra="forbid")

    path: Path
    throughput_exponent: float = -2.0

    def to_bandpass(self) -> Bandpass:
        """
        The band, read from ``path`` with :func:`~tolomeo.io.read_bandpass`.

        Returns
        -------
        :class:`~tolomeo.instrument.Bandpass`
            The passband, with ``throughput_exponent``.

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        ValueError
            If the file is not a valid passband (see
            :func:`~tolomeo.io.read_bandpass`).
        """
        return read_bandpass(self.path, throughput_exponent=self.throughput_exponent)


# The key `frequency` of the YAML files: a number in GHz (a string with a unit, as
# "90 GHz", is converted to GHz), or a mapping with a passband (`BandpassConfig`). The
# band first: a mapping is not a number, and the unit converter of GHz then refuses it
# with a ValueError, so that pydantic tries the band
Frequency = Annotated[
    BandpassConfig | Annotated[GHz, Field(gt=0)], Field(union_mode="left_to_right")
]


def _load_gain(value: Any, folder: Path) -> Any:
    """
    A gain as written in a YAML file or on the command line, with its file read.

    A string that ends with ``.yaml`` or ``.yml`` is the file of a gain written by
    ``tolomeo gain``: its path is resolved from ``folder`` (:func:`_resolve`) and the
    file is read with :func:`~tolomeo.io.read_gain`. Anything else (a number, a
    string with a unit as ``"28 mK/Jy"``, a mapping as the ``gain`` block of that
    file, None) is returned as it is, for the validation of whatever takes it.

    Parameters
    ----------
    value : Any
        The value of ``calibration.gain`` in the YAML file of a map, or of the
        option ``--gain`` of ``tolomeo convert``.
    folder : :class:`~pathlib.Path`
        Folder a relative path is resolved from: the one of the YAML file, or the
        working directory for the command line.

    Returns
    -------
    :class:`~tolomeo.calibration.AntennaGain` or Any
        The gain of the file, or ``value`` as it is.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not the file of a gain (see :func:`~tolomeo.io.read_gain`).
    """
    if isinstance(value, str) and value.endswith((".yaml", ".yml")):
        return read_gain(_resolve(value, folder))
    return value


# the suffixes of the file of a passband that the key `frequency` takes alone, without
# the mapping: text files of two columns, as read_bandpass reads them
_BANDPASS_SUFFIXES = (".dat", ".txt")


def _load_frequency(value: Any, folder: Path) -> Any:
    """
    The key ``frequency`` of a YAML file, with the path of its passband resolved.

    A string that ends with one of ``_BANDPASS_SUFFIXES`` is the file of a passband:
    it becomes the mapping ``{"path": value}`` of :class:`BandpassConfig`. The
    ``path`` of a mapping, written so or made from the string, is resolved from
    ``folder`` (:func:`_resolve`), in a new mapping. Anything else (a number, a string
    with a unit as ``"90 GHz"``, a mapping without ``path``, None) is returned as it
    is, for the validation of the field (:data:`Frequency`), which says what is wrong.

    Parameters
    ----------
    value : Any
        The value of ``frequency`` in the YAML file of ``tolomeo map`` or of
        ``tolomeo gain``.
    folder : :class:`~pathlib.Path`
        Folder of the YAML file, which a relative path is resolved from.

    Returns
    -------
    Any
        The mapping of the passband with its ``path`` resolved, or ``value`` as it
        is.
    """
    if isinstance(value, str) and value.endswith(_BANDPASS_SUFFIXES):
        value = {"path": value}
    if isinstance(value, dict) and value.get("path"):
        return {**value, "path": _resolve(value["path"], folder)}
    return value
