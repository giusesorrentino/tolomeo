"""Helpers to read the YAML files of the command line, shared by its configurations."""

from pathlib import Path
from typing import Any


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
