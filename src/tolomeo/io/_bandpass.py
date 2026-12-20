from __future__ import annotations

from pathlib import Path

import numpy as np

from ..instrument import Bandpass

__all__ = ["read_bandpass"]


def read_bandpass(path: str | Path, *, throughput_exponent: float = -2.0) -> Bandpass:
    r"""
    Read a passband from a text file of two columns.

    The first column is the frequency, in GHz, the second the efficiency, between 0
    and 1. Lines that start with ``#`` are comments. The rows can be in any order:
    they are sorted by frequency.

    Parameters
    ----------
    path : str or :class:`~pathlib.Path`
        The file.
    throughput_exponent : float, optional
        Exponent of the throughput, as in :class:`~tolomeo.instrument.Bandpass`:
        ``-2`` for a single-mode detector (:math:`A\Omega = \lambda^2`), ``0`` if the
        efficiency was measured with the throughput already in it. Defaults to
        ``-2``.

    Returns
    -------
    :class:`~tolomeo.instrument.Bandpass`
        The passband.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file does not have two columns of numbers, or if the passband is not
        valid (see :class:`~tolomeo.instrument.Bandpass`).
    """
    data = np.loadtxt(path, ndmin=2, unpack=True)  # shape (n_columns, n_rows)
    if len(data) != 2:
        raise ValueError(
            f"{path}: a passband file has two columns, the frequency in GHz and the "
            f"efficiency, got {len(data)}."
        )

    frequency, efficiency = data
    order = np.argsort(frequency)
    frequency, efficiency = frequency[order], efficiency[order]

    return Bandpass(
        frequency=frequency,
        efficiency=efficiency,
        throughput_exponent=throughput_exponent,
    )
