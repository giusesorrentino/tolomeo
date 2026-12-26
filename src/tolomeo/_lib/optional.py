"""
The optional dependencies of tolomeo: only matplotlib, of the extra ``plot``.

A map does not need it, so ``import tolomeo`` must work without it.
"""

from importlib.util import find_spec


def _require_matplotlib() -> None:
    """
    Raise a ``ModuleNotFoundError`` that says what to install, without matplotlib.

    matplotlib is searched, not imported.
    """
    if find_spec("matplotlib") is None:
        raise ModuleNotFoundError(
            "The plots of tolomeo need matplotlib, which is not installed: install it "
            "with `pip install matplotlib`, or install tolomeo with its `plot` extra.",
            name="matplotlib",
        )
