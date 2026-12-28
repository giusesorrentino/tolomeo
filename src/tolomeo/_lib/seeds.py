import numpy as np


def _resolve_seed(seed: int | None) -> int:
    """
    Seed for a ``seed`` argument: ``seed`` itself, or a new one for ``None``.

    ``np.random.default_rng(None)`` would start from numbers that nobody can know
    afterwards. Here the seed is drawn first, so that it can be saved with the result, and
    the same numbers can be drawn again.
    """
    if seed is None:
        return int(np.random.default_rng().integers(2**32))
    return seed
