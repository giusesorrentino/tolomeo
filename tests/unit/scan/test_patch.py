import numpy as np
import pytest

from tests.common import make_scan


def _scan_with_holes():
    """A synthetic scan with 20 flagged samples in the middle of every subscan."""
    scan = make_scan(seed=3)
    flags = scan.tod.flags.copy()
    for a, b in zip(scan.tod.segments[:-1], scan.tod.segments[1:], strict=True):
        mid = (a + b) // 2
        flags[mid - 10 : mid + 10] = False
    return scan.model_copy(update={"tod": scan.tod.model_copy(update={"flags": flags})})


def _background_without_blocks(scan):
    """Every detector uses all its samples, but the first one only every other one."""
    background = np.ones((scan.tod.n_samples, scan.tod.n_det), dtype=bool)
    background[1::2, 0] = False
    return background


def test_patch_without_spectrum_raises_by_default():
    # Detector 0 has only isolated samples inside the background: no Welch block.
    scan = _scan_with_holes()

    with pytest.raises(ValueError, match="no Welch block"):
        scan.patch(where="flag", background=_background_without_blocks(scan))


def test_patch_without_spectrum_warns_and_fills_with_the_spline():
    scan = _scan_with_holes()

    with pytest.warns(RuntimeWarning, match="filled with the spline"):
        patched = scan.patch(
            where="flag",
            background=_background_without_blocks(scan),
            empty_spectrum="warn",
        )

    # every hole is filled, in detector 0 too, and with something close to the TOD
    holes = ~scan.tod.flags
    assert np.isfinite(patched.tod.signal).all()
    assert patched.tod._patched[holes].all()
    assert np.abs(patched.tod.signal[holes, 0]).max() < 10 * scan.tod.signal.std()


def test_patch_unknown_empty_spectrum_raises():
    with pytest.raises(ValueError, match="empty_spectrum"):
        _scan_with_holes().patch(empty_spectrum="ignore")
