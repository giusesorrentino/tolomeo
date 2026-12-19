import numpy as np
import pytest
from pydantic import ValidationError

from tolomeo.calibration import Responsivity, skydip_responsivity
from tolomeo.io import SkyDip

T_ATM = 267.0
TAU_ATM = 0.16
CHANNEL_IDS = np.array([3, 7, 12, 20])
RESPONSIVITY = np.array([-2.0, -1.0, 0.5, 3.0])  # signal units per kelvin


def _skydip(responsivity=RESPONSIVITY, el=None, offset=5.0, channel_ids=CHANNEL_IDS):
    """A skydip whose signal is exactly ``offset + responsivity * T_sky``."""
    el = np.linspace(np.deg2rad(20), np.deg2rad(80), 200) if el is None else el
    t_sky = T_ATM * (1 - np.exp(-TAU_ATM / np.sin(el)))
    return SkyDip(
        el=el,
        signal=offset + t_sky[:, None] * responsivity[None, :],
        channel_ids=channel_ids,
    )


# -----------------------------------------------------------------------------
# Responsivity
# -----------------------------------------------------------------------------


def test_responsivity_shapes_must_match():
    with pytest.raises(ValueError, match=r"same length"):
        Responsivity(channel_ids=CHANNEL_IDS, values=RESPONSIVITY[:3])


def test_responsivity_ids_must_be_unique():
    with pytest.raises(ValueError, match=r"more than once: \[3\]"):
        Responsivity(channel_ids=np.array([3, 3, 12, 20]), values=RESPONSIVITY)


def test_responsivity_is_frozen():
    responsivity = Responsivity(channel_ids=CHANNEL_IDS, values=RESPONSIVITY)

    with pytest.raises(ValidationError):
        responsivity.values = -RESPONSIVITY


# -----------------------------------------------------------------------------
# skydip_responsivity
# -----------------------------------------------------------------------------


def test_skydip_responsivity_recovers_the_slope():
    responsivity = skydip_responsivity([_skydip()], T_atm=T_ATM, tau_atm=TAU_ATM)

    np.testing.assert_allclose(responsivity.values, RESPONSIVITY)
    np.testing.assert_array_equal(responsivity.channel_ids, CHANNEL_IDS)


def test_skydip_responsivity_median_of_the_skydips():
    # Check that one anomalous skydip does not move the result: median, not mean.
    skydips = [_skydip(), _skydip(), _skydip(0.39 * RESPONSIVITY)]

    responsivity = skydip_responsivity(skydips, T_atm=T_ATM, tau_atm=TAU_ATM)

    np.testing.assert_allclose(responsivity.values, RESPONSIVITY)


def test_skydip_responsivity_different_detectors_raises():
    # The median is taken detector by detector: the skydips must have the same ids.
    other = _skydip(channel_ids=np.array([3, 7, 12, 21]))

    with pytest.raises(ValueError, match=r"channel_ids"):
        skydip_responsivity([_skydip(), other], T_atm=T_ATM, tau_atm=TAU_ATM)


def test_skydip_responsivity_constant_elevation_warns():
    # Check that a skydip whose elevation does not change is skipped, with a warning.
    flat = _skydip(el=np.full(200, 0.8))

    with pytest.warns(RuntimeWarning, match=r"1 of 2 skydips skipped"):
        responsivity = skydip_responsivity(
            [flat, _skydip()], T_atm=T_ATM, tau_atm=TAU_ATM
        )

    np.testing.assert_allclose(responsivity.values, RESPONSIVITY)


def test_skydip_responsivity_no_usable_skydip_raises():
    flat = _skydip(el=np.full(200, 0.8))

    with (
        pytest.warns(RuntimeWarning),
        pytest.raises(ValueError, match=r"No usable skydip"),
    ):
        skydip_responsivity([flat], T_atm=T_ATM, tau_atm=TAU_ATM)
