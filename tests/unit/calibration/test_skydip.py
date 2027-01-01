import numpy as np
import pytest
from pydantic import ValidationError

from tolomeo.calibration import Responsivity, Skydip, skydip_responsivity

T_ATM = 267.0
TAU_ATM = 0.16
CHANNEL_IDS = np.array([3, 7, 12, 20])
RESPONSIVITY = np.array([-2.0, -1.0, 0.5, 3.0])  # signal units per kelvin


def _skydip(
    responsivity=RESPONSIVITY,
    el=None,
    offset=5.0,
    channel_ids=CHANNEL_IDS,
    T_atm=T_ATM,
    tau_atm=TAU_ATM,
):
    """A skydip whose signal is exactly ``offset + responsivity * T_sky``."""
    el = np.linspace(np.deg2rad(20), np.deg2rad(80), 200) if el is None else el
    t_sky = T_atm * (1 - np.exp(-tau_atm / np.sin(el)))
    return Skydip(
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


def test_skydip_responsivity_of_one_skydip():
    # A skydip alone is a list of one.
    responsivity = skydip_responsivity(_skydip(), T_atm=T_ATM, tau_atm=TAU_ATM)

    np.testing.assert_allclose(responsivity.values, RESPONSIVITY)
    np.testing.assert_array_equal(responsivity.channel_ids, CHANNEL_IDS)


def test_skydip_responsivity_median_of_the_skydips():
    # Check that one anomalous skydip does not move the result: median, not mean.
    skydips = [_skydip(), _skydip(), _skydip(0.39 * RESPONSIVITY)]

    responsivity = skydip_responsivity(skydips, T_atm=T_ATM, tau_atm=TAU_ATM)

    np.testing.assert_allclose(responsivity.values, RESPONSIVITY)


def test_skydip_responsivity_with_the_values_of_every_skydip():
    # Three skydips of different lengths, each under its own atmosphere: with its T_atm
    # and its tau_atm every one gives the same responsivity.
    atmospheres = [(250.0, 0.10), (267.0, 0.16), (280.0, 0.30)]
    skydips = [
        _skydip(el=np.linspace(0.4, 1.4, n), T_atm=T_atm, tau_atm=tau_atm)
        for n, (T_atm, tau_atm) in zip([200, 150, 180], atmospheres, strict=True)
    ]
    T_atm, tau_atm = zip(*atmospheres, strict=True)

    responsivity = skydip_responsivity(skydips, T_atm=T_atm, tau_atm=tau_atm)

    np.testing.assert_allclose(responsivity.values, RESPONSIVITY)
    # every skydip with the values of the next one: the order matters
    wrong = skydip_responsivity(
        skydips, T_atm=np.roll(T_atm, -1), tau_atm=np.roll(tau_atm, -1)
    )
    assert not np.allclose(wrong.values, RESPONSIVITY, rtol=0.05)


def test_skydip_responsivity_one_value_and_one_per_skydip():
    # T_atm the same for all, tau_atm one per skydip: a number, a list of one and a list
    # of equal values are the same.
    taus = np.array([0.1, 0.2])
    skydips = [_skydip(tau_atm=tau_atm) for tau_atm in taus]

    for T_atm in (T_ATM, [T_ATM], [T_ATM, T_ATM]):
        responsivity = skydip_responsivity(skydips, T_atm=T_atm, tau_atm=taus)
        np.testing.assert_allclose(responsivity.values, RESPONSIVITY)


@pytest.mark.parametrize("name", ["T_atm", "tau_atm"])
def test_skydip_responsivity_wrong_number_of_values_raises(name):
    # As with three files, one of them skipped by read_skydip because truncated.
    values = {"T_atm": T_ATM, "tau_atm": TAU_ATM}
    values[name] = [values[name]] * 3

    with pytest.raises(ValueError, match=f"`{name}` has 3 values.*2 skydips"):
        skydip_responsivity([_skydip(), _skydip()], **values)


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
