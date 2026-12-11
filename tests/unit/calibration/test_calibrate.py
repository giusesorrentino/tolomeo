import numpy as np
import pytest

from tests.common import make_scan
from tolomeo.calibration import antenna_temperature

TAU_ATM = 0.16
RESPONSIVITY = np.array([-2.0, -1.0, 0.5, 3.0])  # signal units per kelvin


# -----------------------------------------------------------------------------
# antenna_temperature
# -----------------------------------------------------------------------------


def test_antenna_temperature_divides_by_the_responsivity():
    scan = make_scan()

    calibrated = antenna_temperature(scan, RESPONSIVITY)

    np.testing.assert_allclose(calibrated.tod.signal, scan.tod.signal / RESPONSIVITY)
    assert calibrated.tod.unit == "K"
    assert calibrated.tod.temperature_type == "antenna"  # the T_A* of the skydips


def test_antenna_temperature_does_not_modify_the_input():
    scan = make_scan()
    original = scan.tod.signal.copy()

    antenna_temperature(scan, RESPONSIVITY)

    np.testing.assert_array_equal(scan.tod.signal, original)
    assert scan.tod.unit == "rad"
    assert scan.tod.temperature_type is None


@pytest.mark.parametrize("unit", ["K", "mK"])
def test_antenna_temperature_twice_raises(unit):
    # A TOD already in a temperature would be divided by the responsivity again.
    scan = make_scan()
    scan = scan.model_copy(update={"tod": scan.tod.model_copy(update={"unit": unit})})

    with pytest.raises(ValueError, match=r"already in"):
        antenna_temperature(scan, RESPONSIVITY)


def test_antenna_temperature_opacity_correction():
    # Check that with tau_atm the signal is also divided by the transmission of the
    # atmosphere at the elevation of every sample.
    scan = make_scan()

    calibrated = antenna_temperature(scan, RESPONSIVITY, tau_atm=TAU_ATM)

    transmission = np.exp(-TAU_ATM / np.sin(scan.pointing.el))[:, None]
    np.testing.assert_allclose(
        calibrated.tod.signal, scan.tod.signal / RESPONSIVITY / transmission
    )


def test_antenna_temperature_wrong_shape_raises():
    with pytest.raises(ValueError, match=r"`responsivity` has shape"):
        antenna_temperature(make_scan(), RESPONSIVITY[:3])


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf])
def test_antenna_temperature_invalid_responsivity_raises(bad):
    responsivity = RESPONSIVITY.copy()
    responsivity[1] = bad

    with pytest.raises(ValueError, match=r"zero or non-finite responsivity"):
        antenna_temperature(make_scan(), responsivity)
