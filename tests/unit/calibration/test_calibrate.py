import numpy as np
import pytest

from tests.common import (
    DEC0,
    PIXEL_SIZE,
    RA0,
    gaussian_source,
    make_scan,
    with_signal,
)
from tolomeo.calibration import Responsivity, antenna_temperature, equalize_gains
from tolomeo.map import MapGeometry
from tolomeo.masks import RadiusMask

TAU_ATM = 0.16
VALUES = np.array([-2.0, -1.0, 0.5, 3.0])  # signal units per kelvin, one per detector
GAINS = np.array([1.05, 0.9, 1.0, 1.05])  # relative to their mean
GEOMETRY = MapGeometry(nx=24, ny=18, pixel_size=PIXEL_SIZE, center=(RA0, DEC0))


def _responsivity(scan, values=VALUES):
    """The responsivity of the detectors of ``scan``, in its order."""
    ids = np.array(scan.channel_ids, dtype=np.int64)
    return Responsivity(channel_ids=ids, values=values)


# -----------------------------------------------------------------------------
# antenna_temperature
# -----------------------------------------------------------------------------


def test_antenna_temperature_divides_by_the_responsivity():
    scan = make_scan()

    calibrated = antenna_temperature(scan, _responsivity(scan))

    np.testing.assert_allclose(calibrated.tod.signal, scan.tod.signal / VALUES)
    assert calibrated.tod.unit == "K"
    assert calibrated.tod.temperature_type == "antenna"  # the T_A* of the skydips


def test_antenna_temperature_does_not_modify_the_input():
    scan = make_scan()
    original = scan.tod.signal.copy()

    antenna_temperature(scan, _responsivity(scan))

    np.testing.assert_array_equal(scan.tod.signal, original)
    assert scan.tod.unit == "rad"
    assert scan.tod.temperature_type is None


@pytest.mark.parametrize("unit", ["K", "mK"])
def test_antenna_temperature_twice_raises(unit):
    # A TOD already in a temperature would be divided by the responsivity again.
    scan = make_scan()
    scan = scan.model_copy(update={"tod": scan.tod.model_copy(update={"unit": unit})})

    with pytest.raises(ValueError, match=r"already in"):
        antenna_temperature(scan, _responsivity(scan))


def test_antenna_temperature_opacity_correction():
    # Check that with tau_atm the signal is also divided by the transmission of the
    # atmosphere at the elevation of every sample.
    scan = make_scan()

    calibrated = antenna_temperature(scan, _responsivity(scan), tau_atm=TAU_ATM)

    transmission = np.exp(-TAU_ATM / np.sin(scan.pointing.el))[:, None]
    np.testing.assert_allclose(
        calibrated.tod.signal, scan.tod.signal / VALUES / transmission
    )


def _two_chunks(scan):
    """``scan`` split in two chunks, as two directories of `tods`, at a subscan."""
    chunks = np.array([0, scan.tod.segments[4], scan.tod.n_samples])
    tod = scan.tod.model_copy(update={"chunks": chunks})
    return scan.model_copy(update={"tod": tod})


def test_antenna_temperature_one_opacity_per_chunk():
    # A sequence gives one opacity per chunk: every scan is corrected with its own.
    scan = _two_chunks(make_scan())
    taus = [0.1, 0.2]

    calibrated = antenna_temperature(scan, _responsivity(scan), tau_atm=taus)

    first = np.arange(scan.tod.n_samples) < scan.tod.chunks[1]
    tau = np.where(first, taus[0], taus[1])
    transmission = np.exp(-tau / np.sin(scan.pointing.el))[:, None]
    np.testing.assert_allclose(
        calibrated.tod.signal, scan.tod.signal / VALUES / transmission
    )


def test_antenna_temperature_one_opacity_in_a_list():
    # With one chunk, a list of one value is the same as the value.
    scan = make_scan()
    responsivity = _responsivity(scan)

    np.testing.assert_allclose(
        antenna_temperature(scan, responsivity, tau_atm=[TAU_ATM]).tod.signal,
        antenna_temperature(scan, responsivity, tau_atm=TAU_ATM).tod.signal,
    )


@pytest.mark.parametrize("taus", [[0.1], [0.1, 0.2, 0.3]], ids=["fewer", "more"])
def test_antenna_temperature_wrong_number_of_opacities_raises(taus):
    # A list needs one value per chunk: a list of one is not used for all of them.
    scan = _two_chunks(make_scan())

    with pytest.raises(
        ValueError, match=rf"`tau_atm` has {len(taus)} values, but the scan has 2"
    ):
        antenna_temperature(scan, _responsivity(scan), tau_atm=taus)


def test_antenna_temperature_takes_the_values_by_id():
    # The responsivity in another order, with a detector that the scan does not have:
    # the value of every detector is found by its id, and the other one is ignored,
    # also if it is not valid.
    scan = make_scan()
    ids = np.array(scan.channel_ids, dtype=np.int64)
    responsivity = Responsivity(
        channel_ids=np.append(ids[::-1], 999), values=np.append(VALUES[::-1], 0.0)
    )

    calibrated = antenna_temperature(scan, responsivity)

    np.testing.assert_allclose(calibrated.tod.signal, scan.tod.signal / VALUES)


def test_antenna_temperature_missing_detector_raises():
    scan = make_scan()
    full = _responsivity(scan)
    responsivity = Responsivity(
        channel_ids=full.channel_ids[:-1], values=full.values[:-1]
    )

    with pytest.raises(ValueError, match=rf"\b{scan.channel_ids[-1]}\b"):
        antenna_temperature(scan, responsivity)


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf])
def test_antenna_temperature_invalid_responsivity_raises(bad):
    scan = make_scan()
    values = VALUES.copy()
    values[1] = bad

    with pytest.raises(ValueError, match=r"zero or non-finite responsivity"):
        antenna_temperature(scan, _responsivity(scan, values))


# -----------------------------------------------------------------------------
# equalize_gains
# -----------------------------------------------------------------------------


def _with_atmosphere(gains=GAINS, seed=4):
    """
    A scan of the atmosphere alone, seen by every detector with its gain and with an
    offset per subscan; and the signal with all the gains equal to 1.
    """
    scan = make_scan()
    rng = np.random.default_rng(seed)
    atmosphere = np.cumsum(rng.normal(size=scan.tod.n_samples))[:, None]
    segments = scan.tod.segments
    offsets = rng.normal(0.0, 10.0, (len(segments) - 1, scan.tod.n_det))
    offsets = np.repeat(offsets, np.diff(segments), axis=0)
    return with_signal(scan, atmosphere * gains + offsets), atmosphere + offsets / gains


def test_equalize_gains_gives_the_same_response():
    # The gains are 1 on average, so they are found as they are; the offsets of the
    # subscans do not count.
    scan, expected = _with_atmosphere()
    before = scan.tod.signal.copy()

    result = equalize_gains(scan, GEOMETRY)

    np.testing.assert_allclose(result.tod.signal, expected, rtol=1e-10)
    np.testing.assert_array_equal(scan.tod.signal, before)
    assert result.tod.unit == scan.tod.unit


def test_equalize_gains_leaves_the_source_out():
    # Every detector crosses the source at its own times: it enters the gains, and the
    # mask leaves it out.
    scan, expected = _with_atmosphere()
    sky = gaussian_source(scan, 300.0)
    bright = with_signal(scan, scan.tod.signal + GAINS * sky)
    mask = RadiusMask(radius=0.9, center=tuple(np.rad2deg((RA0, DEC0))))
    outside = mask.build(scan, GEOMETRY).all(axis=1)

    masked = equalize_gains(bright, GEOMETRY, mask=mask).tod.signal[outside]
    unmasked = equalize_gains(bright, GEOMETRY).tod.signal[outside]

    error = np.abs(masked - expected[outside] - sky[outside]).max()
    assert error < 0.02 * np.abs(unmasked - expected[outside] - sky[outside]).max()


def test_equalize_gains_skips_the_flagged_samples():
    scan, expected = _with_atmosphere()
    flags = scan.tod.flags.copy()
    flags[300:340] = False
    signal = scan.tod.signal.copy()
    signal[~flags, 0] += 1e3
    tod = scan.tod.model_copy(update={"signal": signal, "flags": flags})

    result = equalize_gains(scan.model_copy(update={"tod": tod}), GEOMETRY)

    np.testing.assert_allclose(result.tod.signal[flags], expected[flags], rtol=1e-10)


def test_equalize_gains_without_samples_raises():
    # A mask as large as the scan.
    scan, _ = _with_atmosphere()

    with pytest.raises(ValueError, match=r"Use a smaller mask"):
        equalize_gains(scan, GEOMETRY, mask=RadiusMask(radius=60.0))
