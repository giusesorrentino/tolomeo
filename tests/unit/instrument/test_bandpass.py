import numpy as np
import pytest

from tolomeo.instrument import Bandpass
from tolomeo.instrument._bandpass import _as_frequency

# a Gaussian band of MISTRAL-like width, on a grid that is not uniform
FREQUENCY = np.sort(np.r_[np.linspace(75.0, 90.0, 151), np.linspace(90.5, 105.0, 30)])
EFFICIENCY = np.exp(-0.5 * ((FREQUENCY - 89.4) / 6.0) ** 2)


def _band(**kwargs):
    return Bandpass(frequency=FREQUENCY, efficiency=EFFICIENCY, **kwargs)


def _weighted_mean(f, k):
    """The average of the docstring, written out: weights efficiency * nu**k."""
    weights = EFFICIENCY * FREQUENCY**k
    return np.trapezoid(weights * f(FREQUENCY), FREQUENCY) / np.trapezoid(
        weights, FREQUENCY
    )


def test_bandpass_default_throughput_is_single_mode():
    assert _band().throughput_exponent == -2.0


@pytest.mark.parametrize(
    ("frequency", "efficiency", "match"),
    [
        (np.ones((3, 2)), np.ones((3, 2)), "1-D"),
        ([80.0, 90.0, 100.0], [0.5, 1.0], "same shape"),
        ([80.0, 90.0, 100.0], np.ones((3, 1)), "same shape"),
        ([90.0], [1.0], "at least two points"),
        ([80.0, 100.0, 90.0], [0.5, 1.0, 0.5], "increasing"),
        ([80.0, 80.0, 90.0], [0.5, 1.0, 0.5], "increasing"),
        ([-5.0, 90.0, 100.0], [0.5, 1.0, 0.5], "positive"),
        ([80.0, 90.0, 100.0], [0.0, 0.0, 0.0], "zero everywhere"),
        ([80.0, 90.0, 100.0], [0.5, 1.2, 0.5], "between 0 and 1"),
        ([80.0, 90.0, 100.0], [0.5, -0.1, 0.5], "between 0 and 1"),
    ],
    ids=[
        "2-D",
        "lengths",
        "shapes",
        "one_point",
        "unsorted",
        "repeated",
        "negative",
        "all_zero",
        "above_one",
        "below_zero",
    ],
)
def test_bandpass_invalid_raises(frequency, efficiency, match):
    with pytest.raises(ValueError, match=match):
        Bandpass(frequency=np.asarray(frequency), efficiency=np.asarray(efficiency))


def test_center_of_a_triangle():
    # A symmetric band: the center is its middle, exactly with the trapezoids.
    band = Bandpass(
        frequency=np.array([80.0, 90.0, 100.0]), efficiency=np.array([0.0, 1.0, 0.0])
    )

    assert band.center == pytest.approx(90.0, rel=1e-12)


def test_center_is_the_mean_weighted_by_the_efficiency():
    assert _band().center == pytest.approx(_weighted_mean(lambda nu: nu, 0))


@pytest.mark.parametrize("q", [-2.0, 0.0])
@pytest.mark.parametrize("extended", [False, True])
def test_average_weights(q, extended):
    # Compact: weights efficiency * nu**(q + 2); extended: efficiency * nu**q.
    band = _band(throughput_exponent=q)

    def spectrum(nu):
        return (nu / 90.0) ** -0.7

    expected = _weighted_mean(spectrum, q if extended else q + 2)
    assert band.average(spectrum, extended=extended) == pytest.approx(expected)


def test_average_of_a_constant_is_the_constant():
    assert _band().average(lambda nu: np.full(nu.shape, 3.5)) == pytest.approx(3.5)


def test_average_calls_the_spectrum_only_inside_the_band():
    # Where the efficiency is zero the spectrum is not called: a model that does not
    # hold out of 80-100 GHz can be averaged on a band whose file goes beyond.
    band = Bandpass(
        frequency=np.array([60.0, 80.0, 90.0, 100.0, 120.0]),
        efficiency=np.array([0.0, 0.5, 1.0, 0.5, 0.0]),
    )

    def spectrum(nu):
        assert nu.min() >= 80.0 and nu.max() <= 100.0
        return nu

    assert band.average(spectrum) == pytest.approx(90.0)


def test_color_correction_of_a_flat_spectrum_is_one():
    assert _band().color_correction(0.0) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("alpha", [-0.7, 2.0, 3.5])
@pytest.mark.parametrize("extended", [False, True])
def test_color_correction_is_the_average_of_the_power_law(alpha, extended):
    # C(alpha) = <(nu / nu_c)^alpha>, and the effective frequency is nu_c C^(1/alpha).
    band = _band()
    center = band.center

    correction = band.color_correction(alpha, extended=extended)

    average = band.average(lambda nu: (nu / center) ** alpha, extended=extended)
    assert correction == pytest.approx(average, rel=1e-12)
    assert band.effective_frequency(alpha, extended=extended) == pytest.approx(
        center * correction ** (1 / alpha)
    )


def test_color_correction_of_a_narrow_band_is_one():
    band = Bandpass(
        frequency=np.array([89.38, 89.39, 89.40]), efficiency=np.array([0.0, 1.0, 0.0])
    )

    assert band.color_correction(-0.7) == pytest.approx(1.0, rel=1e-12)


def test_effective_frequency_of_alpha_one_is_the_center():
    # With MISTRAL's single mode (k = 0 for a compact source) the average of nu is
    # the center.
    band = _band()

    assert band.effective_frequency(1.0) == pytest.approx(band.center)


@pytest.mark.parametrize("alpha", [-0.7, 2.0, 3.5])
@pytest.mark.parametrize("extended", [False, True])
def test_effective_frequency_gives_the_average(alpha, extended):
    # A power law at the effective frequency is its average over the band.
    band = _band()
    center = band.center

    nu_eff = band.effective_frequency(alpha, extended=extended)

    average = band.average(lambda nu: (nu / center) ** alpha, extended=extended)
    assert (nu_eff / center) ** alpha == pytest.approx(average)


def test_effective_frequency_moves_with_the_spectrum():
    # A rising spectrum weights the top of the band, a falling one the bottom.
    band = _band()

    assert band.effective_frequency(3.5) > band.center > band.effective_frequency(-0.7)


def test_effective_frequency_of_a_flat_spectrum_raises():
    with pytest.raises(ValueError, match="cannot be zero"):
        _band().effective_frequency(0.0)


def test_narrow_band_is_a_single_frequency():
    band = Bandpass(
        frequency=np.array([89.38, 89.39, 89.40]), efficiency=np.array([0.0, 1.0, 0.0])
    )

    assert band.center == pytest.approx(89.39)
    assert band.effective_frequency(2.0) == pytest.approx(89.39)
    assert band.average(lambda nu: nu**2) == pytest.approx(89.39**2)


@pytest.mark.parametrize(
    ("frequency", "expected"),
    [(90.0, 90.0), ("0.1 THz", 100.0), ("86 GHz", 86.0)],
)
def test_as_frequency(frequency, expected):
    assert _as_frequency(frequency) == pytest.approx(expected)


def test_as_frequency_of_a_band_is_its_center():
    band = _band()

    assert _as_frequency(band) == band.center
