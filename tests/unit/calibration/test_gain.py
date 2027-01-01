import warnings

import astropy.units as u
import numpy as np
import pytest
from pydantic import ValidationError

from tests.common import (
    binned_map,
    fourier_grid,
    model_params,
    square_geometry,
    synthetic_map,
)
from tolomeo._lib.units import _FWHM2SIGMA
from tolomeo.calibration import (
    AntennaGain,
    Beam,
    Calibrator,
    CalibratorFit,
    antenna_gain,
)
from tolomeo.calibration._gain import (
    _as_gain,
    _find_peak,
    _model_map,
    _resolve_frequency,
    _resolve_gain,
)
from tolomeo.instrument import Bandpass
from tolomeo.mapmaking import MapResult, NoiseSims, SolverInfo

# made-up results of a fit
BEAM = Beam(
    fwhm_major=12.5, fwhm_minor=11.8, angle=0.0, halo_height=0.05, halo_fwhm=40.0
)
SOURCE = Calibrator(name="MARS", flux=60.0, diameter=8.2)
FIT = CalibratorFit(
    x0=0.0, y0=0.0, offset=0.0, dilution=0.92, chi2_red=1.0, n_pixels=400
)


def _antenna_gain(**kwargs):
    """An AntennaGain with made-up fit results, with the given fields replaced."""
    fields = {
        "value": 0.028,
        "stat_error": 3.5e-4,
        "model_error": 1.4e-3,
        "beam": BEAM,
        "source": SOURCE,
        "fit": FIT,
    }
    return AntennaGain(**(fields | kwargs))


# -----------------------------------------------------------------------------
# AntennaGain
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["AntennaGain", "Beam", "Calibrator", "CalibratorFit"])
def test_gain_types_are_public_in_calibration(name):
    # Defined in calibration._gain and exported by tolomeo.calibration.
    import tolomeo.calibration
    import tolomeo.calibration._gain

    module = tolomeo.calibration._gain
    assert getattr(tolomeo.calibration, name) is getattr(module, name)
    assert name in tolomeo.calibration.__all__


def test_gain_info_is_gone():
    # AntennaGain is the only type of the gain: the one measured and the one stored.
    import tolomeo.calibration

    assert not hasattr(tolomeo.calibration, "GainInfo")


def test_antenna_gain_defaults():
    # A gain given as a number: only its value is known.
    gain = AntennaGain(value=0.028)

    assert gain.model_dump(exclude_none=True) == {"value": 0.028}


@pytest.mark.parametrize("value", [0.0, -0.5])
def test_antenna_gain_non_positive_raises(value):
    with pytest.raises(ValidationError, match="greater than 0"):
        AntennaGain(value=value)


def test_antenna_gain_is_frozen():
    with pytest.raises(ValidationError):
        AntennaGain(value=0.028).value = 0.03


@pytest.mark.parametrize(
    "field",
    [{"stat_err": 1e-4}, {"gain_error": 1e-4}, {"calibrator": "MARS"}],
    ids=["misspelled", "old_name", "old_calibrator"],
)
def test_antenna_gain_unknown_field_raises(field):
    # extra="forbid": a misspelled field, or one of the old flat ones, is an error.
    with pytest.raises(ValidationError):
        AntennaGain(value=0.028, **field)


def test_antenna_gain_blocks_from_mappings():
    # As read_gain reads them from the YAML file: mappings become the blocks.
    gain = AntennaGain(
        value=0.028,
        beam=BEAM.model_dump(),
        source=SOURCE.model_dump(),
        fit=FIT.model_dump(),
    )

    assert gain == _antenna_gain(stat_error=None, model_error=None)


def test_antenna_gain_summary_of_a_value():
    # A gain given as a number: only the line of the gain.
    assert str(AntennaGain(value=0.028)) == "Gain: 0.028 K/Jy"


def test_antenna_gain_summary_of_a_measured_gain(capsys):
    gain = _antenna_gain(mjd=60765.9201, mean_elevation=35.0)

    gain.info()

    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "Source: MARS (MJD 60765.9201, elevation 35.0 deg)",
        "Gain: 0.028 +/- 0.00035 (stat) +/- 0.0014 (model) K/Jy",
        'Flux density: 60 Jy, diameter 8.20", dilution 0.920',
        'Beam core: FWHM 12.50" x 11.80", major axis at 0.0 deg from x',
        'Halo: height 0.05 of the peak, FWHM 40.0"',
        'Position: (0.00", 0.00") from the centre of the map',
        "Fit: 400 pixels, reduced chi2 1",
    ]


def test_antenna_gain_summary_of_a_planet():
    # The error of the flux density and the temperature of the planet, when known.
    source = Calibrator(
        name="URANUS", flux=3.1, flux_error=0.05, t_b=124.5, t_b_error=1.3
    )

    summary = str(_antenna_gain(source=source))

    assert "Flux density: 3.1 +/- 0.05 Jy (T_B 124.50 K), dilution 0.920" in summary


# -----------------------------------------------------------------------------
# Calibrator and CalibratorFit
# -----------------------------------------------------------------------------


def test_calibrator_defaults():
    # A gain read from the FITS header of a map knows at most the name.
    assert Calibrator().model_dump(exclude_none=True) == {}


@pytest.mark.parametrize(
    "fields",
    [
        {"flux": 0.0},
        {"flux": -2.1},
        {"flux_error": -0.1},
        {"diameter": -1.0},
        {"t_b": 0.0},
        {"t_b_error": -1.0},
        {"radius": 3.0},
    ],
    ids=[
        "zero_flux",
        "negative_flux",
        "negative_flux_error",
        "negative_diameter",
        "zero_t_b",
        "negative_t_b_error",
        "unknown_field",
    ],
)
def test_calibrator_invalid_raises(fields):
    with pytest.raises(ValidationError):
        Calibrator(**fields)


def test_calibrator_fit_needs_all_its_fields():
    # A fit has all its results, or there is no fit.
    with pytest.raises(ValidationError):
        CalibratorFit(x0=0.0, y0=0.0)


# -----------------------------------------------------------------------------
# Beam
# -----------------------------------------------------------------------------


def test_beam_defaults():
    # A round core without halo needs only its two FWHM.
    beam = Beam(fwhm_major=12.0, fwhm_minor=12.0)

    assert (beam.angle, beam.halo_height, beam.halo_fwhm) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "fields",
    [
        {"fwhm_major": 0.0, "fwhm_minor": 12.0},
        {"fwhm_major": 12.0, "fwhm_minor": -1.0},
        {"fwhm_major": 12.0, "fwhm_minor": 12.0, "halo_height": 1.5},
        {"fwhm_major": 12.0, "fwhm_minor": 12.0, "halo_height": -0.1},
        {"fwhm_major": 12.0, "fwhm_minor": 12.0, "halo_fwhm": -40.0},
        {"fwhm_major": 12.0, "fwhm_minor": 12.0, "fwhm": 12.0},
        {"fwhm_major": 12.0, "fwhm_minor": 12.0, "angle": 90.0},
        {"fwhm_major": 12.0, "fwhm_minor": 12.0, "angle": -120.0},
        {"fwhm_major": 12.0, "fwhm_minor": 12.0, "halo_height": 0.2},
    ],
    ids=[
        "zero_major",
        "negative_minor",
        "halo_above_1",
        "negative_halo",
        "negative_halo_fwhm",
        "unknown_field",
        "angle_90",
        "angle_below_-90",
        "halo_without_fwhm",
    ],
)
def test_beam_invalid_raises(fields):
    with pytest.raises(ValidationError):
        Beam(**fields)


def test_beam_is_frozen():
    with pytest.raises(ValidationError):
        Beam(fwhm_major=12.0, fwhm_minor=12.0).angle = 0.5


def test_beam_area_without_halo():
    # One elliptical Gaussian, 1 at its peak: pi FWHM_maj FWHM_min / (4 ln 2), the
    # beam area of radio astronomy. The FWHM of the halo does not count without it.
    expected = np.pi * 14.0 * 12.0 / (4 * np.log(2))

    core = Beam(fwhm_major=14.0, fwhm_minor=12.0)
    unused_halo = Beam(fwhm_major=14.0, fwhm_minor=12.0, halo_fwhm=90.0)

    assert core.area == pytest.approx(expected, rel=1e-12)
    assert unused_halo.area == pytest.approx(expected, rel=1e-12)


def test_beam_area_with_halo():
    # The core of height 1 - eta and the halo of height eta, each with its own
    # Gaussian area: here the halo holds more of the area than the core.
    eta = 0.2
    core = np.pi * 14.0 * 12.0 / (4 * np.log(2))
    halo = np.pi * 36.0**2 / (4 * np.log(2))

    beam = Beam(fwhm_major=14.0, fwhm_minor=12.0, halo_height=eta, halo_fwhm=36.0)

    assert beam.area == pytest.approx((1 - eta) * core + eta * halo, rel=1e-12)
    assert isinstance(beam.area, float)
    assert eta * halo > (1 - eta) * core


# -----------------------------------------------------------------------------
# Beam.effective_fwhm
# -----------------------------------------------------------------------------


def _beam_profile(r, fwhm, halo_height, halo_fwhm):
    """Beam, 1 at its peak, ``r`` arcsec from the centre along an axis of the core."""
    core = 2.0 ** (-4 * r**2 / fwhm**2)
    halo = 2.0 ** (-4 * r**2 / halo_fwhm**2)
    return (1 - halo_height) * core + halo_height * halo


@pytest.mark.parametrize(
    ("major", "minor", "height", "halo"),
    [
        # beams fitted on Uranus and Mars (.tolomeo/gain/outputs), rounded
        (14.29, 12.07, 0.14, 36.07),
        (35.77, 25.49, 0.19, 54.79),
        (18.54, 10.48, 0.29, 30.70),
        # a halo narrower than the core, and one between its two axes
        (20.0, 15.0, 0.3, 8.0),
        (20.0, 10.0, 0.2, 15.0),
        # a halo higher than the core
        (20.0, 15.0, 0.8, 40.0),
    ],
    ids=[
        "uranus",
        "mars",
        "mars_high_halo",
        "narrow_halo",
        "halo_between_axes",
        "high_halo",
    ],
)
def test_effective_fwhm_is_at_half_maximum(major, minor, height, halo):
    # Half of each FWHM is where the beam is 1/2 along that axis of the core, and it
    # is between the FWHM of the core and the one of the halo.
    beam = Beam(
        fwhm_major=major,
        fwhm_minor=minor,
        angle=30.0,
        halo_height=height,
        halo_fwhm=halo,
    )
    effective = beam.effective_fwhm

    assert isinstance(effective, tuple)
    assert len(effective) == 2
    for fwhm, value in zip((beam.fwhm_major, beam.fwhm_minor), effective, strict=True):
        level = _beam_profile(value / 2, fwhm, beam.halo_height, beam.halo_fwhm)
        assert level == pytest.approx(0.5, abs=1e-9)
        assert min(fwhm, beam.halo_fwhm) <= value <= max(fwhm, beam.halo_fwhm)


# In the next three tests half of the FWHM is exactly at an end of the interval
# between the FWHM of the core and the one of the halo. With FWHM as 13.7, 19.3, 27.4,
# 39.4 or 54.4 the beam there is not exactly 1/2 in floating point, but a few 1e-17
# above or below it: the search of the root must not depend on that.


@pytest.mark.parametrize(
    ("major", "minor", "halo_fwhm"),
    [(20.0, 12.0, 0.0), (20.0, 12.0, 40.0), (19.3, 13.7, 40.0)],
    ids=["no_fwhm", "with_fwhm", "with_fwhm_rounding"],
)
def test_effective_fwhm_without_halo_is_the_core(major, minor, halo_fwhm):
    # A halo of height 0 changes nothing, even with a FWHM of 0.
    beam = Beam(fwhm_major=major, fwhm_minor=minor, halo_fwhm=halo_fwhm)

    assert beam.effective_fwhm == pytest.approx((major, minor), rel=1e-9)


@pytest.mark.parametrize("fwhm", [18.0, 19.3, 27.4])
def test_effective_fwhm_of_a_halo_as_wide_as_the_core(fwhm):
    # Two Gaussians with the same FWHM are one Gaussian, whatever the height.
    beam = Beam(fwhm_major=fwhm, fwhm_minor=fwhm, halo_height=0.3, halo_fwhm=fwhm)

    assert beam.effective_fwhm == pytest.approx((fwhm, fwhm), rel=1e-9)


@pytest.mark.parametrize("halo_fwhm", [40.0, 39.4, 54.4])
def test_effective_fwhm_of_a_beam_that_is_all_halo(halo_fwhm):
    # With a height of 1 the core is gone, and the beam is the round halo.
    beam = Beam(fwhm_major=20.0, fwhm_minor=15.0, halo_height=1.0, halo_fwhm=halo_fwhm)

    assert beam.effective_fwhm == pytest.approx((halo_fwhm, halo_fwhm), rel=1e-9)


def test_effective_fwhm_is_wider_than_the_core():
    # The beam fitted on Mars on 25 January 2025: the halo widens it by a few
    # arcsec, about 38.4 x 28.5 arcsec instead of 35.8 x 25.5.
    beam = Beam(fwhm_major=35.77, fwhm_minor=25.49, halo_height=0.19, halo_fwhm=54.79)
    major, minor = beam.effective_fwhm

    assert major == pytest.approx(38.4, abs=0.1)
    assert minor == pytest.approx(28.5, abs=0.1)


# -----------------------------------------------------------------------------
# _as_gain
# -----------------------------------------------------------------------------


def test_as_gain_of_none_is_none():
    assert _as_gain(None) is None


@pytest.mark.parametrize(
    "gain",
    [0.028, "0.028", "28 mK/Jy", 28 * u.mK / u.Jy, "0.028 K/Jy"],
    ids=["float", "str", "str-mK", "quantity", "str-K"],
)
def test_as_gain_of_a_value(gain):
    # A number is in K/Jy, a string or a quantity with a unit is converted to K/Jy;
    # nothing else is known.
    result = _as_gain(gain)

    assert result.value == pytest.approx(0.028, rel=1e-12)
    assert result.model_dump(exclude_none=True).keys() == {"value"}


def test_as_gain_of_an_int():
    assert _as_gain(1).value == 1.0


def test_as_gain_of_an_antenna_gain_is_the_same():
    # The gain of antenna_gain, of a gain file or of other data, with its source and
    # its fit.
    gain = _antenna_gain()

    assert _as_gain(gain) is gain


@pytest.mark.parametrize("gain", [0.0, -1, "-0.5 K/Jy"])
def test_as_gain_non_positive_value_raises(gain):
    with pytest.raises(ValueError, match="greater than 0"):
        _as_gain(gain)


@pytest.mark.parametrize("gain", ["3 Hz", "0.028 Jy/K", "abc"])
def test_as_gain_not_a_gain_raises(gain):
    with pytest.raises(ValueError):
        _as_gain(gain)


def test_as_gain_wrong_type_raises():
    with pytest.raises(TypeError):
        _as_gain([0.028])


# -----------------------------------------------------------------------------
# _resolve_gain
# -----------------------------------------------------------------------------


def test_resolve_gain_without_any_gain():
    assert _resolve_gain(None, None) == (None, None)


def test_resolve_gain_keeps_the_stored_gain():
    # A conversion without a gain keeps the gain of the data, before and after.
    current = AntennaGain(value=0.5, source=Calibrator(name="MARS"))

    before, after = _resolve_gain(current, None)

    assert before is current
    assert after is current


def test_resolve_gain_new_gain():
    # Data without a gain: the gain of antenna_gain is the one of the conversion,
    # stored as it is, with its source and its fit.
    gain = _antenna_gain()

    before, after = _resolve_gain(None, gain)

    assert before is gain
    assert after is gain


def test_resolve_gain_same_value_is_accepted():
    # The same gain in another unit is the same gain: no warning (an error in the
    # tests).
    current = AntennaGain(value=0.5)

    before, after = _resolve_gain(current, "500 mK/Jy")

    assert before is current
    assert after.value == pytest.approx(0.5, rel=1e-12)


def test_resolve_gain_another_value_warns():
    # A recalibration: the data go back with the gain they have, on with the new one.
    current = AntennaGain(value=0.5)

    with pytest.warns(
        RuntimeWarning, match=r"converted with a gain of 0\.5 K/Jy, not 0\.6"
    ):
        before, after = _resolve_gain(current, 0.6)

    assert before is current
    assert after == AntennaGain(value=0.6)


# -----------------------------------------------------------------------------
# _resolve_frequency
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "current, gain, expected",
    [
        (None, None, None),
        (90.0, None, 90.0),  # data without a gain keep their frequency
        (None, AntennaGain(value=0.03), None),  # a gain without a frequency
        (None, AntennaGain(value=0.03, frequency=90.0), 90.0),  # that of the gain
        (90.0, AntennaGain(value=0.03, frequency=90.0), 90.0),
    ],
)
def test_resolve_frequency(current, gain, expected):
    assert _resolve_frequency(current, gain) == expected


def test_resolve_frequency_of_another_band_warns():
    # A gain of another band is not the one of the data: they keep their frequency.
    gain = AntennaGain(value=0.03, frequency=90.0)

    with pytest.warns(
        RuntimeWarning, match=r"150 GHz, but the gain was measured at 90"
    ):
        frequency = _resolve_frequency(150.0, gain)

    assert frequency == 150.0


_BAND = Bandpass(
    frequency=np.array([80.0, 90.0, 100.0]), efficiency=np.array([0.5, 1.0, 0.5])
)


@pytest.mark.parametrize(
    "current, gain",
    [
        (_BAND, AntennaGain(value=0.03, frequency=90.0)),  # same center
        (90.0, AntennaGain(value=0.03, frequency=_BAND)),
        (_BAND, AntennaGain(value=0.03, frequency=_BAND)),
        (_BAND, None),
    ],
    ids=["band_and_frequency", "frequency_and_band", "two_bands", "band_alone"],
)
def test_resolve_frequency_with_bands_keeps_that_of_the_data(current, gain):
    # A frequency and a band, or two bands, are compared by their centers: the same
    # one gives no warning, and the data keep their own.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _resolve_frequency(current, gain) is current


def test_resolve_frequency_takes_the_band_of_the_gain():
    # Data without a frequency take the band of the gain, not its center.
    assert _resolve_frequency(None, AntennaGain(value=0.03, frequency=_BAND)) is _BAND


def test_resolve_frequency_of_a_band_of_another_center_warns():
    # The message gives the two centers.
    with pytest.warns(
        RuntimeWarning, match=r"150 GHz, but the gain was measured at 90 GHz"
    ):
        frequency = _resolve_frequency(150.0, AntennaGain(value=0.03, frequency=_BAND))

    assert frequency == 150.0


# -----------------------------------------------------------------------------
# model of the map
# -----------------------------------------------------------------------------


def test_model_map_of_a_point_source_peaks_at_its_amplitude():
    # With pixels much smaller than the beam, the peak is A, at the centre of the
    # pixel [n // 2, n // 2].
    kx, ky = fourier_grid(400, 0.25)

    image = _model_map(model_params(2.0), kx, ky, 0.0, 0.25)

    assert image.max() == pytest.approx(2.0, rel=1e-3)
    assert np.unravel_index(image.argmax(), image.shape) == (200, 200)


@pytest.mark.parametrize("diameter", [4.0, 10.0, 25.0])
def test_model_map_of_a_disc_is_diluted(diameter):
    # The peak of a uniform disc in a round Gaussian beam is A (1 - e^-x) / x, with
    # x = ln 2 (diameter / FWHM)^2.
    kx, ky = fourier_grid(400, 0.25)
    x = np.log(2) * (diameter / 12.0) ** 2

    image = _model_map(model_params(1.0), kx, ky, diameter, 0.25)

    assert image[200, 200] == pytest.approx((1 - np.exp(-x)) / x, rel=2e-3)


def test_model_map_pixels_lower_the_peak():
    # Pixels of 4 arcsec spread a point source in a beam of 12 arcsec: its peak is the
    # Gaussian averaged over the pixel, 0.950 of A.
    kx, ky = fourier_grid(64, 4.0)

    image = _model_map(model_params(1.0), kx, ky, 0.0, 4.0)

    assert image[32, 32] == pytest.approx(0.950, abs=0.002)


def test_model_map_with_a_halo_peaks_at_its_amplitude():
    # The core and the halo add to 1 at the centre: the peak of a point source is A
    # whatever the height of the halo.
    kx, ky = fourier_grid(400, 0.25)

    image = _model_map(model_params(2.0, eta=0.1, rho=4.0), kx, ky, 0.0, 0.25)

    assert image[200, 200] == pytest.approx(2.0, rel=1e-3)


def test_model_map_sums_to_the_solid_angle_of_the_beam():
    # A point source of A = 1 sums to the solid angle of the beam,
    # 2 pi [(1 - eta) sx sy + eta sh^2] with sh = rho sqrt(sx sy). The halo, 5% of the
    # peak but four times wider, carries almost half of it.
    pixel, eta, rho = 1.0, 0.05, 4.0
    sx, sy = 13.0 * _FWHM2SIGMA, 11.0 * _FWHM2SIGMA
    solid_angle = 2 * np.pi * ((1 - eta) * sx * sy + eta * rho**2 * sx * sy)
    kx, ky = fourier_grid(256, pixel)

    params = model_params(1.0, fwhm_x=13.0, fwhm_y=11.0, eta=eta, rho=rho)
    image = _model_map(params, kx, ky, 0.0, pixel)

    assert image.sum() * pixel**2 == pytest.approx(solid_angle, rel=1e-9)


# -----------------------------------------------------------------------------
# the source in the map
# -----------------------------------------------------------------------------


def test_find_peak_of_a_source_off_the_centre():
    # 30 arcsec right and 20 arcsec down of the origin of the model, the centre of
    # the pixel [32, 32]: with pixels of 2 arcsec, row 22 and column 47.
    image = synthetic_map(model_params(1.0, x0=30.0, y0=-20.0), 0.0)

    assert _find_peak(binned_map(image, 2.0, 0.005), 12.0) == (22, 47)


def test_find_peak_ignores_a_hot_pixel():
    # A pixel three times as bright as the source: the beam dilutes it by about
    # 2 pi sigma^2 = 41 pixels, and the source wins.
    image = synthetic_map(model_params(1.0), 0.0)
    image[10, 50] = 3.0

    assert _find_peak(binned_map(image, 2.0, 0.005), 12.0) == (32, 32)


def test_find_peak_skips_the_pixels_without_data():
    # NaN on a side of the map, as gls_map leaves where there are no hits, with a few
    # bright isolated pixels in it, as at a ragged edge: they have data under much
    # less than half of the beam, so they are not used, and the NaN do not spread.
    image = synthetic_map(model_params(1.0, x0=10.0, y0=6.0), 0.0)
    image[:, :10] = np.nan
    image[5::12, 2] = 5.0

    assert _find_peak(binned_map(image, 2.0, 0.005), 12.0) == (35, 37)


def test_find_peak_of_a_map_without_data_raises():
    image = np.full((64, 64), np.nan)

    with pytest.raises(ValueError, match="no source to find"):
        _find_peak(binned_map(image, 2.0, 0.005), 12.0)


# -----------------------------------------------------------------------------
# fit
# -----------------------------------------------------------------------------


def test_antenna_gain_recovers_a_synthetic_map():
    # A disc of 6 arcsec in an elliptical beam, with white noise: the fit returns the
    # gain, the beam and the position. The origin of the model is the centre of the
    # pixel [32, 32], 1 arcsec from the centre of the map along both axes.
    gain, flux, diameter = 0.03, 50.0, 6.0
    image = synthetic_map(
        model_params(gain * flux, 1.5, -1.0, 13.0, 11.0, 0.3, 0.2), diameter
    )

    result = antenna_gain(binned_map(image, 2.0, 0.005), flux, diameter=diameter)

    assert abs(result.value - gain) < 4 * result.stat_error
    assert result.stat_error < 0.01 * gain
    assert result.model_error is None
    assert result.beam.fwhm_major == pytest.approx(13.0, abs=0.1)
    assert result.beam.fwhm_minor == pytest.approx(11.0, abs=0.1)
    # the angle of the model is in radians, the one of the result in degrees
    assert result.beam.angle == pytest.approx(np.rad2deg(0.3), abs=np.rad2deg(0.02))
    assert result.fit.x0 == pytest.approx(2.5, abs=0.05)
    assert result.fit.y0 == pytest.approx(0.0, abs=0.05)
    assert result.fit.offset == pytest.approx(0.2, abs=0.005)
    assert result.fit.chi2_red == pytest.approx(1.0, abs=0.15)
    assert 0 < result.fit.dilution < 1
    assert result.beam.halo_height == pytest.approx(0.0, abs=0.01)
    # the source as given, without a name: a binned map has none
    assert result.source == Calibrator(flux=flux, diameter=diameter)


def test_antenna_gain_names_the_major_axis():
    # The same beam as fitted with the axes swapped: the major one is reported.
    image = synthetic_map(model_params(1.0, fwhm_x=10.0, fwhm_y=14.0), 0.0)

    result = antenna_gain(binned_map(image, 2.0, 0.005), 30.0)

    assert result.beam.fwhm_major == pytest.approx(14.0, abs=0.1)
    assert result.beam.fwhm_minor == pytest.approx(10.0, abs=0.1)
    assert abs(abs(result.beam.angle) - 90) < np.rad2deg(0.02)


def _point_source_map(peak):
    """A point source of the given peak in a round beam of 12 arcsec, with noise."""
    return binned_map(synthetic_map(model_params(peak), 0.0), 2.0, 0.005)


# a band like the one of MISTRAL, and one so narrow that it is 89.39 GHz
_WIDE = Bandpass(
    frequency=np.linspace(72.0, 108.0, 181),
    efficiency=np.exp(-0.5 * ((np.linspace(72.0, 108.0, 181) - 89.4) / 6.0) ** 2),
)
_NARROW = Bandpass(
    frequency=np.array([89.38, 89.39, 89.40]), efficiency=np.array([0.0, 1.0, 0.0])
)


def test_antenna_gain_over_a_band_with_a_spectral_index():
    # The flux density given is the one at the center: the gain is divided by its
    # average over the band, S C(alpha), and so is its error.
    gain, flux, alpha = 0.03, 50.0, -0.7
    correction = _WIDE.color_correction(alpha)
    sky_map = _point_source_map(gain * flux * correction)

    result = antenna_gain(sky_map, flux, 1.0, frequency=_WIDE, spectral_index=alpha)

    assert abs(result.value - gain) < 4 * result.stat_error
    assert result.source.flux == pytest.approx(flux * correction)
    assert result.source.flux_error == pytest.approx(correction)
    assert result.source.spectral_index == alpha
    assert result.frequency is _WIDE  # the gain keeps the band
    single = antenna_gain(sky_map, flux * correction, frequency=89.39)
    assert result.value == pytest.approx(single.value, rel=1e-12)


def test_antenna_gain_narrow_band_is_a_single_frequency():
    sky_map = _point_source_map(0.03 * 50.0)

    band = antenna_gain(sky_map, 50.0, frequency=_NARROW, spectral_index=-0.7)
    single = antenna_gain(sky_map, 50.0, frequency=89.39)

    assert band.value == pytest.approx(single.value, rel=1e-9)


def test_antenna_gain_band_without_spectral_index_takes_the_flux_as_it_is():
    # Without an index the flux density is already the average over the band.
    sky_map = _point_source_map(0.03 * 50.0)

    result = antenna_gain(sky_map, 50.0, frequency=_WIDE)

    assert result.source.flux == 50.0
    assert result.source.spectral_index is None
    assert result.value == pytest.approx(antenna_gain(sky_map, 50.0).value)


@pytest.mark.parametrize("frequency", [None, 90.0, "90 GHz"])
def test_antenna_gain_spectral_index_without_a_band_raises(frequency):
    with pytest.raises(ValueError, match="needs a band"):
        antenna_gain(
            _point_source_map(1.5), 50.0, frequency=frequency, spectral_index=-0.7
        )


def test_antenna_gain_recovers_a_halo():
    # A point source in a core of 13 x 11 arcsec under a halo 8% of the peak and 3.5
    # times wider: the fit returns the gain, the core and the halo.
    gain, flux = 0.03, 50.0
    params = model_params(
        gain * flux, fwhm_x=13.0, fwhm_y=11.0, phi=0.3, eta=0.08, rho=3.5
    )
    image = synthetic_map(params, 0.0)

    result = antenna_gain(binned_map(image, 2.0, 0.005), flux)

    assert abs(result.value - gain) < 4 * result.stat_error
    assert result.beam.fwhm_major == pytest.approx(13.0, abs=0.2)
    assert result.beam.fwhm_minor == pytest.approx(11.0, abs=0.2)
    assert result.beam.halo_height == pytest.approx(0.08, abs=0.005)
    assert result.beam.halo_fwhm == pytest.approx(3.5 * np.sqrt(13.0 * 11.0), rel=0.03)
    assert "Halo:" in str(result)
    # a flux density given, not the one of a planet: no temperature
    assert result.source.t_b is None
    assert "T_B" not in str(result)


def test_antenna_gain_of_a_source_off_the_centre():
    # The square of the fit is around the source, not around the centre of the map.
    # The position is from the centre of the map, 1 arcsec from the origin of the
    # model along both axes.
    gain, flux = 0.03, 50.0
    image = synthetic_map(model_params(gain * flux, 30.0, -20.0, 13.0, 11.0, 0.3), 0.0)

    result = antenna_gain(binned_map(image, 2.0, 0.005), flux)

    assert abs(result.value - gain) < 4 * result.stat_error
    assert result.beam.fwhm_major == pytest.approx(13.0, abs=0.1)
    assert result.fit.x0 == pytest.approx(31.0, abs=0.05)
    assert result.fit.y0 == pytest.approx(-19.0, abs=0.05)


def test_antenna_gain_of_a_source_at_the_edge_raises():
    # Two pixels from the edge: no square of at least 3 pixels around the source.
    image = synthetic_map(model_params(1.0, x0=60.0), 0.0)

    with pytest.raises(ValueError, match="too close to the edge"):
        antenna_gain(binned_map(image, 2.0, 0.005), 10.0)


def test_antenna_gain_without_room_for_a_halo_raises():
    # A square of 16 arcsec from the centre holds no halo 1.5 times wider than a
    # beam of 12 arcsec.
    image = synthetic_map(model_params(1.0), 0.0)

    with pytest.raises(ValueError, match="no room for a halo"):
        antenna_gain(binned_map(image, 2.0, 0.005), 10.0, fit_radius=16.0)


def test_antenna_gain_with_a_halo_wider_than_the_square_raises():
    # A halo 8 times wider than the core in a square of 40 arcsec, which holds one
    # at most 3.3 times wider: the fit stops at the edge, where the halo is a level.
    image = synthetic_map(model_params(1.0, eta=0.1, rho=8.0), 0.0, n=128)

    with pytest.raises(ValueError, match="as wide as the fit window"):
        antenna_gain(binned_map(image, 2.0, 0.005), 10.0, fit_radius=40.0)


def test_antenna_gain_of_a_map_in_mk_is_in_k_per_jy():
    gain, flux = 0.03, 20.0
    image = 1000 * synthetic_map(model_params(gain * flux), 0.0)
    hits = np.full(image.shape, 100, dtype=np.int64)
    sky_map = MapResult(
        image=image,
        hits=hits,
        geometry=square_geometry(64, 2.0),
        solver=SolverInfo(name="cg", n_iter=1, residual=0.0),
        weights=np.ones(image.shape),
        unit="mK",
    )

    result = antenna_gain(sky_map, flux)

    assert result.value == pytest.approx(gain, rel=0.01)


def test_antenna_gain_uses_the_error_of_the_map():
    # White noise of 5 mK: with that error the reduced chi2 is 1. The weights are wrong
    # on purpose, and they would make it 25 times smaller.
    noise = 0.005
    image = synthetic_map(model_params(0.6), 0.0, noise=noise)
    sky_map = MapResult(
        image=image,
        hits=np.full(image.shape, 100, dtype=np.int64),
        geometry=square_geometry(64, 2.0),
        solver=SolverInfo(name="cg", n_iter=1, residual=0.0),
        weights=np.full(image.shape, (5 * noise) ** -2),
        error=np.full(image.shape, noise),
        unit="K",
    )

    result = antenna_gain(sky_map, 20.0)

    assert result.fit.chi2_red == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize(
    "factor, expected", [(2.0, 2.0), (0.5, 1.0)], ids=["too_large", "too_small"]
)
def test_antenna_gain_error_of_the_map_is_never_made_smaller(factor, expected):
    # The error of the map is ``factor`` times the real noise. Too large (reduced chi2
    # 0.25) it stays as it is, and the error of the gain is twice the one of the weights,
    # which take the level of the noise from the fit; too small (4) it is scaled to it.
    noise = 0.005
    # with a halo: without one its width changes nothing, the fit leaves it anywhere, and
    # the error of the gain depends on where
    image = synthetic_map(model_params(0.6, eta=0.13, rho=3.0), 0.0, noise=noise)
    from_weights = MapResult(
        image=image,
        hits=np.full(image.shape, 100, dtype=np.int64),
        geometry=square_geometry(64, 2.0),
        solver=SolverInfo(name="cg", n_iter=1, residual=0.0),
        weights=np.ones(image.shape),
        unit="K",
    )
    error = np.full(image.shape, factor * noise)
    from_error = from_weights.model_copy(update={"error": error})

    reference = antenna_gain(from_weights, 20.0)
    result = antenna_gain(from_error, 20.0)

    assert result.value == pytest.approx(reference.value, rel=1e-4)
    assert result.stat_error / reference.stat_error == pytest.approx(expected, rel=0.05)


def test_antenna_gain_of_a_binned_map_takes_the_median_noise():
    # Near a bright source the error of a binned map also holds the signal: a few pixels
    # with a larger one do not change the fit.
    sky_map = binned_map(synthetic_map(model_params(0.6), 0.0), 2.0, 0.005)
    error = sky_map.error.copy()
    error[30:35, 30:35] *= 20

    expected = antenna_gain(sky_map, 20.0)
    result = antenna_gain(sky_map.model_copy(update={"error": error}), 20.0)

    assert result == expected


def test_antenna_gain_of_a_destriped_map_takes_its_error():
    # Its error comes from simulations: it is used pixel by pixel, as for the GLS map.
    sky_map = binned_map(synthetic_map(model_params(0.6), 0.0), 2.0, 0.005)
    error = sky_map.error.copy()
    error[30:35, 30:35] *= 20
    noise_sims = NoiseSims(n_sims=20, error_from="data")
    destriped = sky_map.model_copy(update={"error": error, "noise_sims": noise_sims})
    solver = SolverInfo(name="cg", n_iter=9, residual=1e-6)

    result = antenna_gain(destriped, 20.0)

    assert result == antenna_gain(destriped.model_copy(update={"solver": solver}), 20.0)
    assert result != antenna_gain(sky_map, 20.0)


def test_antenna_gain_of_a_map_not_in_temperature_raises():
    image = synthetic_map(model_params(1.0), 0.0)
    sky_map = MapResult(
        image=image,
        hits=np.full(image.shape, 100, dtype=np.int64),
        geometry=square_geometry(64, 2.0),
        solver=SolverInfo(name="cg", n_iter=1, residual=0.0),
        unit="rad",
    )

    with pytest.raises(ValueError, match="not a temperature"):
        antenna_gain(sky_map, 10.0)


def test_antenna_gain_without_source_raises():
    image = np.zeros((64, 64))

    with pytest.raises(ValueError, match="No source"):
        antenna_gain(binned_map(image, 2.0, 0.005), 10.0)


@pytest.mark.parametrize("flux_error", [None, 0.0, 1.5])
def test_antenna_gain_flux_error(flux_error):
    # The relative error of the flux density is that of the gain; None: not known.
    flux = 50.0
    image = synthetic_map(model_params(0.03 * flux), 0.0)

    result = antenna_gain(binned_map(image, 2.0, 0.005), flux, flux_error)

    if flux_error is None:
        assert result.model_error is None
    else:
        assert result.model_error == pytest.approx(result.value * flux_error / flux)


def test_antenna_gain_negative_flux_error_raises():
    image = synthetic_map(model_params(1.5), 0.0)

    with pytest.raises(ValueError, match=r"`flux_error` must not be negative"):
        antenna_gain(binned_map(image, 2.0, 0.005), 50.0, -1.0)


def test_antenna_gain_with_zero_amplitude_raises(monkeypatch):
    # The amplitude stops at its lower bound, 0: no source, and no positive gain.
    import tolomeo.calibration._gain as module

    real = module.least_squares

    def at_zero(*args, **kwargs):
        fit = real(*args, **kwargs)
        fit.x[0] = 0.0
        return fit

    monkeypatch.setattr(module, "least_squares", at_zero)
    image = synthetic_map(model_params(1.5), 0.0)

    with pytest.raises(ValueError, match="fitted amplitude is 0"):
        antenna_gain(binned_map(image, 2.0, 0.005), 50.0)
