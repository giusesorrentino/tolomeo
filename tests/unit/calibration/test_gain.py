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
from tolomeo.calibration import AntennaGain, antenna_gain
from tolomeo.calibration._gain import (
    BeamInfo,
    GainInfo,
    _find_peak,
    _gain_info,
    _model_map,
    _resolve_frequency,
    _resolve_gain,
)
from tolomeo.map import MapResult


def _antenna_gain(**kwargs):
    """An AntennaGain with made-up fit results, with the given fields replaced."""
    fields = {
        "gain": 0.028,
        "gain_error": 3.5e-4,
        "gain_model_error": 1.4e-3,
        "flux": 60.0,
        "diameter": 8.2,
        "dilution": 0.92,
        "fwhm_major": 12.5,
        "fwhm_minor": 11.8,
        "angle": 0.0,
        "halo_height": 0.05,
        "halo_fwhm": 40.0,
        "x0": 0.0,
        "y0": 0.0,
        "offset": 0.0,
        "chi2_red": 1.0,
        "n_pixels": 400,
        "source_name": "MARS",
    }
    return AntennaGain(**(fields | kwargs))


# -----------------------------------------------------------------------------
# GainInfo
# -----------------------------------------------------------------------------


def test_gain_info_is_public_in_calibration():
    # Defined in calibration._gain and exported by tolomeo.calibration.
    import tolomeo.calibration

    assert tolomeo.calibration.GainInfo is GainInfo
    assert "GainInfo" in tolomeo.calibration.__all__


def test_gain_info_defaults():
    info = GainInfo(value=0.028)

    assert info.stat_error is None
    assert info.model_error is None
    assert info.calibrator is None


@pytest.mark.parametrize("value", [0.0, -0.5])
def test_gain_info_non_positive_raises(value):
    with pytest.raises(ValidationError, match="greater than 0"):
        GainInfo(value=value)


def test_gain_info_is_frozen():
    with pytest.raises(ValidationError):
        GainInfo(value=0.028).value = 0.03


def test_gain_info_unknown_field_raises():
    # extra="forbid": a misspelled field is an error, not ignored.
    with pytest.raises(ValidationError):
        GainInfo(value=0.028, stat_err=1e-4)


# -----------------------------------------------------------------------------
# BeamInfo
# -----------------------------------------------------------------------------


def test_beam_info_is_public_in_calibration():
    import tolomeo.calibration

    assert tolomeo.calibration.BeamInfo is BeamInfo
    assert "BeamInfo" in tolomeo.calibration.__all__


def test_beam_info_defaults():
    # A round core without halo needs only its two FWHM.
    beam = BeamInfo(fwhm_major=12.0, fwhm_minor=12.0)

    assert (beam.angle, beam.halo_height, beam.halo_fwhm) == (0.0, 0.0, 0.0)


def test_gain_info_without_beam():
    assert GainInfo(value=0.028).beam is None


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
def test_beam_info_invalid_raises(fields):
    with pytest.raises(ValidationError):
        BeamInfo(**fields)


def test_beam_info_is_frozen():
    with pytest.raises(ValidationError):
        BeamInfo(fwhm_major=12.0, fwhm_minor=12.0).angle = 0.5


def test_gain_info_beam_from_a_mapping():
    # As read_gain reads it from the YAML file: a mapping becomes a BeamInfo.
    info = GainInfo(value=0.028, beam={"fwhm_major": 14.0, "fwhm_minor": 12.0})

    assert info.beam == BeamInfo(fwhm_major=14.0, fwhm_minor=12.0)


# -----------------------------------------------------------------------------
# BeamInfo.effective_fwhm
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
    beam = BeamInfo(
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
    beam = BeamInfo(fwhm_major=major, fwhm_minor=minor, halo_fwhm=halo_fwhm)

    assert beam.effective_fwhm == pytest.approx((major, minor), rel=1e-9)


@pytest.mark.parametrize("fwhm", [18.0, 19.3, 27.4])
def test_effective_fwhm_of_a_halo_as_wide_as_the_core(fwhm):
    # Two Gaussians with the same FWHM are one Gaussian, whatever the height.
    beam = BeamInfo(fwhm_major=fwhm, fwhm_minor=fwhm, halo_height=0.3, halo_fwhm=fwhm)

    assert beam.effective_fwhm == pytest.approx((fwhm, fwhm), rel=1e-9)


@pytest.mark.parametrize("halo_fwhm", [40.0, 39.4, 54.4])
def test_effective_fwhm_of_a_beam_that_is_all_halo(halo_fwhm):
    # With a height of 1 the core is gone, and the beam is the round halo.
    beam = BeamInfo(
        fwhm_major=20.0, fwhm_minor=15.0, halo_height=1.0, halo_fwhm=halo_fwhm
    )

    assert beam.effective_fwhm == pytest.approx((halo_fwhm, halo_fwhm), rel=1e-9)


def test_effective_fwhm_is_wider_than_the_core():
    # The beam fitted on Mars on 25 January 2025: the halo widens it by a few
    # arcsec, about 38.4 x 28.5 arcsec instead of 35.8 x 25.5.
    beam = BeamInfo(
        fwhm_major=35.77, fwhm_minor=25.49, halo_height=0.19, halo_fwhm=54.79
    )
    major, minor = beam.effective_fwhm

    assert major == pytest.approx(38.4, abs=0.1)
    assert minor == pytest.approx(28.5, abs=0.1)


# -----------------------------------------------------------------------------
# _gain_info
# -----------------------------------------------------------------------------


def test_gain_info_of_none_is_none():
    assert _gain_info(None) is None


@pytest.mark.parametrize(
    "gain",
    [0.028, "0.028", "28 mK/Jy", 28 * u.mK / u.Jy, "0.028 K/Jy"],
    ids=["float", "str", "str-mK", "quantity", "str-K"],
)
def test_gain_info_of_a_value(gain):
    # A number is in K/Jy, a string or a quantity with a unit is converted to K/Jy;
    # there are no errors and no calibrator.
    info = _gain_info(gain)

    assert info.value == pytest.approx(0.028, rel=1e-12)
    assert info.stat_error is None
    assert info.model_error is None
    assert info.calibrator is None


def test_gain_info_of_an_int():
    assert _gain_info(1).value == 1.0


def test_gain_info_of_an_antenna_gain():
    # The value, the errors and the calibrator come from the fields of AntennaGain:
    # a renamed field shows up here.
    antenna = _antenna_gain()
    info = _gain_info(antenna)

    assert info == GainInfo(
        value=0.028,
        stat_error=3.5e-4,
        model_error=1.4e-3,
        calibrator="MARS",
        beam=BeamInfo(
            fwhm_major=12.5,
            fwhm_minor=11.8,
            angle=0.0,
            halo_height=0.05,
            halo_fwhm=40.0,
        ),
    )


def test_beam_area_is_the_solid_angle_of_the_beam():
    # area = 2 pi [(1 - eta) sigma_x sigma_y + eta sigma_h^2], with
    # sigma = FWHM / sqrt(8 ln 2), the same as the beam_area of AntennaGain.
    antenna = _antenna_gain(angle=23.0)
    info = _gain_info(antenna)
    beam = info.beam
    sigma = 1 / np.sqrt(8 * np.log(2))

    expected = (
        2
        * np.pi
        * sigma**2
        * (
            (1 - beam.halo_height) * beam.fwhm_major * beam.fwhm_minor
            + beam.halo_height * beam.halo_fwhm**2
        )
    )
    assert beam.area == pytest.approx(expected)
    assert beam.area == pytest.approx(antenna.beam_area)
    assert beam.angle == 23.0  # in degrees, as in AntennaGain


def test_gain_info_of_an_antenna_gain_without_model_and_source():
    info = _gain_info(_antenna_gain(gain_model_error=None, source_name=None))

    assert info.model_error is None
    assert info.calibrator is None


def test_gain_info_keeps_a_zero_error():
    # An error of 0 is a value, not a missing one.
    assert _gain_info(_antenna_gain(gain_error=0.0)).stat_error == 0.0


def test_gain_info_of_a_gain_info_is_the_same():
    info = GainInfo(value=0.028, calibrator="URANUS")

    assert _gain_info(info) is info


@pytest.mark.parametrize("gain", [0.0, -1, "-0.5 K/Jy"])
def test_gain_info_non_positive_value_raises(gain):
    with pytest.raises(ValueError, match="greater than 0"):
        _gain_info(gain)


@pytest.mark.parametrize("gain", ["3 Hz", "0.028 Jy/K", "abc"])
def test_gain_info_not_a_gain_raises(gain):
    with pytest.raises(ValueError):
        _gain_info(gain)


def test_gain_info_wrong_type_raises():
    with pytest.raises(TypeError):
        _gain_info([0.028])


# -----------------------------------------------------------------------------
# _resolve_gain
# -----------------------------------------------------------------------------


def test_resolve_gain_without_any_gain():
    assert _resolve_gain(None, None) == (None, None)


def test_resolve_gain_keeps_the_stored_gain():
    # A conversion without a gain keeps the gain of the data, and uses its value.
    current = GainInfo(value=0.5, calibrator="MARS")

    gain_info, value = _resolve_gain(current, None)

    assert gain_info is current
    assert value == 0.5


def test_resolve_gain_new_gain():
    gain_info, value = _resolve_gain(None, _antenna_gain())

    assert gain_info == _gain_info(_antenna_gain())
    assert value == 0.028


def test_resolve_gain_same_value_is_accepted():
    # The same gain in another unit is the same gain.
    gain_info, value = _resolve_gain(GainInfo(value=0.5), "500 mK/Jy")

    assert gain_info.value == pytest.approx(0.5, rel=1e-12)
    assert value == pytest.approx(0.5, rel=1e-12)


def test_resolve_gain_another_value_raises():
    with pytest.raises(
        ValueError, match=r"converted with a gain of 0\.5 K/Jy, not 0\.6"
    ):
        _resolve_gain(GainInfo(value=0.5), 0.6)


def test_gain_info_of_an_antenna_gain_with_mjd():
    # The date of the calibrator goes with the gain.
    assert _gain_info(_antenna_gain(mjd=60765.9201)).mjd == 60765.9201


def test_gain_info_of_an_antenna_gain_with_mean_elevation():
    # The elevation of the calibrator goes with the gain.
    info = _gain_info(_antenna_gain(mean_elevation=35.0))

    assert info.mean_elevation == 35.0


def test_gain_info_of_an_antenna_gain_with_frequency():
    # The frequency of the calibrator goes with the gain, and so does its beam, whose
    # solid angle converts a flux density per beam to a brightness temperature.
    antenna = _antenna_gain(frequency=150.0)
    info = _gain_info(antenna)

    assert info.frequency == 150.0
    assert info.beam.area == pytest.approx(antenna.beam_area)
    assert isinstance(info.beam.area, float)


# -----------------------------------------------------------------------------
# _resolve_frequency
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "current, gain, expected",
    [
        (None, None, None),
        (90.0, None, 90.0),  # data without a gain keep their frequency
        (None, GainInfo(value=0.03), None),  # a gain without a frequency
        (None, GainInfo(value=0.03, frequency=90.0), 90.0),  # that of the gain
        (90.0, GainInfo(value=0.03, frequency=90.0), 90.0),
    ],
)
def test_resolve_frequency(current, gain, expected):
    assert _resolve_frequency(current, gain) == expected


def test_resolve_frequency_of_another_band_raises():
    # A gain of another band would give a wrong flux density.
    with pytest.raises(ValueError, match=r"150 GHz, but the gain was measured at 90"):
        _resolve_frequency(150.0, GainInfo(value=0.03, frequency=90.0))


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

    assert abs(result.gain - gain) < 4 * result.gain_error
    assert result.gain_error < 0.01 * gain
    assert result.gain_model_error is None
    assert result.fwhm_major == pytest.approx(13.0, abs=0.1)
    assert result.fwhm_minor == pytest.approx(11.0, abs=0.1)
    # the angle of the model is in radians, the one of the result in degrees
    assert result.angle == pytest.approx(np.rad2deg(0.3), abs=np.rad2deg(0.02))
    assert result.x0 == pytest.approx(2.5, abs=0.05)
    assert result.y0 == pytest.approx(0.0, abs=0.05)
    assert result.offset == pytest.approx(0.2, abs=0.005)
    assert result.chi2_red == pytest.approx(1.0, abs=0.15)
    assert 0 < result.dilution < 1
    assert result.halo_height == pytest.approx(0.0, abs=0.01)


def test_antenna_gain_names_the_major_axis():
    # The same beam as fitted with the axes swapped: the major one is reported.
    image = synthetic_map(model_params(1.0, fwhm_x=10.0, fwhm_y=14.0), 0.0)

    result = antenna_gain(binned_map(image, 2.0, 0.005), 30.0)

    assert result.fwhm_major == pytest.approx(14.0, abs=0.1)
    assert result.fwhm_minor == pytest.approx(10.0, abs=0.1)
    assert abs(abs(result.angle) - 90) < np.rad2deg(0.02)


def test_antenna_gain_recovers_a_halo():
    # A point source in a core of 13 x 11 arcsec under a halo 8% of the peak and 3.5
    # times wider: the fit returns the gain, the core and the halo.
    gain, flux = 0.03, 50.0
    params = model_params(
        gain * flux, fwhm_x=13.0, fwhm_y=11.0, phi=0.3, eta=0.08, rho=3.5
    )
    image = synthetic_map(params, 0.0)

    result = antenna_gain(binned_map(image, 2.0, 0.005), flux)

    assert abs(result.gain - gain) < 4 * result.gain_error
    assert result.fwhm_major == pytest.approx(13.0, abs=0.2)
    assert result.fwhm_minor == pytest.approx(11.0, abs=0.2)
    assert result.halo_height == pytest.approx(0.08, abs=0.005)
    assert result.halo_fwhm == pytest.approx(3.5 * np.sqrt(13.0 * 11.0), rel=0.03)
    assert "Halo:" in str(result)
    # a flux density given, not the one of a planet: no temperature
    assert result.t_b is None
    assert "T_B" not in str(result)


def test_antenna_gain_of_a_source_off_the_centre():
    # The square of the fit is around the source, not around the centre of the map.
    # The position is from the centre of the map, 1 arcsec from the origin of the
    # model along both axes.
    gain, flux = 0.03, 50.0
    image = synthetic_map(model_params(gain * flux, 30.0, -20.0, 13.0, 11.0, 0.3), 0.0)

    result = antenna_gain(binned_map(image, 2.0, 0.005), flux)

    assert abs(result.gain - gain) < 4 * result.gain_error
    assert result.fwhm_major == pytest.approx(13.0, abs=0.1)
    assert result.x0 == pytest.approx(31.0, abs=0.05)
    assert result.y0 == pytest.approx(-19.0, abs=0.05)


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
        n_iter=1,
        residual=0.0,
        geometry=square_geometry(64, 2.0),
        solver="cg",
        weights=np.ones(image.shape),
        unit="mK",
    )

    result = antenna_gain(sky_map, flux)

    assert result.gain == pytest.approx(gain, rel=0.01)


def test_antenna_gain_of_a_map_not_in_temperature_raises():
    image = synthetic_map(model_params(1.0), 0.0)
    sky_map = MapResult(
        image=image,
        hits=np.full(image.shape, 100, dtype=np.int64),
        n_iter=1,
        residual=0.0,
        geometry=square_geometry(64, 2.0),
        solver="cg",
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
        assert result.gain_model_error is None
    else:
        assert result.gain_model_error == pytest.approx(result.gain * flux_error / flux)


def test_antenna_gain_negative_flux_error_raises():
    image = synthetic_map(model_params(1.5), 0.0)

    with pytest.raises(ValueError, match=r"`flux_error` must not be negative"):
        antenna_gain(binned_map(image, 2.0, 0.005), 50.0, -1.0)


def _fitted_beam(**kwargs):
    """An AntennaGain with made-up fit results and the given beam."""
    fields = {
        "gain": 0.03,
        "gain_error": 1e-4,
        "flux": 7.7,
        "diameter": 3.7,
        "dilution": 0.95,
        "fwhm_major": 14.0,
        "fwhm_minor": 12.0,
        "angle": 0.0,
        "halo_height": 0.0,
        "halo_fwhm": 36.0,
        "x0": 0.0,
        "y0": 0.0,
        "offset": 0.0,
        "chi2_red": 1.0,
        "n_pixels": 400,
    }
    return AntennaGain(**(fields | kwargs))


def test_beam_area_without_halo():
    # One elliptical Gaussian, 1 at its peak: pi FWHM_maj FWHM_min / (4 ln 2), the
    # beam area of radio astronomy. The FWHM of the halo does not count without it.
    expected = np.pi * 14.0 * 12.0 / (4 * np.log(2))

    assert _fitted_beam().beam_area == pytest.approx(expected, rel=1e-12)
    assert _fitted_beam(halo_fwhm=90.0).beam_area == pytest.approx(expected, rel=1e-12)


def test_beam_area_with_halo():
    # The core of height 1 - eta and the halo of height eta, each with its own
    # Gaussian area: here the halo holds more of the area than the core.
    eta = 0.2
    core = np.pi * 14.0 * 12.0 / (4 * np.log(2))
    halo = np.pi * 36.0**2 / (4 * np.log(2))

    beam = _fitted_beam(halo_height=eta)

    assert beam.beam_area == pytest.approx((1 - eta) * core + eta * halo, rel=1e-12)
    assert eta * halo > (1 - eta) * core
