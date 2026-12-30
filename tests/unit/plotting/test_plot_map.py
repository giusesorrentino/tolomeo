import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits
from astropy.stats import mad_std
from astropy.visualization.wcsaxes import WCSAxes
from astropy.wcs import WCS
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse

from tests.common import DEC0, RA0
from tolomeo.calibration import Beam
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import MapResult, SolverInfo
from tolomeo.plotting import plot_map, plot_overlay
from tolomeo.plotting._map import _contour_levels, _smooth

rng = np.random.default_rng(31)

NX, NY = 20, 16
GEOMETRY = MapGeometry(nx=NX, ny=NY, pixel_size=6.0, center=(RA0, DEC0))


def _map_result(
    image=None, hits=None, unit=None, temperature_type=None, error=None, weights=None
):
    """A MapResult with a Gaussian source on noise, every pixel observed 10 times."""
    if image is None:
        y, x = np.mgrid[:NY, :NX]
        image = 5 * np.exp(-((x - NX / 2) ** 2 + (y - NY / 2) ** 2) / 8)
        image += 0.1 * rng.standard_normal((NY, NX))
    return MapResult(
        image=image,
        hits=np.full((NY, NX), 10) if hits is None else hits,
        geometry=GEOMETRY,
        solver=SolverInfo(name="cg", n_iter=5, residual=1e-4),
        unit=unit,
        temperature_type=temperature_type,
        error=error,
        weights=weights,
    )


def _image_data(fig):
    """The array drawn by ``imshow`` on the main axes."""
    return fig.axes[0].get_images()[0].get_array()


# -----------------------------------------------------------------------------
# _smooth
# -----------------------------------------------------------------------------


def test_smooth_keeps_a_constant_map():
    # Also next to a hole and at the edges; a NaN of the image does not spread.
    weights = rng.uniform(1, 5, (NY, NX))
    weights[5:8, 6:9] = 0
    image = np.where(weights > 0, 3.0, np.nan)

    smoothed, error = _smooth(image, weights, sigma=2.0)

    np.testing.assert_allclose(smoothed, image, rtol=1e-12)
    np.testing.assert_array_equal(np.isnan(error), weights == 0)


def test_smooth_is_the_weighted_mean():
    # Against the sums of the docstring, pixel by pixel. The weights change by a factor
    # of 20 in the middle of the map: with equal ones the sums of g and g**2 would be
    # proportional, and a wrong width of the second would not be seen.
    sigma = 1.5
    weights = rng.uniform(1, 2, (NY, NX))
    weights[:, NX // 2 :] *= 20
    image = rng.standard_normal((NY, NX))
    y, x = np.mgrid[:NY, :NX]

    smoothed, error = _smooth(image, weights, sigma)

    for iy, ix in [(0, 0), (8, 9), (8, 10), (4, 8), (NY - 1, 12)]:
        r2 = (x - ix) ** 2 + (y - iy) ** 2
        gw = np.exp(-r2 / (2 * sigma**2)) / (2 * np.pi * sigma**2) * weights
        assert smoothed[iy, ix] == pytest.approx(
            np.sum(gw * image) / np.sum(gw), abs=1e-3
        )
        assert error[iy, ix] == pytest.approx(
            np.sqrt(np.sum(gw**2 / weights)) / np.sum(gw), rel=1e-3
        )


def test_smooth_does_not_depend_on_the_unit():
    # From K to nK the weights become 1e18 times smaller: small is not zero.
    weights = rng.uniform(1, 5, (NY, NX))
    image = rng.standard_normal((NY, NX))

    smoothed, error = _smooth(image, weights, sigma=2.0)
    smoothed_nk, error_nk = _smooth(1e9 * image, weights / 1e18, sigma=2.0)

    np.testing.assert_allclose(smoothed_nk, 1e9 * smoothed, rtol=1e-9)
    np.testing.assert_allclose(error_nk, 1e9 * error, rtol=1e-9)


# -----------------------------------------------------------------------------
# plot_map
# -----------------------------------------------------------------------------


def test_plot_map_returns_figure():
    fig = plot_map(_map_result())

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2  # the map and its colorbar

    plt.close(fig)


@pytest.mark.parametrize(
    ("unit", "label"),
    [
        (None, "Signal [arbitrary units]"),
        ("K", r"Antenna Temperature [$\mathrm{K}_\mathrm{RJ}$]"),
        ("uK", r"Antenna Temperature [$\mathrm{\mu K}_\mathrm{RJ}$]"),
        ("mJy beam-1", r"Surface brightness [$\mathrm{mJy\,beam^{-1}}$]"),
        ("Jy pix-1", r"Surface brightness [$\mathrm{Jy\,pix^{-1}}$]"),
        ("MJy sr-1", r"Surface brightness [$\mathrm{MJy\,sr^{-1}}$]"),
        ("rad", r"Phase [$\mathrm{rad}$]"),
        ("Hz", r"Signal [$\mathrm{Hz}$]"),
        ("K_RJ", r"Signal [K\_RJ]"),  # not a FITS unit: shown as it is, escaped
    ],
)
def test_plot_map_label_from_unit(unit, label):
    fig = plot_map(_map_result(unit=unit))

    assert fig.axes[1].get_ylabel() == label

    plt.close(fig)


@pytest.mark.parametrize(
    ("temperature_type", "label"),
    [
        (None, r"Antenna Temperature [$\mathrm{mK}_\mathrm{RJ}$]"),
        ("antenna", r"Antenna Temperature [$\mathrm{mK}_\mathrm{RJ}$]"),
        ("brightness", r"Brightness Temperature [$\mathrm{mK}_\mathrm{RJ}$]"),
        ("cmb", r"Temperature [$\mathrm{mK}_\mathrm{CMB}$]"),
    ],
)
def test_plot_map_label_from_temperature_type(temperature_type, label):
    # The scale of a map in a temperature names the label and the subscript of its
    # unit; without a scale it is T_A*.
    fig = plot_map(_map_result(unit="mK", temperature_type=temperature_type))

    assert fig.axes[1].get_ylabel() == label

    plt.close(fig)


def test_plot_map_explicit_label():
    fig = plot_map(_map_result(unit="K"), label="Flux")

    assert fig.axes[1].get_ylabel() == "Flux"

    plt.close(fig)


@pytest.mark.parametrize("field", ["error", "weights", "hits"])
def test_plot_map_field_is_drawn_as_it_is(field):
    # Check that the offset is not subtracted from the maps that are not the image.
    result = _map_result(
        error=rng.uniform(1, 2, (NY, NX)), weights=rng.uniform(1, 2, (NY, NX))
    )

    fig = plot_map(result, field)

    np.testing.assert_array_equal(_image_data(fig), getattr(result, field))

    plt.close(fig)


def test_plot_map_snr():
    # The offset goes away from the image before the division by the error.
    result = _map_result(error=rng.uniform(1, 2, (NY, NX)))

    fig = plot_map(result, "snr")

    expected = (result.image - np.median(result.image)) / result.error
    np.testing.assert_allclose(_image_data(fig), expected, rtol=1e-12)

    plt.close(fig)


@pytest.mark.parametrize(
    "field, unit, label",
    [
        ("error", "mK", r"Error [$\mathrm{mK}_\mathrm{RJ}$]"),
        ("error", None, "Error [arbitrary units]"),
        ("weights", "mK", r"Weight [$\propto 1/(\mathrm{mK}_\mathrm{RJ})^2$]"),
        ("weights", None, "Weight [arbitrary units]"),
        ("hits", "mK", "Hits"),
        ("snr", "mK", "SNR"),
    ],
)
def test_plot_map_label_of_a_field(field, unit, label):
    ones = np.ones((NY, NX))

    fig = plot_map(_map_result(unit=unit, error=ones, weights=ones), field)

    assert fig.axes[1].get_ylabel() == label

    plt.close(fig)


@pytest.mark.parametrize("field", ["error", "weights", "snr"])
def test_plot_map_missing_field_raises(field):
    with pytest.raises(ValueError, match=r"The map has no `(error|weights)`"):
        plot_map(_map_result(), field)


def test_plot_map_invalid_field_raises():
    with pytest.raises(ValueError, match=r"`field` must be"):
        plot_map(_map_result(), "geometry")


def test_plot_map_offset_coords_extent():
    # Check that the "offset" axes span the map in arcmin, centred on zero.
    fig = plot_map(_map_result(), coords="offset")

    half_x, half_y = NX * 6.0 / 2 / 60, NY * 6.0 / 2 / 60
    extent = fig.axes[0].get_images()[0].get_extent()
    np.testing.assert_allclose(extent, [-half_x, half_x, -half_y, half_y])

    plt.close(fig)


def test_plot_map_world_coords():
    fig = plot_map(_map_result(), coords="world")

    assert isinstance(fig.axes[0], WCSAxes)

    plt.close(fig)


def test_plot_map_world_coords_of_an_azel_map_raises():
    # The WCS of an azel map has azimuth and elevation offsets, not RA and Dec.
    geometry = MapGeometry(
        nx=NX, ny=NY, pixel_size=6.0, center=(RA0, DEC0), frame="azel"
    )
    result = _map_result().model_copy(update={"geometry": geometry})

    with pytest.raises(ValueError, match=r"azel map has no RA and Dec"):
        plot_map(result, coords="world")


def _observed_box():
    """Hits only in rows 3 to 12 and columns 5 to 15: the pixels shown."""
    hits = np.zeros((NY, NX), dtype=np.int64)
    hits[3:13, 5:16] = 10
    return _map_result(hits=hits)


def test_plot_map_crop_offset():
    # Check that the limits are the outer edges of the pixels shown, in arcmin: the
    # left edge of pixel i is at (i - n / 2) * 6 arcsec = (i - n / 2) * 0.1 arcmin.
    fig = plot_map(_observed_box(), coords="offset")

    ax = fig.axes[0]
    np.testing.assert_allclose(ax.get_xlim(), ((5 - 10) * 0.1, (16 - 10) * 0.1))
    np.testing.assert_allclose(ax.get_ylim(), ((3 - 8) * 0.1, (13 - 8) * 0.1))

    plt.close(fig)


def test_plot_map_crop_world():
    # In pixels: pixel i spans i - 0.5 to i + 0.5.
    fig = plot_map(_observed_box(), coords="world")

    ax = fig.axes[0]
    np.testing.assert_allclose(ax.get_xlim(), (4.5, 15.5))
    np.testing.assert_allclose(ax.get_ylim(), (2.5, 12.5))

    plt.close(fig)


def test_plot_map_crop_keeps_the_limits_given():
    # A limit given is kept; the other one is cropped.
    fig = plot_map(_observed_box(), xlim=(-0.9, 0.9))

    ax = fig.axes[0]
    np.testing.assert_allclose(ax.get_xlim(), (-0.9, 0.9))
    np.testing.assert_allclose(ax.get_ylim(), (-0.5, 0.5))

    plt.close(fig)


def test_plot_map_without_crop_shows_the_whole_map():
    fig = plot_map(_observed_box(), crop=False)

    ax = fig.axes[0]
    np.testing.assert_allclose(ax.get_xlim(), (-NX * 0.1 / 2, NX * 0.1 / 2))
    np.testing.assert_allclose(ax.get_ylim(), (-NY * 0.1 / 2, NY * 0.1 / 2))

    plt.close(fig)


def test_plot_map_median_offset():
    # Check that the median of the pixels shown is subtracted by default.
    fig = plot_map(_map_result())

    assert np.isclose(np.ma.median(_image_data(fig)), 0.0)

    plt.close(fig)


def test_plot_map_explicit_offset_and_limits():
    result = _map_result()

    fig = plot_map(result, offset=1.0, vmin=-2.0, vmax=3.0)

    image = fig.axes[0].get_images()[0]
    np.testing.assert_allclose(image.get_array(), result.image - 1.0)
    assert image.get_clim() == (-2.0, 3.0)

    plt.close(fig)


def test_plot_map_percentiles():
    result = _map_result()

    fig = plot_map(result, percentiles=(5, 95), offset=None)

    lo, hi = np.percentile(result.image, [5, 95])
    np.testing.assert_allclose(fig.axes[0].get_images()[0].get_clim(), (lo, hi))

    plt.close(fig)


def test_plot_map_cmb_colormap_is_symmetric():
    # The cmb colormap is diverging: its limits are centred on zero.
    fig = plot_map(_map_result(), cmap="cmb", offset=None)

    lo, hi = fig.axes[0].get_images()[0].get_clim()
    assert np.isclose(lo, -hi)

    plt.close(fig)


def test_plot_map_hides_pixels_with_few_hits():
    # Check that the pixels with fewer than min_hits_frac of the maximum hits, and the
    # pixels never observed, are not drawn.
    hits = np.full((NY, NX), 10)
    hits[0, :] = 0
    hits[1, :] = 2

    fig = plot_map(_map_result(hits=hits), min_hits_frac=0.5)

    # imshow masks the NaN pixels
    hidden = np.ma.getmaskarray(_image_data(fig))
    assert hidden[:2].all()
    assert not hidden[2:].any()

    plt.close(fig)


def test_plot_map_contours():
    # At fractions of the peak.
    result = _map_result()

    fig = plot_map(result, contour=True, offset=None)

    (contours,) = fig.axes[0].collections
    expected = np.array([0.1, 0.3, 0.5, 0.7, 0.9]) * result.image.max()
    np.testing.assert_allclose(contours.levels, expected)

    plt.close(fig)


def test_plot_map_contours_of_the_snr():
    # From 3 sigma, not from a fraction of the peak: a faint source next to a bright one
    # has its contours too.
    fig = plot_map(_map_result(error=np.full((NY, NX), 0.1)), "snr", contour=True)

    (contours,) = fig.axes[0].collections
    np.testing.assert_array_equal(contours.levels[:5], [3, 6, 12, 24, 48])

    plt.close(fig)


@pytest.mark.parametrize("kind", [list, tuple, np.array])
def test_plot_map_contours_at_the_levels_given(kind):
    fig = plot_map(_map_result(), contour=kind([2.0, -0.1, 1.0]), offset=None)

    (contours,) = fig.axes[0].collections
    np.testing.assert_array_equal(contours.levels, [-0.1, 1.0, 2.0])
    # (offset, dashes) of every level: the negative one is dashed
    assert [dashes is not None for _, dashes in contours.get_linestyle()] == [
        True,
        False,
        False,
    ]

    plt.close(fig)


@pytest.mark.parametrize(
    "image, field, contour",
    [
        (None, "image", False),
        (None, "image", []),
        (None, "image", [100.0]),  # above the peak
        (-np.arange(1.0, NX * NY + 1).reshape(NY, NX), "image", True),
        (np.linspace(-1, 1, NX * NY).reshape(NY, NX), "snr", True),  # below 3 sigma
    ],
    ids=["false", "empty", "above_the_peak", "negative_map", "low_snr"],
)
def test_plot_map_without_contours(image, field, contour):
    result = _map_result(image=image, error=np.ones((NY, NX)))

    fig = plot_map(result, field, contour=contour, offset=None)

    assert len(fig.axes[0].collections) == 0

    plt.close(fig)


def test_plot_map_invalid_coords_raises():
    with pytest.raises(ValueError, match=r"`coords` must be"):
        plot_map(_map_result(), coords="galactic")


def test_plot_map_pixel_coords_not_implemented():
    with pytest.raises(NotImplementedError):
        plot_map(_map_result(), coords="pixel")

    plt.close("all")


@pytest.mark.parametrize("min_hits_frac", [-0.1, 1.5])
def test_plot_map_invalid_min_hits_frac_raises(min_hits_frac):
    with pytest.raises(ValueError, match=r"`min_hits_frac` must be between 0 and 1"):
        plot_map(_map_result(), min_hits_frac=min_hits_frac)


def test_plot_map_nothing_to_show_raises():
    with pytest.raises(ValueError):
        plot_map(_map_result(image=np.full((NY, NX), np.nan)))


# -----------------------------------------------------------------------------
# the beam
# -----------------------------------------------------------------------------


def _beams(fig):
    """The ellipses drawn on the axes of the map."""
    return [patch for patch in fig.axes[0].patches if isinstance(patch, Ellipse)]


def test_plot_map_without_beam():
    fig = plot_map(_map_result())

    assert _beams(fig) == []

    plt.close(fig)


@pytest.mark.parametrize("beam", [12, 12.0])
def test_plot_map_round_beam(beam):
    # A number, int or float, is the FWHM of a round beam, in arcsec: in arcmin on
    # the offset axes.
    fig = plot_map(_map_result(), beam=beam)

    (ellipse,) = _beams(fig)
    assert ellipse.width == pytest.approx(12 / 60)
    assert ellipse.height == pytest.approx(12 / 60)
    assert ellipse.angle == 0.0

    plt.close(fig)


def test_plot_map_elliptical_beam_offset_coords():
    # The FWHM of the fit in arcsec become arcmin, its angle stays in degrees, as
    # matplotlib wants it; the beam is in the lower left corner of the limits.
    fig = plot_map(_map_result(), beam=(18.0, 10.0, -34.0), beam_color="white")

    (ellipse,) = _beams(fig)
    assert ellipse.width == pytest.approx(18.0 / 60)
    assert ellipse.height == pytest.approx(10.0 / 60)
    assert ellipse.angle == pytest.approx(-34.0)
    assert ellipse.get_edgecolor() == to_rgba("white")
    x0, y0 = ellipse.center
    x_lim, y_lim = fig.axes[0].get_xlim(), fig.axes[0].get_ylim()
    assert x_lim[0] < x0 < (x_lim[0] + x_lim[1]) / 2
    assert y_lim[0] < y0 < (y_lim[0] + y_lim[1]) / 2

    plt.close(fig)


@pytest.mark.parametrize("halo_height", [0.0, 0.2])
def test_plot_map_beam_of_a_gain(halo_height):
    # A Beam is drawn at the half maximum of the whole beam, wider than its core
    # with a halo, with the angle of the core.
    beam = Beam(
        fwhm_major=18.0,
        fwhm_minor=10.0,
        angle=-34.0,
        halo_height=halo_height,
        halo_fwhm=40.0,
    )
    major, minor = beam.effective_fwhm

    fig = plot_map(_map_result(), beam=beam)

    (ellipse,) = _beams(fig)
    assert ellipse.width == pytest.approx(major / 60)
    assert ellipse.height == pytest.approx(minor / 60)
    assert ellipse.angle == pytest.approx(-34.0)
    if halo_height == 0:
        assert major == pytest.approx(18.0, rel=1e-12)
    else:
        assert major > 18.0

    plt.close(fig)


def test_plot_map_beam_world_coords():
    # On WCSAxes the image is in pixels: the FWHM are divided by the pixel size.
    fig = plot_map(_map_result(), coords="world", beam=(18.0, 12.0, 0.0))

    (ellipse,) = _beams(fig)
    assert ellipse.width == pytest.approx(18.0 / 6.0)
    assert ellipse.height == pytest.approx(12.0 / 6.0)

    plt.close(fig)


def test_plot_map_beam_with_given_limits():
    # With xlim and ylim the beam goes in the corner of those limits.
    fig = plot_map(_map_result(), beam=12, xlim=(-0.5, 0.5), ylim=(-0.4, 0.4))

    (ellipse,) = _beams(fig)
    assert ellipse.center == pytest.approx((-0.5 + 0.16, -0.4 + 0.16 * 0.8))

    plt.close(fig)


# FWHM of 0.5 arcmin on pixels of 6 arcsec, as a standard deviation in pixels
SMOOTH_SIGMA = 30 / np.sqrt(8 * np.log(2)) / 6


@pytest.mark.parametrize("smooth", [30, "0.5 arcmin", 0.5 * u.arcmin])
def test_plot_map_smooth(smooth):
    # Without an error the weights are the hits, which are integers; the median is the
    # one of the smoothed map.
    result = _map_result(hits=rng.integers(5, 50, (NY, NX)))

    fig = plot_map(result, smooth=smooth)

    smoothed, _ = _smooth(result.image, result.hits.astype(float), SMOOTH_SIGMA)
    expected = smoothed - np.median(smoothed)
    np.testing.assert_allclose(_image_data(fig), expected, rtol=1e-9, atol=1e-12)

    plt.close(fig)


def test_plot_map_smooth_uses_only_the_pixels_shown():
    # The pixels with few hits, or without an error, do not enter the mean.
    hits = np.full((NY, NX), 100)
    hits[:, :3] = 1
    image = np.where(hits > 1, 2.0, 1e6)
    error = np.ones((NY, NX))
    image[8, 10], error[8, 10] = 1e6, 0.0
    image[4, 12], error[4, 12] = 1e6, np.nan
    result = _map_result(image=image, hits=hits, error=error)

    fig = plot_map(result, smooth=30, offset=None, crop=False)

    drawn = _image_data(fig).filled(np.nan)
    expected = np.where(image == 2, 2.0, np.nan)
    np.testing.assert_allclose(drawn, expected, rtol=1e-12)

    plt.close(fig)


def test_plot_map_smooth_snr():
    # The smoothed image over its own error, with a scatter of 1: the noise of a map is
    # correlated, and an error that is too low by the same factor everywhere is not seen.
    error = rng.uniform(1, 2, (NY, NX))
    image = error * rng.standard_normal((NY, NX))

    fig = plot_map(_map_result(image=image, error=error), "snr", smooth=30)
    fig_low = plot_map(_map_result(image=image, error=error / 5), "snr", smooth=30)

    smoothed, smoothed_error = _smooth(image, 1 / error**2, SMOOTH_SIGMA)
    ratio = (smoothed - np.median(smoothed)) / smoothed_error
    np.testing.assert_allclose(_image_data(fig), ratio / mad_std(ratio), rtol=1e-9)
    np.testing.assert_allclose(_image_data(fig_low), _image_data(fig), rtol=1e-9)

    plt.close(fig)
    plt.close(fig_low)


@pytest.mark.parametrize("coords, unit", [("offset", 60), ("world", 6)])
def test_plot_map_smooth_widens_the_beam(coords, unit):
    # In quadrature, on both axes.
    fig = plot_map(
        _map_result(), coords=coords, beam=(40.0, 16.0, -34.0), smooth="0.5 arcmin"
    )

    (ellipse,) = _beams(fig)
    assert ellipse.width == pytest.approx(50 / unit)  # 30, 40, 50
    assert ellipse.height == pytest.approx(34 / unit)  # 16, 30, 34
    assert ellipse.angle == pytest.approx(-34.0)

    plt.close(fig)


@pytest.mark.parametrize("smooth", [0, -10, "0 arcmin", np.nan, np.inf])
def test_plot_map_smooth_not_positive_raises(smooth):
    with pytest.raises(ValueError, match="`smooth` must be positive"):
        plot_map(_map_result(), smooth=smooth)


@pytest.mark.parametrize("field", ["hits", "error", "weights"])
def test_plot_map_smooth_of_another_field_raises(field):
    result = _map_result(error=np.ones((NY, NX)), weights=np.ones((NY, NX)))
    with pytest.raises(ValueError, match="`smooth` is only for"):
        plot_map(result, field, smooth=30)


# -----------------------------------------------------------------------------
# _contour_levels
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field, contour, expected",
    [
        ("snr", True, [3, 6, 12, 24]),
        ("image", True, [3, 9, 15, 21, 27]),
        ("image", [40, 5, 20], [5, 20]),
        ("snr", [30, 40], []),  # not below the peak
    ],
    ids=["snr", "fractions", "given", "none"],
)
def test_contour_levels(field, contour, expected):
    # Sorted, and only below the peak, 30; a pixel not shown does not count.
    data = np.array([[0.0, 30.0], [np.nan, 1.0]])

    np.testing.assert_allclose(_contour_levels(data, field, contour), expected)


# -----------------------------------------------------------------------------
# plot_overlay
# -----------------------------------------------------------------------------

BG_NX, BG_NY = 110, 90


def _write_background(path, ctype=("RA---TAN", "DEC--TAN"), shape=(BG_NY, BG_NX)):
    """
    An image of the field of GEOMETRY with another grid: center, pixels, projection.

    Return its path and its WCS.
    """
    center = GEOMETRY.to_wcs().pixel_to_world(NX / 2, NY / 2)
    center = center.galactic if ctype[0].startswith("GLON") else center.icrs
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ctype
    # 10 and 20 arcsec from the center of the map
    wcs.wcs.crval = [
        center.spherical.lon.deg + 10 / 3600,
        center.spherical.lat.deg - 20 / 3600,
    ]
    wcs.wcs.crpix = [BG_NX / 2, BG_NY / 2]
    wcs.wcs.cdelt = [-2 / 3600, 2 / 3600]
    data = rng.uniform(0, 1, shape)
    fits.PrimaryHDU(data, wcs.to_header()).writeto(path)
    return path, wcs


def _contours(fig):
    (contours,) = fig.axes[0].collections
    return contours


@pytest.mark.parametrize(
    "ctype",
    [("RA---TAN", "DEC--TAN"), ("GLON-SIN", "GLAT-SIN")],
    ids=["equatorial", "galactic"],
)
def test_plot_overlay_contours_are_on_the_source(tmp_path, ctype):
    # A source off the center of the map: its contour, read in the pixels of the image
    # and brought to the sky with the WCS of the image, is around the same position.
    ix, iy = 13, 5
    y, x = np.mgrid[:NY, :NX]
    image = np.exp(-((x - ix) ** 2 + (y - iy) ** 2) / 8)
    path, wcs = _write_background(tmp_path / "image.fits", ctype)

    fig = plot_overlay(_map_result(image=image), path, "image", contour=[0.5])

    ax = fig.axes[0]
    contours = _contours(fig)
    (contour,) = contours.get_paths()
    to_pixels = contours.get_transform() - ax.transData
    pixels = to_pixels.transform(contour.vertices[:-1])  # closed: the first is the last
    source = GEOMETRY.to_wcs().pixel_to_world(ix, iy)
    distance = wcs.pixel_to_world(*pixels.T).separation(source).arcsec
    # radius of the level 0.5 of the Gaussian, 2 pixels of sigma, less its median
    level = 0.5 + np.median(image)
    radius = 2 * np.sqrt(-2 * np.log(level)) * GEOMETRY.pixel_size
    np.testing.assert_allclose(distance, radius, atol=0.1 * GEOMETRY.pixel_size)

    plt.close(fig)


def test_plot_overlay_shows_the_whole_image(tmp_path):
    # Its outer edges, also when the map is larger than the image.
    path, _ = _write_background(tmp_path / "image.fits", shape=(12, 15))

    fig = plot_overlay(_map_result(), path, "image")

    assert isinstance(fig, Figure)
    (ax,) = fig.axes
    assert isinstance(ax, WCSAxes)
    assert _image_data(fig).shape == (12, 15)
    assert ax.get_xlim() == (-0.5, 14.5)
    assert ax.get_ylim() == (-0.5, 11.5)

    plt.close(fig)


def test_plot_overlay_colors_of_the_default_levels(tmp_path):
    # Only the levels below the peak: the last one has the last color.
    path, _ = _write_background(tmp_path / "image.fits")
    result = _map_result(error=np.full((NY, NX), 0.15))  # peak of about 30

    fig = plot_overlay(result, path, cmap="viridis")

    contours = _contours(fig)
    np.testing.assert_allclose(contours.levels, [3, 6, 12, 24])
    colors = contours.to_rgba(contours.levels)
    np.testing.assert_allclose(colors[[0, -1]], plt.get_cmap("viridis")([0.0, 1.0]))

    plt.close(fig)


def test_plot_overlay_smooth(tmp_path):
    # The map is smoothed as in plot_map: the same peak, so the same fractions of it.
    path, _ = _write_background(tmp_path / "image.fits")
    result = _map_result()

    fig = plot_overlay(result, path, "image", smooth="0.5 arcmin")
    fig_map = plot_map(result, smooth="0.5 arcmin")

    peak = np.nanmax(_image_data(fig_map))
    np.testing.assert_allclose(_contours(fig).levels[-1], 0.9 * peak)

    plt.close(fig)
    plt.close(fig_map)


def test_plot_overlay_image_with_axes_of_length_one(tmp_path):
    # As a radio image, with frequency and polarization.
    path, wcs = _write_background(tmp_path / "image.fits")
    data = fits.getdata(path)
    header = WCS(naxis=4).to_header()
    header.update(wcs.to_header())
    header["CTYPE3"] = "FREQ"
    header["CTYPE4"] = "STOKES"
    fits.PrimaryHDU(data[None, None], header).writeto(tmp_path / "radio.fits")

    fig = plot_overlay(_map_result(), tmp_path / "radio.fits", "image")

    np.testing.assert_allclose(_image_data(fig), data)

    plt.close(fig)


def test_plot_overlay_cube_raises(tmp_path):
    path, _ = _write_background(tmp_path / "cube.fits", shape=(3, BG_NY, BG_NX))
    with pytest.raises(ValueError, match="must have two axes"):
        plot_overlay(_map_result(), path, "image")


def test_plot_overlay_no_level_below_the_peak_raises(tmp_path):
    path, _ = _write_background(tmp_path / "image.fits")
    with pytest.raises(ValueError, match="No contour to draw"):
        plot_overlay(_map_result(), path, "image", contour=[100.0])


def test_plot_overlay_azel_map_raises(tmp_path):
    path, _ = _write_background(tmp_path / "image.fits")
    geometry = GEOMETRY.model_copy(update={"frame": "azel"})
    result = _map_result().model_copy(update={"geometry": geometry})
    with pytest.raises(ValueError, match="no RA and Dec"):
        plot_overlay(result, path, "image")


def test_plot_overlay_invalid_field_raises(tmp_path):
    path, _ = _write_background(tmp_path / "image.fits")
    with pytest.raises(ValueError, match="`field` must be 'image' or 'snr'"):
        plot_overlay(_map_result(), path, "hits")


def test_plot_overlay_snr_without_error_raises(tmp_path):
    path, _ = _write_background(tmp_path / "image.fits")
    with pytest.raises(ValueError, match="The map has no `error`"):
        plot_overlay(_map_result(), path)
