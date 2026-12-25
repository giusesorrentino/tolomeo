import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from tests.common import DETECTOR_IDS, SAMPLE_RATE, make_scan, with_signal
from tolomeo._signal.realization import draw_noise
from tolomeo.plotting import plot_psd

# -----------------------------------------------------------------------------
# plot_psd
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("data", ["scan", "tod"])
@pytest.mark.parametrize("mode", ["welch", "fft"])
def test_plot_psd_returns_figure(data, mode):
    # Check that both a Scan and its TimeOrderedData are accepted, in both modes.
    scan = make_scan()

    fig = plot_psd(scan if data == "scan" else scan.tod, mode=mode)

    assert isinstance(fig, Figure)
    assert len(fig.axes[0].get_lines()) == 1
    assert fig.axes[0].get_xscale() == fig.axes[0].get_yscale() == "log"

    plt.close(fig)


@pytest.mark.parametrize("mode", ["welch", "fft"])
def test_plot_psd_white_noise_level(mode):
    # White noise of rms 1 has the one-sided PSD 2 / sample_rate at every frequency.
    scan = make_scan(n_subscans=16, noise_rms=1.0)

    fig = plot_psd(scan, mode=mode)
    psd = fig.axes[0].get_lines()[0].get_ydata()

    assert np.mean(psd) == pytest.approx(2 / SAMPLE_RATE, rel=0.1)

    plt.close(fig)


@pytest.mark.parametrize("channel", ["all", 2])
def test_plot_psd_both_draws_welch_on_the_periodogram(channel):
    fig = plot_psd(make_scan(), channel=channel, mode="both")

    labels = [line.get_label() for line in fig.axes[0].get_lines()]
    assert labels[0].startswith("periodogram")
    assert labels[1].startswith("Welch")
    assert len(labels) == 2

    plt.close(fig)


def test_plot_psd_one_channel_title():
    scan = make_scan()

    fig_scan = plot_psd(scan, channel=1)
    fig_tod = plot_psd(scan.tod, channel=-1)

    assert fig_scan.axes[0].get_title() == f"Channel 1 (ID {DETECTOR_IDS[1]})"
    assert fig_tod.axes[0].get_title() == f"Channel {len(DETECTOR_IDS) - 1}"

    plt.close("all")


@pytest.mark.parametrize("mode", ["welch", "fft"])
def test_plot_psd_all_channels_one_line(mode):
    # All the channels: their mean, one line with no band and no title.
    fig = plot_psd(make_scan(), channel="all", mode=mode)

    assert len(fig.axes[0].get_lines()) == 1
    assert len(fig.axes[0].collections) == 0
    assert fig.axes[0].get_title() == ""

    plt.close(fig)


def test_plot_psd_welch_starts_at_its_first_bin():
    # Nothing is drawn below sample_rate / nperseg: there Welch has no bin. The
    # sample rate of the TOD comes from times in MJD, exact to about 1e-4
    fig = plot_psd(make_scan(), nperseg=128)

    freqs = fig.axes[0].get_lines()[0].get_xdata()
    assert freqs.min() == pytest.approx(SAMPLE_RATE / 128, rel=1e-3)

    plt.close(fig)


def test_plot_psd_fft_down_to_one_over_t():
    # The periodogram of the whole chunk: its first bin is 1 / T. The sample rate of
    # the TOD comes from times in MJD, exact to about 1e-4
    scan = make_scan()

    fig = plot_psd(scan, mode="fft")

    freqs = fig.axes[0].get_lines()[0].get_xdata()
    assert freqs.min() == pytest.approx(SAMPLE_RATE / scan.tod.n_samples, rel=1e-3)

    plt.close(fig)


def test_plot_psd_fft_two_chunks_white_noise_level():
    # Two chunks of different lengths, the shorter zero padded: the level of white
    # noise of rms 1 is still 2 / sample_rate.
    scan = make_scan(n_subscans=16, noise_rms=1.0)
    tod = scan.tod.model_copy(
        update={"chunks": np.array([0, 1000, scan.tod.n_samples])}
    )

    fig = plot_psd(tod, mode="fft")
    psd = fig.axes[0].get_lines()[0].get_ydata()

    assert np.mean(psd) == pytest.approx(2 / SAMPLE_RATE, rel=0.1)

    plt.close(fig)


def test_plot_psd_fft_warns_on_jumps_in_time():
    # A TOD not patched, with a gap in time after every subscan.
    scan = make_scan(subscan_len=256, gap=1.0)

    with pytest.warns(UserWarning, match=r"jumps in time inside a chunk"):
        fig = plot_psd(scan, mode="fft")

    plt.close(fig)


def test_plot_psd_no_long_enough_stretch_raises():
    # Blocks longer than every subscan between two gaps in time.
    scan = make_scan(subscan_len=256, gap=1.0)

    with pytest.raises(ValueError, match=r"No stretch of the TOD"):
        plot_psd(scan, nperseg=512)

    plt.close("all")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"channel": "some"}, r"`channel` must be an integer or 'all'"),
        ({"channel": 99}, r"`channel` must be between 0 and"),
        ({"mode": "lomb"}, r"`mode` must be 'welch', 'fft' or 'both'"),
        ({"source_fill": "spline"}, r"`source_fill` must be 'constrained' or 'linear'"),
        ({"nperseg": 1}, r"`nperseg` must be at least 2"),
    ],
)
def test_plot_psd_wrong_arguments_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        plot_psd(make_scan(), **kwargs)

    plt.close("all")


def test_plot_psd_unit_in_the_label():
    fig = plot_psd(make_scan(), unit="K")

    assert "K$^2$/Hz" in fig.axes[0].get_ylabel()

    plt.close(fig)


@pytest.mark.parametrize(
    ("unit", "label"), [("rad", "rad$^2$/Hz"), (None, "arbitrary")]
)
def test_plot_psd_unit_from_the_tod(unit, label):
    scan = make_scan()
    tod = scan.tod.model_copy(update={"unit": unit})

    fig = plot_psd(tod)

    assert label in fig.axes[0].get_ylabel()

    plt.close(fig)


# -----------------------------------------------------------------------------
# source_fill
# -----------------------------------------------------------------------------


def _scan_with_a_source(gap):
    """
    A scan with the noise of a cleaned TOD, the same scan with a source, and the mask of
    the source: 100 samples of every subscan of 1365, at different times for every
    detector. ``gap`` is the time between two subscans, in seconds.
    """
    scan = make_scan(n_subscans=48, subscan_len=1365, gap=gap)
    n_samples, n_det = scan.tod.signal.shape
    rng = np.random.default_rng(5)
    freqs = np.fft.rfftfreq(n_samples, d=1 / SAMPLE_RATE)
    variances = 1 + 147 / (1 + (freqs / 0.5) ** 1.6)
    noise = np.column_stack(
        [draw_noise(variances, n_samples, rng) for _ in range(n_det)]
    )
    background = np.ones((n_samples, n_det), dtype=bool)
    for j in range(n_det):
        for start in scan.tod.segments[:-1] + 500 + 30 * j:
            background[start : start + 100, j] = False
    signal = np.where(background, noise, noise + 1e3)
    return with_signal(scan, noise), with_signal(scan, signal), background


def _curve(*args, **kwargs):
    """Frequencies and spectrum of the only line of ``plot_psd``."""
    fig = plot_psd(*args, **kwargs)
    line = fig.axes[0].get_lines()[0]
    plt.close(fig)
    return np.array(line.get_xdata()), np.array(line.get_ydata())


@pytest.mark.parametrize("gap", [0.0, 9.0])
@pytest.mark.parametrize(
    ("source_fill", "tolerance"), [("constrained", 0.05), ("linear", 0.15)]
)
def test_plot_psd_under_a_mask(source_fill, tolerance, gap):
    # The spectrum of a TOD with a masked source is the one of the noise alone, also
    # when the TOD is not patched and every subscan is a short stretch.
    noise, scan, background = _scan_with_a_source(gap)

    freqs, psd = _curve(scan, background=background, source_fill=source_fill)

    _, expected = _curve(noise)
    for lo, hi in ((0.3, 2), (2, 10), (10, 120)):
        band = (freqs >= lo) & (freqs < hi)
        assert psd[band].sum() == pytest.approx(expected[band].sum(), rel=tolerance)


def test_plot_psd_source_fill_is_reproducible():
    # The same curve with any number of threads, another one with another seed, and the
    # TOD is not modified.
    _, scan, background = _scan_with_a_source(gap=0.0)
    before = scan.tod.signal.copy()

    _, one = _curve(scan, background=background, workers=1)
    _, four = _curve(scan, background=background, workers=4)
    _, other = _curve(scan, background=background, seed=2)

    np.testing.assert_array_equal(one, four)
    assert not np.array_equal(one, other)
    np.testing.assert_array_equal(scan.tod.signal, before)
