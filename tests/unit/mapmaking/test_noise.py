import numpy as np
import pytest
from scipy.signal import welch

from tests.common import (
    MJD_START,
    N_SUBSCANS,
    SAMPLE_RATE,
    SUBSCAN_LEN,
    make_scan,
    make_two_passes,
    pixelized_source,
    with_signal,
)
from tolomeo._signal.filters import gain
from tolomeo._signal.realization import draw_noise
from tolomeo._signal.spectra import _FLOOR_FACTOR
from tolomeo.map import MapGeometry
from tolomeo.mapmaking import InverseNoise, estimate_inverse_noise
from tolomeo.mapmaking._noise import (
    _STOP_FACTOR,
    LeaveOneOutError,
    _inverse_spectra,
    _mode_core,
    _shape_inverse,
)
from tolomeo.masks import EdgeMask
from tolomeo.processing import Bandpass, Highpass, Lowpass

rng = np.random.default_rng(23)

FREQS = np.fft.rfftfreq(16, d=1 / SAMPLE_RATE)  # 9 bins, 15.25 Hz apart


def _long_scan(noise_rms=2.0, **kwargs):
    """White noise scan of 32768 samples: enough Welch blocks for a stable spectrum."""
    return make_scan(n_subscans=8, subscan_len=4096, noise_rms=noise_rms, **kwargs)


def _times(n_samples):
    return MJD_START + np.arange(n_samples) / SAMPLE_RATE / 86400


def _inverse_noise(n_det=4, nperseg=16, sample_rate=SAMPLE_RATE):
    return InverseNoise(
        inv_noiseps=np.ones((nperseg // 2 + 1, n_det)),
        det_pairs=np.array([(j, j) for j in range(n_det)], dtype=np.uintp),
        lag_zero=np.ones(n_det),
        sample_rate=sample_rate,
        channel_ids=[3, 7, 12, 20][:n_det],
    )


# -----------------------------------------------------------------------------
# InverseNoise
# -----------------------------------------------------------------------------


def test_inverse_noise_properties():
    inv_noise = _inverse_noise(nperseg=16)

    assert inv_noise.nperseg == 16
    assert inv_noise.n_det == 4
    np.testing.assert_allclose(inv_noise.freqs, FREQS)


def test_inverse_noise_check_scan_accepts_its_scan():
    scan = make_scan()

    _inverse_noise(sample_rate=scan.tod.sample_rate).check_scan(scan)


@pytest.mark.parametrize(
    "update, match",
    [
        ({"channel_ids": [3, 7, 12]}, r"has 3 detectors and the scan 4"),
        (
            {"channel_ids": [3, 12, 7, 20]},
            r"at position 1 the model has 12 and the scan 7",
        ),
        ({"sample_rate": 100.0}, r"estimated at 100.0 Hz"),
    ],
    ids=["n_det", "order", "sample_rate"],
)
def test_inverse_noise_check_scan_refuses_another_scan(update, match):
    scan = make_scan()
    inv_noise = _inverse_noise(sample_rate=scan.tod.sample_rate).model_copy(
        update=update
    )

    with pytest.raises(ValueError, match=match):
        inv_noise.check_scan(scan)


# -----------------------------------------------------------------------------
# estimate_inverse_noise
# -----------------------------------------------------------------------------


def test_estimate_inverse_noise_white_noise_level():
    # The one-sided PSD of white noise of variance sigma^2 is 2 sigma^2 / fs, so the
    # inverse spectrum is fs / (2 sigma^2) at every frequency but 0 (set to zero) and
    # Nyquist (one-sided Welch does not double it).
    sigma = 2.0
    scan = _long_scan(noise_rms=sigma)
    fs = scan.tod.sample_rate

    inv_noise = estimate_inverse_noise(scan, nperseg=256, workers=1)

    assert inv_noise.inv_noiseps.shape == (129, 4)
    np.testing.assert_array_equal(inv_noise.inv_noiseps[0], 0.0)
    level = np.median(inv_noise.inv_noiseps[1:-1], axis=0)
    np.testing.assert_allclose(level, fs / (2 * sigma**2), rtol=0.03)


def test_estimate_inverse_noise_outputs():
    scan = _long_scan()

    inv_noise = estimate_inverse_noise(scan, nperseg=128, workers=2)

    assert inv_noise.nperseg == 128
    assert inv_noise.channel_ids == scan.channel_ids
    assert inv_noise.sample_rate == scan.tod.sample_rate
    np.testing.assert_array_equal(inv_noise.det_pairs, [(j, j) for j in range(4)])
    np.testing.assert_allclose(
        inv_noise.lag_zero, inv_noise.inv_noiseps.sum(axis=0) / 128
    )
    assert inv_noise.passband is None
    assert inv_noise.filters == ()


def test_estimate_inverse_noise_filters_and_marginalization():
    # Check that the filters are applied to the inverse spectra, and that outside
    # their band the spectra are _STOP_FACTOR times their maximum inside it.
    scan = _long_scan()
    filters = [Highpass(fc=5.0), Lowpass(fc=60.0)]

    inv_noise = estimate_inverse_noise(scan, nperseg=128, filters=filters, workers=1)
    plain = estimate_inverse_noise(scan, nperseg=128, workers=1)

    freqs = inv_noise.freqs
    inside = (freqs >= 5.0) & (freqs <= 60.0)
    total_gain = gain(freqs, 5.0, scan.tod.sample_rate, 4, btype="highpass") * gain(
        freqs, 60.0, scan.tod.sample_rate, 4, btype="lowpass"
    )
    expected = plain.inv_noiseps * total_gain[:, None]

    assert inv_noise.passband == (5.0, 60.0)
    assert inv_noise.filters == tuple(filters)
    np.testing.assert_allclose(inv_noise.inv_noiseps[inside], expected[inside])
    stopped = inv_noise.inv_noiseps[~inside & (freqs > 0)]
    np.testing.assert_allclose(
        stopped,
        np.broadcast_to(_STOP_FACTOR * expected[inside].max(axis=0), stopped.shape),
    )


def test_estimate_inverse_noise_uses_the_passband_of_the_tod():
    scan = _long_scan()
    scan = scan.model_copy(
        update={"tod": scan.tod.model_copy(update={"passband": (2.0, 50.0)})}
    )

    inv_noise = estimate_inverse_noise(scan, nperseg=128, filters=[Lowpass(fc=40.0)])

    assert inv_noise.passband == (2.0, 40.0)


def test_estimate_inverse_noise_automatic_nperseg(monkeypatch):
    # the rule of the segments only: one Welch block is enough
    monkeypatch.setattr("tolomeo._signal.spectra._MIN_BLOCKS", 1)
    # Subscans of 4096 samples with a gap in time between them: blocks of 4096.
    scan = _long_scan(gap=1.0)

    inv_noise = estimate_inverse_noise(scan, nperseg=None, workers=1)

    assert inv_noise.nperseg == 4096


@pytest.mark.parametrize("nperseg", [0, 127])
def test_estimate_inverse_noise_invalid_nperseg_raises(nperseg):
    with pytest.raises(ValueError, match=r"must be even and at least 2"):
        estimate_inverse_noise(make_scan(), nperseg=nperseg)


def test_estimate_inverse_noise_nperseg_longer_than_the_tod_raises():
    with pytest.raises(ValueError, match=r"fewer than nperseg"):
        estimate_inverse_noise(make_scan(), nperseg=4096)


def test_estimate_inverse_noise_unknown_source_fill_raises():
    with pytest.raises(ValueError, match="source_fill"):
        estimate_inverse_noise(make_scan(), nperseg=64, source_fill="spline")


def test_estimate_inverse_noise_cutoff_above_nyquist_raises():
    with pytest.raises(ValueError, match=r"Nyquist"):
        estimate_inverse_noise(make_scan(), nperseg=64, filters=[Lowpass(fc=500.0)])


@pytest.mark.parametrize("n_modes", [-1, 1000])
def test_estimate_inverse_noise_bad_number_of_modes(n_modes):
    with pytest.raises(ValueError, match=r"n_modes"):
        estimate_inverse_noise(make_scan(), nperseg=64, n_modes=n_modes)


def test_estimate_inverse_noise_nan_raises():
    scan = make_scan()
    scan.tod.signal[10, 2] = np.nan

    with pytest.raises(ValueError, match=r"NaN or inf"):
        estimate_inverse_noise(scan, nperseg=64)


def _two_passes_on_a_source(sigma=1.0, amplitude=100.0):
    """
    Two passes over a bright source, sampled at the centres of the pixels of the
    returned geometry, with white noise of rms ``sigma``.

    The source is constant inside every pixel, so a binned map models it exactly. The
    TOD is marked as calibrated, as the leave-one-out wants.
    """
    scan = make_two_passes(subscan_len=4096, noise_rms=sigma)
    geometry = MapGeometry.from_scan(scan, pixel_size=10.0)
    _, source = pixelized_source(scan, geometry, amplitude)
    tod = scan.tod.model_copy(update={"signal": scan.tod.signal + source, "unit": "K"})
    return scan.model_copy(update={"tod": tod}), geometry


def test_estimate_inverse_noise_leave_one_out_removes_the_source():
    # Check that the leave-one-out gives back the level of the white noise under a
    # bright source, fs / (2 sigma^2), while the plain estimate sees the source at the
    # low frequencies. The model of each half adds sigma^2 / hits to the variance,
    # about 0.6% with ~170 samples per pixel: within the tolerance.
    sigma = 1.0
    scan, geometry = _two_passes_on_a_source(sigma=sigma)
    white = scan.tod.sample_rate / (2 * sigma**2)

    plain = estimate_inverse_noise(scan, nperseg=256, workers=1)
    loo = estimate_inverse_noise(
        scan, nperseg=256, geometry=geometry, leave_one_out=True, workers=1
    )

    level = np.median(loo.inv_noiseps[1:-1], axis=0)
    np.testing.assert_allclose(level, white, rtol=0.03)
    assert np.all(np.median(plain.inv_noiseps[1:9], axis=0) < 0.2 * white)


def test_estimate_inverse_noise_leave_one_out_single_subscan_raises():
    scan = make_scan(n_subscans=1, subscan_len=1024)
    geometry = MapGeometry.from_scan(scan, pixel_size=10.0)

    with pytest.raises(LeaveOneOutError, match="single subscan"):
        estimate_inverse_noise(
            scan, nperseg=128, geometry=geometry, leave_one_out=True, workers=1
        )


@pytest.mark.parametrize("unit", ["rad", None])
def test_estimate_inverse_noise_leave_one_out_uncalibrated_warns(unit):
    # "rad" is the raw TOD of MISTRAL, None a TOD of unknown unit: neither is
    # calibrated.
    scan, geometry = _two_passes_on_a_source()
    raw = scan.model_copy(update={"tod": scan.tod.model_copy(update={"unit": unit})})

    with pytest.warns(UserWarning, match="not calibrated"):
        estimate_inverse_noise(
            raw, nperseg=256, geometry=geometry, leave_one_out=True, workers=1
        )


def test_estimate_inverse_noise_leave_one_out_one_raster_raises():
    # Check that one raster cut in two is refused: the halves see different rows.
    scan = make_scan()
    geometry = MapGeometry.from_scan(scan, pixel_size=10.0)

    with pytest.raises(LeaveOneOutError, match="at least two scans"):
        estimate_inverse_noise(
            scan, nperseg=128, geometry=geometry, leave_one_out=True, workers=1
        )


@pytest.mark.parametrize(
    ("update", "match"),
    [
        ({"mask": EdgeMask()}, "a mask"),
        ({"background": np.ones(2 * N_SUBSCANS * SUBSCAN_LEN, dtype=bool)}, "a mask"),
        ({"geometry": None}, "needs `geometry`"),
    ],
    ids=["mask", "background", "no-geometry"],
)
def test_estimate_inverse_noise_leave_one_out_invalid_arguments_raise(update, match):
    scan = make_two_passes()
    arguments = {
        "nperseg": 128,
        "geometry": MapGeometry.from_scan(scan, pixel_size=10.0),
        "leave_one_out": True,
        "workers": 1,
    }

    with pytest.raises(ValueError, match=match):
        estimate_inverse_noise(scan, **(arguments | update))


def test_estimate_inverse_noise_mask_and_background_raises():
    scan = make_scan()

    with pytest.raises(ValueError, match=r"either `background` or `mask`"):
        estimate_inverse_noise(
            scan, nperseg=64, mask=EdgeMask(), background=scan.tod.flags
        )


def test_estimate_inverse_noise_samples_left_out(capsys):
    # Check the samples left out of the spectra, from the message of the log: the
    # flags alone, then an EdgeMask combined with the flags.
    scan = make_scan(n_subscans=2, subscan_len=100)
    scan.tod.flags[0] = False

    estimate_inverse_noise(scan, nperseg=64, workers=1)
    flags_only = capsys.readouterr().out
    estimate_inverse_noise(scan, nperseg=64, mask=EdgeMask(fraction=0.1), workers=1)
    with_mask = capsys.readouterr().out

    # 4 detectors: sample 0 of each; then also the middle 80 samples of each subscan
    assert "4 of 800 detector samples are masked" in flags_only
    assert "644 of 800 detector samples are masked" in with_mask


# -----------------------------------------------------------------------------
# source_fill
# -----------------------------------------------------------------------------


def _noise_with_a_source(n_samples=2**16, n_det=4):
    """
    Noise of a cleaned TOD, the same noise with a source, and its mask: 320 samples of
    every 4096, at different times for every detector. The spectrum is flat at low
    frequency, where the cleaning removes the 1/f, falls above 0.5 Hz, and is white at
    the end, as the one of Uranus of 15 Dec 2024.
    """
    rng = np.random.default_rng(12)
    freqs = np.fft.rfftfreq(n_samples, d=1 / SAMPLE_RATE)
    variances = 1 + 147 / (1 + (freqs / 0.5) ** 1.6)
    noise = np.column_stack(
        [draw_noise(variances, n_samples, rng) for _ in range(n_det)]
    )
    background = np.ones((n_samples, n_det), dtype=bool)
    for j in range(n_det):
        for start in range(1500 + 60 * j, n_samples - 400, 4096):
            background[start : start + 320, j] = False
    return noise, np.where(background, noise, noise + 1e3), background


def _mean_ratios(inverse, expected, nperseg):
    """Mean spectrum over the expected one, in three bands of frequency."""
    freqs = np.fft.rfftfreq(nperseg, d=1 / SAMPLE_RATE)
    spectrum = (1 / inverse[1:]).mean(axis=1) / (1 / expected[1:]).mean(axis=1)
    bands = ((0.4, 2), (2, 10), (10, 120))
    return [spectrum[(freqs[1:] >= a) & (freqs[1:] < b)].mean() for a, b in bands]


@pytest.mark.parametrize("n_chunks", [1, 2])
@pytest.mark.parametrize(
    ("source_fill", "tolerance"), [("constrained", 0.03), ("linear", 0.1)]
)
def test_inverse_spectra_under_a_mask(source_fill, tolerance, n_chunks):
    # The spectra of a TOD with a masked source are those of the noise alone, with one
    # chunk and with two (each with its own times).
    noise, signal, background = _noise_with_a_source()
    n_samples = len(noise)
    chunks = np.linspace(0, n_samples, n_chunks + 1).astype(np.int64)
    args = (_times(n_samples), SAMPLE_RATE, 1024)

    inverse = _inverse_spectra(
        signal, *args, background, chunks=chunks, source_fill=source_fill
    )

    expected = _inverse_spectra(noise, *args, chunks=chunks)
    np.testing.assert_allclose(_mean_ratios(inverse, expected, 1024), 1, atol=tolerance)


def test_estimate_inverse_noise_source_fill_is_reproducible():
    # The same seed gives the same spectra with any number of threads, another seed
    # does not, and the TOD of the scan is not modified.
    _, signal, background = _noise_with_a_source()
    scan = with_signal(make_scan(n_subscans=16, subscan_len=4096), signal)
    before = scan.tod.signal.copy()
    kwargs = {"nperseg": 1024, "background": background}

    one = estimate_inverse_noise(scan, **kwargs, workers=1).inv_noiseps
    four = estimate_inverse_noise(scan, **kwargs, workers=4).inv_noiseps
    other = estimate_inverse_noise(scan, **kwargs, seed=2).inv_noiseps

    np.testing.assert_array_equal(one, four)
    assert not np.array_equal(one, other)
    np.testing.assert_array_equal(scan.tod.signal, before)


# -----------------------------------------------------------------------------
# _inverse_spectra
# -----------------------------------------------------------------------------


def test_inverse_spectra_against_welch_with_the_floor():
    # Check against scipy: the inverse of the Welch spectrum of every detector, zero at
    # f = 0, with the floor where the TOD has almost no power. The band from 40 to
    # 80 Hz is removed from the TOD, so that the floor is used there.
    n, nperseg = 8192, 256
    spectrum = np.fft.rfft(rng.standard_normal((n, 2)), axis=0)
    f = np.fft.rfftfreq(n, d=1 / SAMPLE_RATE)
    spectrum[(f > 40) & (f < 80)] = 0.0
    tod = np.fft.irfft(spectrum, n=n, axis=0)

    inverse = _inverse_spectra(tod, _times(len(tod)), SAMPLE_RATE, nperseg)

    _, psd = welch(tod, fs=SAMPLE_RATE, window="hann", nperseg=nperseg, axis=0)
    floor = np.median(psd, axis=0) * _FLOOR_FACTOR
    assert np.all((psd < floor).any(axis=0))  # the floor is used in every detector
    expected = 1 / np.maximum(psd, floor)
    expected[0] = 0.0
    np.testing.assert_allclose(inverse, expected, rtol=1e-9)


def test_inverse_spectra_background_of_all_the_detectors():
    # Check that a background of shape (n_samples,) is used for every detector.
    tod = rng.standard_normal((2048, 3))
    background = np.ones(2048, dtype=bool)
    background[500:700] = False

    args = (tod, _times(len(tod)), SAMPLE_RATE, 128)
    one = _inverse_spectra(*args, background)
    every = _inverse_spectra(*args, np.tile(background[:, None], 3))

    np.testing.assert_array_equal(one, every)


def test_inverse_spectra_1d_tod_raises():
    with pytest.raises(ValueError, match=r"must be 2D"):
        _inverse_spectra(np.zeros(256), _times(256), SAMPLE_RATE, 64)


# -----------------------------------------------------------------------------
# _shape_inverse
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filt, fc",
    [
        (Lowpass(fc=30.0, order=2), 30.0),
        (Highpass(fc=30.0), 30.0),
        (Bandpass(f_lower=20.0, f_upper=60.0), (20.0, 60.0)),
    ],
    ids=["lowpass", "highpass", "bandpass"],
)
def test_shape_inverse_filters(filt, fc):
    inv = rng.random((FREQS.size, 2))

    out = _shape_inverse(inv, FREQS, [filt], None, SAMPLE_RATE)

    expected = gain(FREQS, fc, SAMPLE_RATE, filt.order, btype=filt.type)[:, None] * inv
    np.testing.assert_allclose(out, expected)


def test_shape_inverse_marginalization():
    inv = rng.uniform(1, 2, (FREQS.size, 3))
    inv[0] = 0.0
    original = inv.copy()

    out = _shape_inverse(inv, FREQS, [], (20.0, 80.0), SAMPLE_RATE)

    inside = (FREQS >= 20.0) & (FREQS <= 80.0)
    np.testing.assert_array_equal(out[inside], inv[inside])
    stopped = out[~inside & (FREQS > 0)]
    np.testing.assert_allclose(
        stopped, np.broadcast_to(_STOP_FACTOR * inv[inside].max(axis=0), stopped.shape)
    )
    np.testing.assert_array_equal(out[0], 0.0)
    np.testing.assert_array_equal(inv, original)  # input untouched


def test_shape_inverse_filters_before_marginalization():
    # Check that the level outside the band is relative to the filtered weights.
    inv = rng.uniform(1, 2, (FREQS.size, 2))
    inv[0] = 0.0
    filt = Lowpass(fc=60.0, order=2)

    out = _shape_inverse(inv, FREQS, [filt], (0.0, 60.0), SAMPLE_RATE)

    filtered = gain(FREQS, 60.0, SAMPLE_RATE, 2, btype="lowpass")[:, None] * inv
    inside = (FREQS > 0) & (FREQS <= 60.0)
    np.testing.assert_allclose(out[inside], filtered[inside])
    np.testing.assert_allclose(
        out[FREQS > 60.0],
        np.broadcast_to(
            _STOP_FACTOR * filtered[inside].max(axis=0), out[FREQS > 60.0].shape
        ),
    )


def test_shape_inverse_without_filters_and_band_does_nothing():
    inv = rng.random((FREQS.size, 2))

    assert _shape_inverse(inv, FREQS, [], None, SAMPLE_RATE) is inv


# -----------------------------------------------------------------------------
# common modes
# -----------------------------------------------------------------------------


def test_mode_core_gives_the_inverse_of_the_noise_matrix():
    # Check the Woodbury formula against the inverse of the whole matrix, (n_det, n_det)
    # at every frequency, and the bin 0, where all the inverse spectra are zero.
    n_freqs, n_det, n_modes = 5, 6, 2
    weights = rng.uniform(-1, 1, (n_modes, n_det))
    inv_noiseps = rng.uniform(0.5, 2.0, (n_freqs, n_det))
    inv_mode_spectra = rng.uniform(0.01, 1.0, (n_freqs, n_modes))
    inv_noiseps[0] = inv_mode_spectra[0] = 0.0

    core = _mode_core(inv_noiseps, weights, inv_mode_spectra)

    assert core.shape == (n_freqs, n_modes, n_modes)
    np.testing.assert_array_equal(core[0], 0.0)
    for k in range(1, n_freqs):
        noise = np.diag(1 / inv_noiseps[k])
        noise += weights.T @ np.diag(1 / inv_mode_spectra[k]) @ weights
        inv_d = np.diag(inv_noiseps[k])
        inverse = inv_d - inv_d @ weights.T @ core[k] @ weights @ inv_d
        np.testing.assert_allclose(inverse, np.linalg.inv(noise), atol=1e-12)


def _scan_with_a_common_mode(gains, offsets):
    """White noise of rms 1, and a 100 times stronger signal seen by every detector."""
    scan = _long_scan(noise_rms=1.0)
    drift = np.cumsum(rng.standard_normal(scan.tod.signal.shape[0]))
    drift *= 100 / drift.std()
    return with_signal(scan, scan.tod.signal + np.outer(drift, gains) + offsets)


def test_estimate_inverse_noise_with_a_common_mode():
    # Check that the mode has the gains of the detectors, that the spectra are those of
    # the noise of each detector, without the mode, and that the scan does not change.
    gains = np.array([0.8, 1.0, 1.1, 1.3])
    scan = _scan_with_a_common_mode(gains, offsets=[1e3, 0.0, -1e3, 50.0])
    signal = scan.tod.signal.copy()

    inv_noise = estimate_inverse_noise(scan, nperseg=256, n_modes=1)

    np.testing.assert_array_equal(scan.tod.signal, signal)
    assert inv_noise.mode_core.shape == (129, 1, 1)
    ratio = inv_noise.mode_weights[0] / inv_noise.mode_weights[0, 1]
    np.testing.assert_allclose(ratio, gains, rtol=1e-2)
    # white noise of rms 1: the one-sided spectrum is 2 / sample_rate. The fit of one
    # mode in 4 detectors takes away 1/4 of the noise, on average
    spectra = 1 / np.median(inv_noise.inv_noiseps[1:], axis=0)
    assert np.mean(spectra) * SAMPLE_RATE / 2 == pytest.approx(3 / 4, rel=0.05)


def test_estimate_inverse_noise_modes_with_leave_one_out_raises():
    with pytest.raises(ValueError, match=r"cannot be used with `n_modes`"):
        estimate_inverse_noise(make_scan(), n_modes=1, leave_one_out=True)


def test_estimate_inverse_noise_modes_with_a_mask_on_everything_raises():
    background = np.zeros((N_SUBSCANS * SUBSCAN_LEN, 4), dtype=bool)

    with pytest.raises(ValueError, match=r"Only 0 samples"):
        estimate_inverse_noise(
            make_scan(), nperseg=64, n_modes=1, background=background
        )


def test_estimate_inverse_noise_without_modes():
    inv_noise = estimate_inverse_noise(make_scan(), nperseg=64)

    assert inv_noise.mode_weights is None
    assert inv_noise.mode_core is None
