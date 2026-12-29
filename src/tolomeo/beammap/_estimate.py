import logging
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import astropy.units as u
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, label
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from scipy.stats import median_abs_deviation

from .._lib.messages import _warn
from .._lib.parallel import _resolve_workers
from .._lib.units import _ARCSEC_PER_RAD, _FWHM2SIGMA, _to_unit
from ..coordinates._transforms import radec2xy, rot
from ..scan import Scan
from ._beammap import _DUPLICATE_RADIUS, BeamMap, ChannelFlag

__all__ = ["reconstruct_focal_plane"]

logger = logging.getLogger(__name__)

# smallest fraction of good channels, the copies of a resonance aside, below which the
# beammap is suspect: those of MISTRAL made by tolomeo have 88-97%. A choice, not a
# standard value
_MIN_GOOD_FRACTION = 0.5


def _gaussian_2d(
    xy: NDArray[np.float64],
    amplitude: float,
    x0: float,
    y0: float,
    sigma: float,
    offset: float,
) -> NDArray[np.float64]:
    """Circular 2-D Gaussian plus a constant; ``xy`` is ``(2, n_pixels)``, arcsec."""
    x, y = xy
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return amplitude * np.exp(-0.5 * r2 / sigma**2) + offset


def _count_peaks(snr_map: NDArray[np.float64], min_snr: float) -> int:
    """
    Number of peaks in a map of the signal-to-noise ratio.

    The peaks are the connected islands above ``min_snr`` and above half the
    maximum (``scipy.signal.find_peaks`` is 1-D): cutting at half-maximum, the FWHM
    contour, avoids counting the optical sidelobes of bright calibrators like Mars
    or 3C84.
    """
    threshold = max(min_snr, 0.5 * snr_map.max())
    _, n_peaks = label(snr_map > threshold)
    return n_peaks


def _flag_duplicates(
    lon: NDArray[np.float64],
    lat: NDArray[np.float64],
    snr: NDArray[np.float64],
    snr_map: Callable[[int], NDArray[np.float64] | None],
    min_snr: float,
    k_ref: int | None,
) -> NDArray[np.int64]:
    """
    Flags of the detectors fitted at the same position.

    They are two tones on the same resonance, copies of which one is kept
    (:attr:`~tolomeo.beammap.ChannelFlag.DUPLICATE` to the others), or on resonances
    close in frequency, a collision, and none is kept
    (:attr:`~tolomeo.beammap.ChannelFlag.FREQ_COLLISION` to all).

    Parameters
    ----------
    lon, lat : :class:`~numpy.ndarray` of float64
        Offsets of the detectors, in radians, NaN where the fit failed. They can be
        relative to any point: only their distances matter. Shape ``(n_det,)``.
    snr : :class:`~numpy.ndarray` of float64
        Signal-to-noise ratio of the fitted amplitudes. Shape ``(n_det,)``.
    snr_map : callable
        Gives, from the index of a detector, its map of the signal-to-noise ratio, or
        None if it cannot be made. Called only for the detectors with a neighbour.
    min_snr : float
        Smallest signal-to-noise ratio of a peak of a map.
    k_ref : int or None
        Index of the reference channel, the copy to keep if it is one.

    Returns
    -------
    :class:`~numpy.ndarray` of int64
        The flag of every detector, 0 if it has none. Shape ``(n_det,)``.
    """
    flags = np.zeros(snr.size, dtype=np.int64)

    # detectors fitted within 1 arcsec of each other. pairwise closeness is not
    # transitive, so the groups are the connected components of the adjacency graph
    offsets = np.column_stack((lon, lat))
    pair_distances = pdist(offsets, metric="euclidean")
    adjacency = squareform(pair_distances * _ARCSEC_PER_RAD < _DUPLICATE_RADIUS)

    _, group_id = connected_components(adjacency, directed=False)
    for g in np.flatnonzero(np.bincount(group_id) > 1):
        members = np.flatnonzero(group_id == g)
        # member -> its map of the SNR; none if it cannot be made
        snr_maps = {m: s for m in members if (s := snr_map(m)) is not None}

        # a peak of another resonance must exceed the threshold in EVERY channel of
        # the group at the same position, filtering out single-channel noise
        # spikes: then every tone reads more than one resonator, and the whole
        # group is discarded. a member with no map cannot be checked, and is left out
        group_snr = np.min(list(snr_maps.values()), axis=0) if snr_maps else None
        if group_snr is not None and _count_peaks(group_snr, min_snr) > 1:
            flags[members] = ChannelFlag.FREQ_COLLISION
            continue

        # a single peak: copies of the same resonance, and one of them is kept. the
        # reference, whose position is that of the others; otherwise the highest SNR
        # among the channels whose own map has a single peak, since a second peak in
        # some of them only does not survive the minimum above
        if k_ref is not None and k_ref in members:
            best = k_ref
        else:
            single = [m for m, s in snr_maps.items() if _count_peaks(s, min_snr) == 1]
            candidates = np.array(single) if single else members
            best = candidates[np.argmax(snr[candidates])]
        flags[members[members != best]] = ChannelFlag.DUPLICATE

    return flags


def reconstruct_focal_plane(
    scan: Scan,
    ref_channel: int | None,
    *,
    pixel_size: float | str = 4.0,
    fit_radius: float | str = 30.0,
    fwhm: float | str = 12.0,
    min_snr: float = 10.0,
    workers: int | None = -1,
) -> BeamMap:
    r"""
    Offsets, beams and gains of the detectors from a scan on a bright source.

    Every detector gets its own binned map, made with the boresight pointing only
    (all the offsets zero), in the horizontal frame and centered on the source.
    Detector :math:`j` looks at :math:`\mathbf b(t) + \boldsymbol\delta_j`, with
    :math:`\mathbf b(t)` the boresight and :math:`\boldsymbol\delta_j` its offset, so
    it sees the source when the boresight is at :math:`-\boldsymbol\delta_j`: in its
    map the source appears at :math:`\mathbf x_{0,j} = -\boldsymbol\delta_j`. A 2-D
    Gaussian fit of every map gives :math:`\mathbf x_{0,j}`, hence the offset.

    Parameters
    ----------
    scan : :class:`~tolomeo.scan.Scan`
        Scan on the source, already cleaned with the source masked (see Notes), with
        the position of the source of every sample (read by
        :func:`~tolomeo.io.read_scan` from the FITS headers). Its ``offsets`` are
        ignored: the maps use the boresight only.
    ref_channel : int or None
        Channel whose offset is set to zero: the offsets are relative to it, so it
        must have a good fit (see Raises). None:
        the offsets are from the boresight, as fitted, and the beammap has no
        reference channel.
    pixel_size : float or str, optional
        Side of the pixels of the maps. A number is in arcsec. About FWHM / 3 or
        smaller. Defaults to ``4``.
    fit_radius : float or str, optional
        Radius of the cutout used in the fit, around the brightest pixel of the
        smoothed map. A number is in arcsec. Two or three FWHM. Defaults to ``30``.
    fwhm : float or str, optional
        Expected FWHM of the beam, for the smoothing and the starting point of the
        fit. A number is in arcsec. Defaults to ``12``.
    min_snr : float, optional
        A detector whose fitted amplitude has a lower signal-to-noise ratio is
        flagged. Defaults to ``10``.
    workers : int, optional
        Maximum number of workers to use for parallel computation. If negative,
        the value wraps around from ``os.cpu_count()``. Defaults to ``-1``.

    Returns
    -------
    BeamMap
        For every channel of ``scan``: ``lon`` and ``lat``, the offsets in radians
        relative to ``ref_channel`` (from the boresight if None), and their errors
        from the fit; ``flags``, 0 for a good channel, otherwise the sum of its
        :class:`~tolomeo.beammap.ChannelFlag` (of the channels fitted less than 1
        arcsec apart, at most one is good). Also ``ref_channel`` with its
        offsets from the boresight (all None without a reference channel), ``min_snr``
        as ``snr_threshold``, the name of the source and the time range of the scan.

    Raises
    ------
    ValueError
        If the scan has no position of the source, if it has no valid sample, or if
        ``ref_channel`` is not good: its fit failed, its signal-to-noise ratio is
        below ``min_snr``, it is at the edge of the maps, or its map has the peaks
        of more resonances (:attr:`~tolomeo.beammap.ChannelFlag.FREQ_COLLISION`).
        Its position would then be wrong, and so would all the offsets relative to
        it.
    RuntimeError
        If no channel is good. The message counts the channels of every
        :class:`~tolomeo.beammap.ChannelFlag`.

    Warns
    -----
    RuntimeWarning
        If less than half of the channels are good, not counting the copies of a
        resonance (:attr:`~tolomeo.beammap.ChannelFlag.DUPLICATE`), which are not
        failures: the source, its cleaning or the parameters are probably wrong.
    """
    # everything in arcsec from here on
    pix = _to_unit(pixel_size, u.arcsec)
    radius = _to_unit(fit_radius, u.arcsec)
    fwhm = _to_unit(fwhm, u.arcsec)

    # boresight relative to the source, in the horizontal orientation (the "azel"
    # branch of _pointing_matrix). The source is the one of every sample: a planet
    # moves from one subscan to the next
    coords = scan.pointing
    _ = scan.source  # raises if the scan has no position of the source
    x, y = radec2xy(
        coords.ra, coords.dec, coords.source_ra, coords.source_dec, projection="sin"
    )
    u_bs, v_bs = rot(-x, y, -coords.par_angle)
    u_bs, v_bs = u_bs * _ARCSEC_PER_RAD, v_bs * _ARCSEC_PER_RAD

    # the maps cover the whole scan (Notes, point 8): an nx x ny grid centred on the
    # source, whose half sides are the largest distances of the valid samples of the
    # boresight from it; floor + 1 and not ceil, so that the farthest sample is inside
    valid = scan.tod.flags & np.isfinite(u_bs) & np.isfinite(v_bs)
    if not valid.any():
        raise ValueError("No valid sample in the scan.")
    nx = 2 * (int(np.abs(u_bs[valid]).max() // pix) + 1)
    ny = 2 * (int(np.abs(v_bs[valid]).max() // pix) + 1)
    logger.info(f"Maps of {nx} x {ny} pixels of {pix:g} arcsec.")

    # a fit centred closer than fit_radius to the edge of the maps is flagged
    edge_x = nx * pix / 2 - radius
    edge_y = ny * pix / 2 - radius

    # pixel of every sample, the same for all the detectors (offsets ignored):
    # pixel (iy, ix) is iy * nx + ix. Every valid sample falls inside by
    # construction: the check only guards against the rounding
    ix = np.floor((u_bs + nx * pix / 2) / pix)
    iy = np.floor((v_bs + ny * pix / 2) / pix)
    good = valid & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    index = (iy[good] * nx + ix[good]).astype(np.intp)

    def to_map(weights: NDArray[np.float64] | None) -> NDArray[np.float64]:
        """Sum over the samples of every pixel, as an ny x nx map."""
        return np.bincount(index, weights=weights, minlength=nx * ny).reshape(ny, nx)

    hits = to_map(None)
    seen = hits > 0

    # position of every pixel: the centroid of the samples that fall in it, not its
    # centre. The value of a pixel is the mean of the signal on its samples, and the
    # beam is nearly linear across a pixel, so that mean is the signal at the centroid
    # (the first-order term cancels). The rows of the raster cut the pixels anywhere:
    # the centroid can be up to half a pixel from the centre, which would shift the
    # fit. The samples of every pixel and its value do not change. The centres are
    # only used for the starting point of the fit, on the regular grid
    x_pix = np.where(seen, to_map(u_bs[good]) / np.maximum(hits, 1), np.nan)
    y_pix = np.where(seen, to_map(v_bs[good]) / np.maximum(hits, 1), np.nan)
    x_centres = (np.arange(nx) + 0.5) * pix - nx * pix / 2
    y_centres = (np.arange(ny) + 0.5) * pix - ny * pix / 2
    x_centre, y_centre = np.meshgrid(x_centres, y_centres)

    n_det = scan.tod.n_det
    smooth_sigma = fwhm * _FWHM2SIGMA / pix  # in pixels

    # noise of the smoothed maps, up to the noise of one sample, the same for all
    # the detectors. A pixel has variance 1 / hits; smoothing with the weights w
    # gives sum(w^2 / hits), and the square of a Gaussian kernel is a Gaussian
    # narrower by sqrt(2). The constant factors do not matter: it only ranks the
    # pixels by signal-to-noise ratio, so that the few samples at the edges of the
    # scan, the noisiest pixels, do not decide the sign and the start of the fit
    inv_hits = np.where(seen, 1 / np.maximum(hits, 1), 0.0)
    smooth_noise = np.sqrt(gaussian_filter(inv_hits, smooth_sigma / np.sqrt(2)))
    covered = seen & (smooth_noise > 0)

    def channel_maps(
        j: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        """Map of detector ``j``, the same map smoothed, and the noise of a sample."""
        d = scan.tod.signal[good, j]
        channel_map = np.zeros((ny, nx))
        level = to_map(d)[seen] / hits[seen]
        # the median of the map is removed: the pixels with no hit stay at zero,
        # and must not stand out of the rest of the smoothed map
        channel_map[seen] = level - np.median(level)
        smooth = gaussian_filter(channel_map, smooth_sigma)
        return channel_map, smooth, median_abs_deviation(d, scale="normal")

    def fit_channel(j: int) -> tuple[float, ...]:
        """
        Sign and Gaussian fit of detector ``j``, on its map.

        Returns ``(x0, y0, x0_err, y0_err, snr, sign)``: the centre of the fit and
        its errors in arcsec, the signal-to-noise ratio of the amplitude, and the
        sign of the source, 0 if the map is not finite. A failed fit gives NaN for
        all but the sign.
        """
        channel_map, smooth, noise = channel_maps(j)

        # the smoothed map in units of its noise, on the observed pixels
        significance = np.full((ny, nx), -np.inf)
        significance[covered] = smooth[covered] / smooth_noise[covered]

        # sign of the source in the detector (Notes, point 7): +1 if the largest
        # excursion of its smoothed map, in units of its noise, is up, -1 if down.
        # A map that is not finite keeps 0 and is not flipped: its fit fails
        s = significance[covered]
        med = np.median(s)
        sign = 0
        if np.isfinite(med):
            sign = 1 if s.max() - med >= med - s.min() else -1
            channel_map *= sign
            smooth *= sign
            significance[covered] *= sign

        err = noise / np.sqrt(np.maximum(hits, 1))  # error of every pixel

        # starting point: the most significant pixel of the map smoothed over one
        # beam, not the brightest, which on a faint source is at the edges
        k_y, k_x = np.unravel_index(np.argmax(significance), significance.shape)
        x_start, y_start = x_centre[k_y, k_x], y_centre[k_y, k_x]

        # fit on the observed pixels within fit_radius of the starting point
        cut = seen & (np.hypot(x_centre - x_start, y_centre - y_start) < radius)
        p0 = [smooth[k_y, k_x], x_start, y_start, fwhm * _FWHM2SIGMA, 0.0]
        try:
            p, cov = curve_fit(
                _gaussian_2d,
                np.vstack([x_pix[cut], y_pix[cut]]),
                channel_map[cut],
                p0=p0,
                sigma=err[cut],
                absolute_sigma=True,
            )
        except (RuntimeError, ValueError, OptimizeWarning):
            return np.nan, np.nan, np.nan, np.nan, np.nan, sign

        errors = np.sqrt(np.diag(cov))
        x0, y0 = p[1], p[2]
        x0_err, y0_err = errors[1], errors[2]
        snr = p[0] / errors[0]

        return x0, y0, x0_err, y0_err, snr, sign

    workers = _resolve_workers(workers)
    with warnings.catch_warnings():
        # a covariance that cannot be estimated is a failed fit
        warnings.simplefilter("error", OptimizeWarning)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(fit_channel, range(n_det)))

    x0, y0, x0_err, y0_err, snr, signs = np.array(results).T

    # a detector against the majority is worth a look: a wrong sign, or no source
    majority = 1 if signs.sum() >= 0 else -1
    logger.info(
        f"Sign of the source: {majority:+d} in {np.sum(signs == majority):.0f} "
        f"detectors, {-majority:+d} in {np.sum(signs == -majority):.0f}."
    )

    reasons = np.zeros(n_det, dtype=np.int64)
    reasons[~np.isfinite(x0)] |= ChannelFlag.FIT_FAILED
    reasons[(np.abs(x0) > edge_x) | (np.abs(y0) > edge_y)] |= ChannelFlag.AT_EDGE
    reasons[snr < min_snr] |= ChannelFlag.LOW_SNR

    # offsets from the boresight, in radians: minus the position of the source
    lon = -x0 / _ARCSEC_PER_RAD
    lat = -y0 / _ARCSEC_PER_RAD
    k_ref = None if ref_channel is None else scan.channel_ids.index(ref_channel)

    def snr_map(j: int) -> NDArray[np.float64] | None:
        """
        Map of the signal-to-noise ratio of detector ``j``, with the source positive.

        None if it cannot be made: no sign, or no noise to divide by.
        """
        if signs[j] == 0:
            return None

        # TODO: reuse the maps of fit_channel instead of rebuilding them
        _, smooth, noise = channel_maps(j)
        if not np.isfinite(noise) or noise <= 0:
            return None

        # the SNR is that of the smoothed map, defined wherever the smoothing reaches an
        # observed pixel: on the observed pixels only, an island would break along the
        # empty rows between the scan lines and count as more peaks
        smoothed = smooth_noise > 0
        # smooth_noise above dropped constant factors because it only ranked
        # pixels; here we need the actual SNR per pixel. squaring a normalised
        # 2-D Gaussian of width sigma leaves a prefactor 1 / (4 * pi * sigma^2)
        # in front of the narrower kernel of width sigma / sqrt(2)
        snr_of_j = np.zeros((ny, nx))
        snr_of_j[smoothed] = (
            signs[j]
            * smooth[smoothed]
            / smooth_noise[smoothed]
            * (np.sqrt(4 * np.pi) * smooth_sigma / noise)
        )
        return snr_of_j

    # found before the reference is checked: a reference in a collision is not good
    reasons |= _flag_duplicates(lon, lat, snr, snr_map, min_snr, k_ref)

    # channels of every reason, for the messages; a channel can have more than one
    counts = ", ".join(
        f"{np.count_nonzero(reasons & flag)} {flag.name}"
        for flag in ChannelFlag
        if np.any(reasons & flag)
    )

    # a beammap without good channels is of no use: stop here, before the reference,
    # which is not good either, hides why
    if not np.any(reasons == 0):
        raise RuntimeError(
            f"No good channel out of {n_det} ({counts}; a channel can have more than "
            "one reason). Check that the source is in the scan and bright enough, "
            "and the values of fwhm, fit_radius and min_snr."
        )

    # the copies of a resonance are not failures: they do not count
    n_good = np.count_nonzero(reasons == 0)
    copies = np.count_nonzero(reasons == ChannelFlag.DUPLICATE)
    bad = np.count_nonzero(reasons != 0) - copies
    flagged = f" (flagged: {counts})" if counts else ""
    logger.info(f"{n_good} good channels out of {n_det}{flagged}.")

    fraction = n_good / (n_good + bad)
    if fraction < _MIN_GOOD_FRACTION:
        _warn(
            f"Only {n_good} of {n_good + bad} channels ({100 * fraction:.0f}%) are good, "
            f"the {copies} copies of a resonance aside (flagged: {counts}). Check that "
            "the source is in the scan and bright enough, and the values of fwhm, "
            "fit_radius and min_snr.",
            RuntimeWarning,
        )

    # offsets relative to ref_channel, if there is one
    ref_lon = ref_lat = None
    if k_ref is not None:
        # a finite position is not enough: a fit on noise, at the edge, or on the
        # peaks of more resonances would shift all the offsets by its error.
        # DUPLICATE does not count: a copy has the right position
        bad = reasons[k_ref] & (
            ChannelFlag.FIT_FAILED
            | ChannelFlag.LOW_SNR
            | ChannelFlag.AT_EDGE
            | ChannelFlag.FREQ_COLLISION
        )
        if bad:
            raise ValueError(
                f"The reference channel {ref_channel} is not good "
                f"({ChannelFlag(int(bad)).name}): choose another channel, or None "
                "for the offsets from the boresight."
            )

        ref_lon, ref_lat = float(lon[k_ref]), float(lat[k_ref])
        lon -= ref_lon
        lat -= ref_lat

    beammap = BeamMap(
        channel_ids=np.array(scan.channel_ids),
        flags=reasons,
        lat=lat,
        lon=lon,
        lat_error=y0_err / _ARCSEC_PER_RAD,
        lon_error=x0_err / _ARCSEC_PER_RAD,
        ref_channel=ref_channel,
        ref_lat=ref_lat,
        ref_lon=ref_lon,
        snr_threshold=min_snr,
        source_name=scan.pointing.source_name,
        time_range=(float(np.nanmin(scan.tod.time)), float(np.nanmax(scan.tod.time))),
    )

    return beammap
