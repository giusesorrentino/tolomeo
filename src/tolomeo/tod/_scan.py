from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import Literal

import astropy.units as u
import numpy as np
from astropy.coordinates import FK5, EarthLocation, get_body, solar_system_ephemeris
from astropy.time import Time
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, field_validator
from scipy.fft import next_fast_len
from scipy.interpolate import make_lsq_spline
from scipy.signal import welch
from scipy.stats import median_abs_deviation

from .._lib.messages import _warn
from .._lib.parallel import _resolve_workers
from .._lib.units import _ARCMIN_PER_RAD, _SECONDS_PER_DAY, Arcsec
from .._signal.realization import fill_gaps, rfft_variances
from .._typing import EphemeridesType, SolarSystemBody
from ..coords import Coordinates
from ..coords._transforms import radec2xy, xy2radec
from ._tod import _JUMP_FACTOR, TimeOrderedData

__all__ = ["Scan", "ScanSpec"]

# samples fitted on each side of a gap, in units of the length of the gap
_GAP_FIT_WINDOW_FACTOR = 2

# spacing, in seconds, of the interior knots of the spline of patch(mode="spline"): the
# spline follows the variations slower than about twice the spacing, and the faster ones
# are left to the white noise. A choice, not a standard value
_SPLINE_KNOT_SPACING = 0.5

# Sardinia Radio Telescope, WGS84 (SRT documentation, "Antenna"), written out so that
# no registry of the sites is downloaded from astropy
_SRT_LOCATION = EarthLocation.from_geodetic(
    lon=9.2451601 * u.deg, lat=39.4930382 * u.deg, height=650 * u.m
)

# seconds between the positions of a body computed by make_comoving, interpolated
# linearly in between: on the Moon over an hour the error is below 0.01 arcsec
_EPHEMERIS_STEP = 10.0


class ScanSpec(BaseModel):
    """
    Where a scan is on disk, and a pointing correction to apply when reading it.

    Attributes
    ----------
    path : str or :class:`~pathlib.Path`
        Directory with the FITS subscans; turned into an absolute ``Path``.
    ra_offset, dec_offset : float
        Correction added to the boresight RA and Dec (see
        :func:`tolomeo.coords._transforms.shift_boresight`). A number is in arcsec;
        ``"1.5 arcmin"`` or an :class:`~astropy.units.Quantity` is converted to arcsec.
        Defaults to ``0.0``.
    """

    model_config = ConfigDict(extra="forbid")

    path: Path
    ra_offset: Arcsec = 0.0  # implicit unit: arcsec
    dec_offset: Arcsec = 0.0  # implicit unit: arcsec

    @field_validator("path")
    @classmethod
    def _resolve_path(cls, path: Path) -> Path:
        """Turn the path into an absolute one (a str is converted to Path before)."""
        return path.resolve()


class Scan(BaseModel):
    """
    One observation: the TOD, the boresight pointing and the detector offsets.

    Attributes
    ----------
    tod : :class:`~tolomeo.tod.TimeOrderedData`
        Signal ``(n_samples, n_det)``, time, flags and subscan boundaries.
    coordinates : :class:`~tolomeo.coords.Coordinates`
        Boresight pointing, one value per sample (``(n_samples,)`` arrays, radians).
    offsets : dict of str to :class:`~numpy.ndarray` of float64
        ``"lon"`` and ``"lat"``: offset of every detector from the boresight in the
        focal plane, in radians. Each of shape ``(n_det,)``.
    channel_ids : list of int
        Beammap id of every detector, in the order of the columns of the signal.
        Length ``n_det``.
    telescope : str, optional
        Name of the telescope, written in the FITS map as ``TELESCOP``.
        Defaults to ``"SRT"``.
    instrument : str, optional
        Name of the instrument, written in the FITS map as ``INSTRUME``.
        Defaults to ``"MISTRAL"``.
    """

    # numpy arrays are not pydantic types: they are only checked with isinstance
    model_config = ConfigDict(arbitrary_types_allowed=True)

    tod: TimeOrderedData
    coordinates: Coordinates
    offsets: dict[str, NDArray[np.float64]]
    channel_ids: list[int]
    telescope: str | None = "SRT"
    instrument: str | None = "MISTRAL"

    def select(self, mask: NDArray[np.bool_]) -> Scan:  # mask has shape (n_samples,)
        """
        Keep only the samples where ``mask`` is True, in the TOD and in the pointing.

        Parameters
        ----------
        mask : :class:`~numpy.ndarray` of bool
            True for the samples to keep. Shape ``(n_samples,)``.

        Returns
        -------
        :class:`~tolomeo.tod.Scan`
            A new scan; ``offsets`` and ``channel_ids`` are shared, not copied.
        """
        return self.model_copy(
            update={
                "tod": self.tod.select(mask),
                "coordinates": self.coordinates.select(mask),
            }
        )

    @property
    def source(self) -> tuple[float, float]:
        """
        Position ``(ra, dec)`` of the source, in radians, from the FITS headers.

        :func:`~tolomeo.io.read_scan` reads it from the header of every subscan
        (:attr:`~tolomeo.coords.Coordinates.source_ra` and ``source_dec``). It is
        the same at every sample for a fixed source; a planet moves, and the
        position is the one of the sample in the middle of the scan.

        Raises
        ------
        ValueError
            If the coordinates have no position of the source (a scan built by
            hand): then give the center explicitly.
        """
        ra, dec = self.coordinates.source_ra, self.coordinates.source_dec
        if ra is None or dec is None or ra.size == 0:
            raise ValueError(
                "The scan has no position of the source: give the center explicitly."
            )

        mid = ra.size // 2
        return float(ra[mid]), float(dec[mid])

    @property
    def scan_speed(self) -> float:
        """
        Median speed of the boresight on the sky, in arcmin/s.

        Computed subscan by subscan, from the good samples with a finite pointing;
        subscans with fewer than two such samples are skipped. Raise ``ValueError`` if
        none is left.
        """
        speed = []
        for start, stop in pairwise(self.tod.segments):
            if stop - start < 2:
                continue

            ra = self.coordinates.ra[start:stop]
            dec = self.coordinates.dec[start:stop]
            t = self.tod.time[start:stop] * _SECONDS_PER_DAY

            ok = self.tod.flags[start:stop] & np.isfinite(ra) & np.isfinite(dec)
            ra = np.unwrap(ra[ok])

            if ok.sum() < 2:
                continue

            v = np.hypot(
                np.cos(dec[ok]) * np.gradient(ra, t[ok]), np.gradient(dec[ok], t[ok])
            )
            speed.append(v)

        if not speed:
            raise ValueError("No valid subscan.")

        speed = np.concatenate(speed)
        return np.median(speed) * _ARCMIN_PER_RAD

    def to(
        self,
        unit: str | u.UnitBase,
        *,
        frequency: float | str | u.Quantity = 90.0,
        beam_fwhm: float | str | u.Quantity = 12.0,
    ) -> Scan:
        """
        The same scan with its TOD in another unit.

        :meth:`TimeOrderedData.to <tolomeo.tod.TimeOrderedData.to>` on ``tod``, with
        the same arguments; the coordinates and the offsets are shared with this scan,
        not copied. Convert the scan before
        :func:`~tolomeo.mapmaking.estimate_inverse_noise`: the map of
        :func:`~tolomeo.mapmaking.gls_map` does not depend on the unit of the noise
        model, but ``lag_zero``, and so the weights of the map, are an inverse
        variance in the unit of the scan the model was estimated on.

        Parameters
        ----------
        unit : str or :class:`~astropy.units.UnitBase`
            The new unit, for example ``"mK"`` or ``"mJy/beam"``. A string is read as a
            FITS unit string.
        frequency : float, str or :class:`~astropy.units.Quantity`, optional
            Frequency of the conversion to or from ``Jy/beam``. A number is in GHz.
            Defaults to ``90``.
        beam_fwhm : float, str or :class:`~astropy.units.Quantity`, optional
            FWHM of the beam of the instrument, for the conversion to or from
            ``Jy/beam``. A number is in arcsec. Defaults to ``12``.

        Returns
        -------
        :class:`~tolomeo.tod.Scan`
            A copy with the converted TOD.

        Raises
        ------
        ValueError
            As :meth:`TimeOrderedData.to <tolomeo.tod.TimeOrderedData.to>`.
        """
        tod = self.tod.to(unit, frequency=frequency, beam_fwhm=beam_fwhm)
        return self.model_copy(update={"tod": tod})

    # TODO(patch):
    # - the spectrum below the resolution of the stretches of known samples is the flat
    #   extension. Iterating (fill, Welch with long blocks on the filled TOD, fill
    #   again) does not fix it: in simulations with the holes of MISTRAL it settles on
    #   a spectrum 1.5 (1/f^1.2) to 3-5 (1/f^2) times the true one at low frequency
    #   (code in .tolomeo/backup/_scan_with_niter.py);
    # - a maximum gap length (a long stop of the telescope would take GB).
    # See also the gap filling of sotodlib:
    # https://sotodlib.readthedocs.io/en/latest/_modules/sotodlib/tod_ops/gapfill.html
    def patch(
        self,
        mode: Literal["constrained", "spline"] = "constrained",
        where: Literal["gap", "flag", "both"] = "gap",
        side: Literal["previous", "next"] = "previous",
        seed: int | None = 0,
        background: NDArray[np.bool_] | None = None,
        empty_spectrum: Literal["raise", "warn"] = "raise",
        workers: int | None = -1,
    ) -> Scan:
        r"""
        The same scan with its holes filled: the time gaps, the flagged samples or both.

        A gap is a jump in ``tod.time`` longer than 1.5 sampling steps, as between two
        subscans: the missing samples are inserted, one sampling step apart, so that
        the spectral estimates and the filters in the time domain see a continuous
        TOD. A flagged sample (``tod.flags`` False, as the turnarounds) is filled in
        place. A hole is a run of contiguous samples to fill: with ``where="both"`` the
        flagged samples around a gap and the gap make one hole.

        With ``mode="spline"`` the signal of a detector in a hole is a cubic
        least-squares spline (:func:`~scipy.interpolate.make_lsq_spline`) fitted on the
        known samples on the two sides of the hole: twice as many samples per side as
        the hole has, and at least a quarter of the shortest stretch of known samples,
        but never past the next hole or the boundary of the chunk. Its interior knots
        are every 0.5 s (``_SPLINE_KNOT_SPACING``) on the two sides and none inside the
        hole, so that it crosses the hole with one cubic. A hole with known samples on
        one side only (at the start or the end of a chunk) gets their mean instead,
        since a spline would extrapolate. On top goes white noise, with the standard
        deviation of the residuals of the fit (from their median absolute deviation,
        robust to a glitch or to the source in the window). This is enough for holes
        short compared to the time scale of the :math:`1/f` noise,
        :math:`1/f_{\rm knee}`: over longer holes the spline adds power at low
        frequency.

        With ``mode="constrained"`` the holes are a constrained realization
        (:func:`~tolomeo._signal.realization.fill_gaps`, Hoffman & Ribak 1991):
        Gaussian noise with the spectrum of the detector, consistent with all its known
        samples, so that the TOD stays continuous at the edges of every hole. The
        spectrum comes from Welch's method on the stretches of known samples only,
        with blocks chosen as in :func:`~tolomeo.mapmaking.estimate_inverse_noise`, so
        that no fill enters it. With ``background`` the stretches stop at its False
        samples too, so that the source stays out of it as well. Below its resolution
        the spectrum is taken flat: there the data do not constrain it.

        The known samples are all the original ones with ``where="gap"`` (the flagged
        ones too, which are kept as they are), and only the good ones with ``"flag"``
        and ``"both"``. Every chunk of the TOD (``tod.chunks``, one per directory of
        the scan) is patched by itself: the jump between two chunks is not filled, the
        fit windows stop at their boundaries, and the constrained realization of a
        chunk has the spectrum of that chunk only.

        Every filled sample is flagged (``tod.flags`` False), so that the map leaves
        it out, and patched (``tod.patched`` True), so that the noise spectra use it
        (see :attr:`TimeOrderedData.spectrum_flags
        <tolomeo.tod.TimeOrderedData.spectrum_flags>`). The inserted samples have no
        pointing (NaN); the position of the source is copied from the sample before
        the gap, because :attr:`source` reads it at one sample. The flagged samples
        keep their pointing.

        Parameters
        ----------
        mode : {"constrained", "spline"}, optional
            How the signal in a gap is made: a constrained realization of the noise,
            or the faster least-squares spline with white noise.
            Defaults to ``"constrained"``.
        where : {"gap", "flag", "both"}, optional
            What is filled: the time gaps (inserting their samples), the flagged
            samples (in place, with no sample inserted), or both in one fill.
            Defaults to ``"gap"``.
        side : {"previous", "next"}, optional
            Subscan that the new samples of a gap between two subscans join: the one
            before the gap, at its end, or the one after it, at its start.
            Defaults to ``"previous"``.
        seed : int or None, optional
            Seed of the noise of the fill; every detector gets its own generator
            from it. With the same seed the patch is the same, with any ``workers``.
            Defaults to ``0``; None gives a different noise at every call.
        background : :class:`~numpy.ndarray` of bool, optional
            With ``mode="constrained"``, True for the samples that the spectrum of the
            fill can use: False on the source (a mask of :mod:`~tolomeo.masks`),
            so that its signal does not enter the noise of the fill. It only narrows
            the spectrum: the fill stays consistent with all the known samples, the
            source included. Shape ``(n_samples,)``, the same for every detector, or
            ``(n_samples, n_det)``, on this scan: build it after the cleaning, which
            drops the samples with no pointing. Ignored with ``mode="spline"``.
            Defaults to ``None``: every known sample.
        empty_spectrum : {"raise", "warn"}, optional
            With ``mode="constrained"``, what to do with a detector that has no Welch
            block in a chunk, so no spectrum for its fill: every stretch of known
            samples inside ``background`` is shorter than the block, as when the mask
            covers most of the chunk. ``"raise"``: a ``ValueError`` that names the
            detector and the chunk. ``"warn"``: its holes in that chunk are filled as
            with ``mode="spline"``, which needs no spectrum, and one
            ``RuntimeWarning`` at the end lists them. Defaults to ``"raise"``.
        workers : int or None, optional
            Threads: the detectors are filled in parallel. Negative values count back
            from the number of cores, None is one thread (see
            :func:`~tolomeo._lib.parallel._resolve_workers`). Defaults to ``-1``: all
            the cores.

        Returns
        -------
        :class:`~tolomeo.tod.Scan`
            A new scan with the holes filled, and ``tod.segments`` and ``tod.chunks``
            moved by the inserted samples; ``offsets`` and ``channel_ids`` are shared,
            not copied. A copy of this scan if there is nothing to fill.

        Raises
        ------
        ValueError
            If ``mode``, ``where``, ``side`` or ``empty_spectrum`` is not one of the
            accepted values, if ``background`` does not have the shape of this scan,
            or, with ``empty_spectrum="raise"``, if a detector has no spectrum in a
            chunk with holes.

        Warns
        -----
        RuntimeWarning
            With ``mode="constrained"``, if the conjugate gradient of the constrained
            realization of a detector does not converge, and with
            ``empty_spectrum="warn"`` if some holes were filled with the spline.
        """
        workers = _resolve_workers(workers)

        mode, where, side = mode.lower(), where.lower(), side.lower()
        if mode not in ("constrained", "spline"):
            raise ValueError(f"`mode` must be 'constrained' or 'spline', got {mode!r}.")
        if where not in ("gap", "flag", "both"):
            raise ValueError(f"`where` must be 'gap', 'flag' or 'both', got {where!r}.")
        if side not in ("previous", "next"):
            raise ValueError(f"`side` must be 'previous' or 'next', got {side!r}.")
        if empty_spectrum not in ("raise", "warn"):
            raise ValueError(
                f"`empty_spectrum` must be 'raise' or 'warn', got {empty_spectrum!r}."
            )
        if background is not None:
            shapes = ((self.tod.n_samples,), (self.tod.n_samples, self.tod.n_det))
            if background.shape not in shapes:
                raise ValueError(
                    f"`background` must have shape {shapes[0]} or {shapes[1]}, the "
                    f"samples and detectors of this scan, got {background.shape}: "
                    "build it on the scan to patch, after the cleaning."
                )

        # one generator per detector: a Generator must not be shared between threads
        rngs = np.random.default_rng(seed).spawn(self.tod.n_det)

        return self._patch_tod(
            mode, where, side, rngs, background, empty_spectrum, workers
        )

    def make_comoving(
        self,
        body: SolarSystemBody,
        location: EarthLocation | None = None,
        ephemeris: EphemeridesType = "builtin",
    ) -> Scan:
        """
        Transform the scan into a reference frame comoving with a Solar System body.

        The position of ``body`` seen from ``location`` is computed with the selected
        Solar System ephemeris every 10 s, and interpolated to every sample. It is in
        FK5 (J2000) without aberration, as the coordinates of the scan. The boresight
        pointing is then expressed relative to the moving body, so that the body
        appears stationary at its position at the middle of the scan in time.

        The transformation is performed in two steps:

        1. Project the boresight coordinates onto the SIN tangent plane centered
        on the instantaneous position of the body.
        2. Reproject those offsets onto a fixed tangent plane centered on the
        position of the body at the middle of the scan.

        The resulting scan has a stationary source position, while the telescope
        pointing describes the motion of the boresight relative to the source.

        Parameters
        ----------
        body : :class:`~tolomeo._typing.SolarSystemBody`
            Solar System body to track, e.g. ``"jupiter"``, ``"mars"`` or
            ``"moon"``.
        location : :class:`~astropy.coordinates.EarthLocation`, optional
            Location of the observer, for the parallax of the body (about 57 arcmin
            for the Moon). Defaults to the Sardinia Radio Telescope (SRT).
        ephemeris : :class:`~tolomeo._typing.EphemeridesType`, optional
            Solar System ephemeris used to calculate the body's position.
            ``"builtin"`` needs no download; the JPL ones (``"jpl"``, ``"de430"``,
            ``"de432s"``, ``"de440"``, ``"de440s"``) need ``jplephem`` and download
            their kernel. ``"pluto"`` is only in the JPL ones. Defaults to
            ``"builtin"``.

        Returns
        -------
        :class:`~tolomeo.tod.Scan`
            A new scan with the boresight coordinates expressed in the
            body-comoving reference frame. The original scan is not modified;
            its TOD, detector offsets and channel IDs are shared.

        Raises
        ------
        ValueError
            If the scan contains no samples.
        """
        if self.tod.n_samples == 0:
            raise ValueError("Cannot make an empty scan comoving.")

        if location is None:
            location = _SRT_LOCATION

        # the ephemeris on a grid of _EPHEMERIS_STEP seconds over the scan: get_body
        # on every sample takes tens of seconds, and the motion is smooth
        start, stop = np.nanmin(self.tod.time), np.nanmax(self.tod.time)
        n_grid = int(np.ceil((stop - start) * _SECONDS_PER_DAY / _EPHEMERIS_STEP)) + 1
        grid = np.linspace(start, stop, max(n_grid, 2))
        with solar_system_ephemeris.set(ephemeris):
            body_coords = get_body(
                body, Time(grid, format="mjd", scale="utc"), location=location
            )

        # get_body gives the apparent position seen from location, in GCRS. Only the
        # direction goes to FK5: with the distance, astropy would move the origin to
        # the barycentre of the Solar System (some 20 degrees for the Moon). Without
        # it the observer stays, and the aberration (about 20 arcsec) is removed, as
        # in the RA and Dec J2000 of the scan
        direction = body_coords.frame.realize_frame(
            body_coords.represent_as("unitspherical")
        )
        xyz = direction.transform_to(FK5()).cartesian.xyz.value  # (3, n_grid)

        def position(mjd: NDArray[np.float64] | float) -> tuple:
            """RA and Dec of the body at ``mjd``, interpolated on unit vectors."""
            v = np.array([np.interp(mjd, grid, component) for component in xyz])
            v /= np.linalg.norm(v, axis=0)
            return np.arctan2(v[1], v[0]) % (2 * np.pi), np.arcsin(np.clip(v[2], -1, 1))

        ra_body, dec_body = position(self.tod.time)
        # reference: the body at the middle of the scan in time
        ra_ref, dec_ref = position(0.5 * (start + stop))

        # boresight position relative to the instantaneous body position.
        x, y = radec2xy(
            self.coordinates.ra,
            self.coordinates.dec,
            ra_body,
            dec_body,
            projection="sin",
        )

        # reproject the relative offsets onto a fixed tangent plane.
        ra_comoving, dec_comoving = xy2radec(
            x,
            y,
            ra_ref,
            dec_ref,
            projection="sin",
        )

        # keep the source position stationary in the new reference frame.
        source_ra = np.full(self.tod.n_samples, ra_ref)
        source_dec = np.full(self.tod.n_samples, dec_ref)

        new_coordinates = self.coordinates.model_copy(
            update={
                "ra": ra_comoving,
                "dec": dec_comoving,
                "source_ra": source_ra,
                "source_dec": source_dec,
            }
        )

        return self.model_copy(update={"coordinates": new_coordinates})

    def _patch_tod(
        self,
        mode: str,
        where: str,
        side: str,
        rngs: list[np.random.Generator],
        background: NDArray[np.bool_] | None,
        empty_spectrum: str,
        workers: int,
    ) -> Scan:
        """Insert the missing samples and fill the holes, as :meth:`patch` does."""
        tod, coords = self.tod, self.coordinates
        sample_rate = tod.sample_rate

        # time from the first sample, in seconds (tod.time is in MJD). A jump is a
        # time step longer than _JUMP_FACTOR sampling steps; jump_end is the first
        # sample after it. Only the jumps inside a chunk are filled: two chunks are
        # independent, and the time between them (minutes to days) is not a gap of the
        # TOD. With "flag" no sample is inserted
        seconds = (tod.time - tod.time[0]) * _SECONDS_PER_DAY
        steps = np.diff(seconds)
        jump_end = np.flatnonzero(steps > _JUMP_FACTOR / sample_rate) + 1
        jump_end = jump_end[~np.isin(jump_end, tod.chunks)]
        if where == "flag":
            jump_end = jump_end[:0]
        jump_start = jump_end - 1  # the last sample before the jump

        # number of missing samples in every gap, and for every new sample the index
        # of the original sample it goes before. np.insert reads all the indices on
        # the original array, and inserts the values of a repeated index in order
        gap_len = np.round(steps[jump_start] * sample_rate).astype(int) - 1
        insert_index = np.repeat(jump_end, gap_len)

        # True for the original samples of the new TOD, False for the inserted ones;
        # the new samples are flagged, so that the map leaves them out
        original = np.insert(np.ones(tod.n_samples, dtype=bool), insert_index, False)
        flags = np.insert(tod.flags, insert_index, False)
        # the background on the samples of the new TOD, one column per detector (a 1D
        # one is repeated, as a read-only view); its value on the inserted samples
        # does not matter, since they are not known
        if background is not None:
            background = background.reshape(tod.n_samples, -1)
            background = np.insert(background, insert_index, True, axis=0)
            background = np.broadcast_to(background, (background.shape[0], tod.n_det))

        # the samples kept as they are: all the original ones with "gap" (the flagged
        # ones too), only the good ones with "flag" and "both", so that the flagged
        # ones are filled as well
        known = original if where == "gap" else flags
        if known.all():
            return self.model_copy()

        # times of the new samples, one sampling step apart after the sample before
        # the gap; the original times are kept as they are
        new_seconds = [
            seconds[start] + np.arange(1, length + 1) / sample_rate
            for start, length in zip(jump_start, gap_len, strict=True)
        ]
        inserted_seconds = np.concatenate([np.empty(0), *new_seconds])
        new_times = tod.time[0] + inserted_seconds / _SECONDS_PER_DAY
        time = np.insert(tod.time, insert_index, new_times)
        seconds = (time - time[0]) * _SECONDS_PER_DAY

        # every filled sample is patched, so that the spectra use it
        patched = (
            np.zeros(tod.n_samples, dtype=bool) if tod.patched is None else tod.patched
        )
        patched = np.insert(patched, insert_index, True) | ~known

        # every boundary moves by the number of new samples before it, which
        # searchsorted counts. For a gap right on a boundary of subscans,
        # side="right" counts its samples as before the boundary (they join the
        # previous subscan), "left" as after it (they join the next one). No sample
        # goes on a boundary of chunks, so there the side does not matter
        n_before = np.searchsorted(
            insert_index, tod.segments, side="right" if side == "previous" else "left"
        )
        segments = tod.segments + n_before
        chunks = tod.chunks + np.searchsorted(insert_index, tod.chunks)

        # the new signal of all the detectors, with zeros in the new samples until
        # they are filled, one column per thread (columns do not share memory)
        signal = np.insert(tod.signal, insert_index, 0.0, axis=0)

        # stretches of the new TOD, each all known or all to fill and inside one chunk:
        # they end where `known` changes and at every boundary of chunks. A hole is a
        # stretch to fill
        edges = np.union1d(np.flatnonzero(np.diff(known.astype(np.int8))) + 1, chunks)
        starts, stops = edges[:-1], edges[1:]
        lengths = stops - starts
        is_hole = ~known[starts]

        # the windows of the spline, for mode="spline" and for the holes of
        # mode="constrained" with no spectrum. Samples fitted on each side of every
        # hole: at least _GAP_FIT_WINDOW_FACTOR times the hole and a quarter of the
        # shortest known stretch, but at most the known stretch next to it, in the
        # same chunk; none on a side where the hole touches the boundary of the chunk
        chunk_of = np.searchsorted(chunks, starts, side="right") - 1
        # (no known stretch at all: nothing to fit, and _spline_fill gives zeros)
        min_window = lengths[~is_hole].min() // 4 if (~is_hole).any() else 0
        holes = []
        for i in np.flatnonzero(is_hole):
            want = max(min_window, _GAP_FIT_WINDOW_FACTOR * lengths[i])
            left = right = 0
            if i > 0 and chunk_of[i - 1] == chunk_of[i]:
                left = min(want, lengths[i - 1])
            if i + 1 < starts.size and chunk_of[i + 1] == chunk_of[i]:
                right = min(want, lengths[i + 1])
            fit = np.r_[starts[i] - left : starts[i], stops[i] : stops[i] + right]
            holes.append((slice(starts[i], stops[i]), fit))

        if mode == "spline":

            def patch_detector(j: int) -> None:
                """The fill of every hole of detector ``j``, from its window."""
                for hole, fit in holes:
                    signal[hole, j] = _spline_fill(
                        seconds[fit], signal[fit, j], seconds[hole], rngs[j]
                    )

        else:
            # imported here because mapmaking imports tod: at the top of the module
            # the import would be circular
            from ..mapmaking._noise import _FLOOR_FACTOR, _auto_nperseg

            # (detector, chunk) with no spectrum, filled with the spline; appended from
            # the threads, read after them
            no_spectrum = []

            # the spectrum of every chunk with holes, in the thread of each detector:
            # Welch on the stretches of samples that are known and inside `background`
            # (different for every detector), so that neither the fills nor the source
            # enter it. Blocks chosen on those same stretches, as estimate_inverse_noise
            # does on its own, so that a mask that cuts them still leaves whole blocks;
            # with its floor so that every variance is positive
            def patch_detector(j: int) -> None:
                """The constrained realization of detector ``j``, chunk by chunk."""
                for c, (a, b) in enumerate(pairwise(chunks)):
                    rows = slice(a, b)
                    cell = (rows, j)
                    if known[rows].all() or not known[rows].any():
                        continue  # nothing to fill, or nothing to fill it from
                    # not &=: known[rows] is a view, and known must not change
                    good = known[rows]
                    if background is not None:
                        good = good & background[cell]
                    psd = None
                    if good.any():
                        nperseg = _auto_nperseg(time[rows], good, sample_rate)
                        freqs, psd = _welch_on_runs(
                            signal[cell], good, sample_rate, nperseg
                        )
                    if psd is None or not np.isfinite(psd).all():
                        if empty_spectrum == "raise":
                            raise ValueError(
                                f"Detector {self.channel_ids[j]} has no Welch block "
                                f"in chunk {c}: its known samples inside `background` "
                                "make no stretch as long as a block. Use a background "
                                "that masks less, or empty_spectrum='warn' to fill "
                                "these holes with the spline."
                            )
                        no_spectrum.append((j, c))
                        for hole, fit in holes:
                            if a <= hole.start < b:
                                signal[hole, j] = _spline_fill(
                                    seconds[fit], signal[fit, j], seconds[hole], rngs[j]
                                )
                        continue
                    psd = np.maximum(psd, np.median(psd, axis=0) * _FLOOR_FACTOR)
                    signal[cell] = _constrained_fill(
                        signal[cell],
                        known[rows],
                        freqs,
                        psd,
                        sample_rate,
                        rngs[j],
                    )

        # one detector per thread, each with its own generator; list() raises the
        # exception of a thread, if any
        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(patch_detector, range(tod.n_det)))
        if mode != "spline" and no_spectrum:
            channels = sorted({self.channel_ids[j] for j, _ in no_spectrum})
            _warn(
                f"{len(no_spectrum)} chunks of detectors had no Welch block, and their "
                f"holes were filled with the spline (channels {channels}).",
                RuntimeWarning,
            )

        # no pointing for the new samples (NaN: they fall outside every map); the
        # position of the source, when there is one, is copied from the sample before
        # the gap. The flagged samples keep their pointing
        pointing = {
            name: np.insert(getattr(coords, name), insert_index, np.nan)
            for name in ("ra", "dec", "az", "el", "par_angle")
        }
        for name in ("source_ra", "source_dec"):
            values = getattr(coords, name)
            if values is not None:
                pointing[name] = np.insert(
                    values, insert_index, values[insert_index - 1]
                )

        new_tod = tod.model_copy(
            update={
                "signal": signal,
                "time": time,
                "flags": flags,
                "segments": segments,
                "chunks": chunks,
                "patched": patched,
            }
        )
        return self.model_copy(
            update={"tod": new_tod, "coordinates": coords.model_copy(update=pointing)}
        )


def _spline_fill(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    x_new: NDArray[np.float64],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """
    Signal at the times ``x_new`` of a hole, from the samples ``(x, y)`` around it.

    A cubic least-squares spline fitted on ``(x, y)``, with its interior knots every
    ``_SPLINE_KNOT_SPACING`` seconds on each side of the hole and none inside it, plus
    white noise with the standard deviation of the residuals of the fit: the spline
    gives the slow part of the signal, the noise its fluctuations. When the samples
    are on one side of the hole only, or too few for the knots, the slow part is
    their mean, since a spline would extrapolate. With no sample at all, zeros.
    """
    if x.size == 0:
        return np.zeros(x_new.size)

    k = 3  # cubic
    left, right = x[x < x_new[0]], x[x > x_new[-1]]
    # interior knots from the outer end of each side towards the hole, so that the
    # last knot before the hole and the first after it are within one spacing of it
    interior = np.r_[
        np.arange(left[0], left[-1], _SPLINE_KNOT_SPACING)[1:] if left.size else [],
        np.arange(right[-1], right[0], -_SPLINE_KNOT_SPACING)[1:][::-1]
        if right.size
        else [],
    ]
    # twice as many samples as coefficients, so that the fit is well determined
    if left.size and right.size and x.size >= 2 * (interior.size + k + 1):
        knots = np.r_[[x[0]] * (k + 1), interior, [x[-1]] * (k + 1)]
        spline = make_lsq_spline(x, y, knots, k=k)
        model, model_new = spline(x), spline(x_new)
    else:
        model = np.full(x.size, y.mean())
        model_new = np.full(x_new.size, y.mean())

    # scale="normal" turns the median absolute deviation of the residuals into a
    # standard deviation for Gaussian noise (x 1.4826)
    sigma = median_abs_deviation(y - model, scale="normal")
    return model_new + sigma * rng.standard_normal(x_new.size)


def _constrained_fill(
    column: NDArray[np.float64],
    known: NDArray[np.bool_],
    freqs: NDArray[np.float64],
    psd: NDArray[np.float64],
    sample_rate: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """
    ``column`` with its holes (``known`` False) drawn as a constrained realization.

    ``psd`` at ``freqs`` is the one-sided spectrum of the detector, from
    :func:`_welch_on_runs` on the known samples.
    :func:`~tolomeo._signal.realization.fill_gaps` keeps the known samples and draws
    the others.
    """
    # the FFTs of fill_gaps are fast only for lengths with small prime factors: the
    # column is padded to the next such length with samples that are gaps too (drawn
    # and then dropped), which also keep the two ends of the column apart in the
    # circulant covariance
    n = len(column)
    pad = next_fast_len(n, real=True) - n
    padded = np.concatenate((column, np.zeros(pad)))
    good = np.concatenate((known, np.zeros(pad, dtype=bool)))

    # fill_gaps wants a TOD with zero mean
    mean = column[known].mean()
    variances = rfft_variances(freqs, psd, n + pad, sample_rate)
    filled = fill_gaps(padded - mean, good, variances, rng)[:n]

    # only the holes are written: adding the mean back to the whole column would move
    # the known samples by a rounding error
    out = column.copy()
    out[~known] = filled[~known] + mean
    return out


def _welch_on_runs(
    x: NDArray[np.float64],
    good: NDArray[np.bool_],
    sample_rate: float,
    nperseg: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Welch's method on the runs of good samples only.

    Every run of contiguous good samples at least ``nperseg`` long gets its own
    estimate, with the blocks of :func:`scipy.signal.welch` (Hann window, half
    overlap); the estimates are averaged with the number of blocks of each run as
    weight, which is the average over all the blocks. No block crosses a bad sample,
    so the values of the bad samples never enter the spectrum. ``x`` is one detector,
    ``(n_samples,)``, or several, ``(n_samples, n_det)``, with the same ``good``: the
    spectra of all the columns come from one call of Welch per run.

    Returns
    -------
    freqs, psd : :class:`~numpy.ndarray` of float64
        Frequencies, in Hz, and one-sided PSD of every column. Shape
        ``(nperseg // 2 + 1,)`` and ``(nperseg // 2 + 1,)`` or
        ``(nperseg // 2 + 1, n_det)``. The PSD is NaN if no run holds a block.
    """
    # first and one-past-last sample of every run of good samples
    edges = np.flatnonzero(np.diff(np.r_[0, good.astype(np.int8), 0]))
    freqs = np.fft.rfftfreq(nperseg, 1 / sample_rate)
    total, n_blocks = np.zeros((freqs.size, *x.shape[1:])), 0
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if stop - start < nperseg:
            continue
        # blocks of welch with noverlap = nperseg // 2; the tail that does not fill a
        # block is dropped
        n = (stop - start - nperseg) // (nperseg // 2) + 1
        _, psd = welch(
            x[start:stop], fs=sample_rate, window="hann", nperseg=nperseg, axis=0
        )
        total += n * psd
        n_blocks += n
    if n_blocks == 0:  # no run as long as a block: no spectrum
        return freqs, np.full_like(total, np.nan)
    return freqs, total / n_blocks
