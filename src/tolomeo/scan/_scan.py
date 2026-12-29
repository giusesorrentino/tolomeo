from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Literal

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, field_validator

from .._lib.parallel import _resolve_workers
from .._lib.seeds import _resolve_seed
from .._lib.units import _ARCMIN_PER_RAD, _SECONDS_PER_DAY, Arcsec
from .._typing import EphemeridesType, SolarSystemBody, TemperatureType
from ..calibration._gain import AntennaGain
from ..coordinates import Pointing
from ..coordinates._ephemeris import body_ephemeris
from ..coordinates._transforms import radec2xy, xy2radec
from ._patch import _patch_scan
from ._tod import TimeOrderedData

__all__ = ["Scan", "ScanSpec"]


class ScanSpec(BaseModel):
    """
    Where a scan is on disk, and a pointing correction to apply when reading it.

    Attributes
    ----------
    path : str or :class:`~pathlib.Path`
        Directory with the FITS subscans; turned into an absolute ``Path``.
    ra_offset, dec_offset : float
        Correction added to the boresight RA and Dec (see
        :func:`tolomeo.coordinates._transforms.shift_boresight`). A number is in arcsec;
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
    tod : :class:`~tolomeo.scan.TimeOrderedData`
        Signal ``(n_samples, n_det)``, time, flags and subscan boundaries.
    pointing : :class:`~tolomeo.coordinates.Pointing`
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
    pointing: Pointing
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
        :class:`~tolomeo.scan.Scan`
            A new scan; ``offsets`` and ``channel_ids`` are shared, not copied.
        """
        return self.model_copy(
            update={
                "tod": self.tod.select(mask),
                "pointing": self.pointing.select(mask),
            }
        )

    @property
    def source(self) -> tuple[float, float]:
        """
        Position ``(ra, dec)`` of the source, in radians, from the FITS headers.

        :func:`~tolomeo.io.read_scan` reads it from the header of every subscan
        (:attr:`~tolomeo.coordinates.Pointing.source_ra` and ``source_dec``). It is
        the same at every sample for a fixed source; a planet moves, and the
        position is the one of the sample in the middle of the scan.

        Raises
        ------
        ValueError
            If the coordinates have no position of the source (a scan built by
            hand): then give the center explicitly.
        """
        ra, dec = self.pointing.source_ra, self.pointing.source_dec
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

            ra = self.pointing.ra[start:stop]
            dec = self.pointing.dec[start:stop]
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
        gain: float | str | u.Quantity | AntennaGain | None = None,
        temperature_type: TemperatureType | None = None,
    ) -> Scan:
        r"""
        The same scan with its TOD in another unit.

        :meth:`TimeOrderedData.to <tolomeo.scan.TimeOrderedData.to>` on ``tod``, with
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
        gain : float, str, Quantity or AntennaGain, optional
            Antenna gain, :math:`T_A / S`, required when converting between a
            temperature and a flux density per beam, as in
            :meth:`TimeOrderedData.to <tolomeo.scan.TimeOrderedData.to>`; the copy
            stores it in ``tod.gain``. Defaults to ``None``: the gain already in
            ``tod.gain``, if any.
        temperature_type : {"antenna", "brightness", "cmb"} or None, optional
            Temperature scale of the new unit, as in
            :meth:`TimeOrderedData.to <tolomeo.scan.TimeOrderedData.to>`. Defaults to
            ``None``: the scale of ``tod``.

        Returns
        -------
        :class:`~tolomeo.scan.Scan`
            A copy with the converted TOD.

        Raises
        ------
        ValueError
            As :meth:`TimeOrderedData.to <tolomeo.scan.TimeOrderedData.to>`.

        Warns
        -----
        RuntimeWarning
            As :meth:`TimeOrderedData.to <tolomeo.scan.TimeOrderedData.to>`.
        """
        tod = self.tod.to(unit, gain=gain, temperature_type=temperature_type)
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
        <tolomeo.scan.TimeOrderedData.spectrum_flags>`). The inserted samples have no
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
            Defaults to ``0``; None draws a new one at every call. The one used is added
            to ``tod.patch_seeds``.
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
        :class:`~tolomeo.scan.Scan`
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
        seed = _resolve_seed(seed)
        rngs = np.random.default_rng(seed).spawn(self.tod.n_det)

        patched = _patch_scan(
            self, mode, where, side, rngs, background, empty_spectrum, workers
        )
        if patched.tod is self.tod:  # no hole to fill: the seed was not used
            return patched
        seeds = (*self.tod.patch_seeds, seed)
        tod = patched.tod.model_copy(update={"patch_seeds": seeds})
        return patched.model_copy(update={"tod": tod})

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
        :class:`~tolomeo.scan.Scan`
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

        # the body at every sample and, appended, at the middle of the scan in time:
        # the reference, with one call of the ephemeris
        start, stop = np.nanmin(self.tod.time), np.nanmax(self.tod.time)
        track = body_ephemeris(
            body,
            np.append(self.tod.time, 0.5 * (start + stop)),
            location=location,
            ephemeris=ephemeris,
        )
        ra_body, dec_body = track.ra[:-1], track.dec[:-1]
        ra_ref, dec_ref = track.ra[-1], track.dec[-1]

        # boresight position relative to the instantaneous body position.
        x, y = radec2xy(
            self.pointing.ra,
            self.pointing.dec,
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

        new_pointing = self.pointing.model_copy(
            update={
                "ra": ra_comoving,
                "dec": dec_comoving,
                "source_ra": source_ra,
                "source_dec": source_dec,
            }
        )

        return self.model_copy(update={"pointing": new_pointing})
