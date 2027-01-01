from __future__ import annotations

from typing import Any, Literal, Self

import astropy.units as u
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from .._lib.units import _conversion_factor, _target_temperature_type
from .._typing import ErrorFrom, Solver, TemperatureType
from ..calibration._gain import AntennaGain, _resolve_frequency, _resolve_gain
from ..instrument import Bandpass
from ..map import MapGeometry

__all__ = [
    "DestriperInfo",
    "FillSeeds",
    "MapResult",
    "NoiseSims",
    "Observation",
    "SolverInfo",
]


class SolverInfo(BaseModel):
    """
    The solver that made a map, and how it ended: the ``"MAPMAKING"`` extension of its
    FITS file.

    Attributes
    ----------
    name : :class:`~tolomeo._typing.Solver`
        Solver that made the map: ``"cg"`` (conjugate gradient) or ``"minres"``;
        ``"binned"`` for a map that needs no solver, as the binned and the destriped
        one. The solver of the destriper is in :class:`DestriperInfo`.
    n_iter : int
        Iterations done by the solver; 0 for a binned map.
    residual : float
        Final relative residual of the solver, in the norm ``residual_norm`` of
        :func:`~tolomeo.mapmaking.gls_map`.
    converged : bool
        True if the solver reached ``tol``; False if it stopped before, at ``maxiter``
        or for numerical reasons. Defaults to ``True``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Solver | Literal["binned"]
    n_iter: int
    residual: float
    converged: bool = True


class DestriperInfo(BaseModel):
    """
    The destriper whose offsets and common modes were removed from a TOD, and how it
    ended: the ``DESTRIPE`` and ``DS...`` keywords of the ``"MAPMAKING"`` extension of the
    FITS file of its maps.

    Attributes
    ----------
    n_modes : int
        Number of common modes; 0 without them.
    n_iter : int
        Iterations done by its solver.
    residual : float
        Final relative residual of its solver.
    converged : bool
        True if its solver reached the tolerance.
    baseline_length : float, optional
        Length of a baseline, in seconds. Defaults to ``None``: one baseline per subscan.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_modes: int
    n_iter: int
    residual: float
    converged: bool
    baseline_length: float | None = None


class NoiseSims(BaseModel):
    """
    The simulations of the noise behind the ``error`` of a map: ``NSIMS``, ``NFAILED``,
    ``SIMSEED`` and ``ERRFROM`` in the ``"ERROR"`` extension of its FITS file.

    Attributes
    ----------
    n_sims : int
        Number of simulations: the relative error of the error map is
        ``1 / sqrt(2 * n_sims)``.
    n_failed : int
        How many of them did not converge: with more than 0 the error map can be
        wrong. Defaults to ``0``.
    seed : int, optional
        Seed of their random numbers: with the same data, settings and version of numpy
        it gives the same ``error`` again. Defaults to ``None``: not known, as in the
        FITS files written before it was saved.
    error_from : :class:`~tolomeo._typing.ErrorFrom`, optional
        Where their noise comes from, as in :func:`~tolomeo.mapmaking.gls_map`:
        ``"spectra"`` or ``"data"``, always the latter for
        :func:`~tolomeo.mapmaking.destriped_map`. Defaults to ``None``: not known, as
        ``seed``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_sims: int
    n_failed: int = 0
    seed: int | None = None
    error_from: ErrorFrom | None = None


class FillSeeds(BaseModel):
    """
    The seeds of the noise written in the data before the map: ``PATCHSD`` and
    ``FILLSD`` in the ``"MAPMAKING"`` extension of its FITS file.

    The one of the simulations of the error map is in :class:`NoiseSims`.

    Attributes
    ----------
    patch : tuple of int
        Those of :meth:`Scan.patch <tolomeo.scan.Scan.patch>`, one per patch. Defaults to
        an empty one: the scan was not patched, or the seed is not known.
    source : int, optional
        The one of ``source_fill``, the noise in place of the source in the spectra of
        :func:`~tolomeo.mapmaking.estimate_inverse_noise`. Defaults to ``None``: a map
        without a noise model, or the seed is not known.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    patch: tuple[int, ...] = ()
    source: int | None = None


class Observation(BaseModel):
    """
    What a map observed, when and at which elevation: keywords of the header of its FITS
    file.

    Attributes
    ----------
    source_name : str, optional
        Name of the observed source, ``scan.pointing.source_name``: the ``SOURCE``
        keyword of the FITS files without the direction of the scan.
        :func:`~tolomeo.io.write_map` writes it as ``OBJECT``. None if it is not
        known. Defaults to ``None``.
    mjd : float, optional
        Modified Julian date of the first sample of the TOD the map was made from:
        the date of the observation, for example for the ephemeris of a planet.
        :func:`~tolomeo.io.write_map` writes it as ``MJD-OBS`` and ``DATE-OBS``.
        None if it is not known. Defaults to ``None``.
    mean_elevation : float, optional
        Mean elevation of the boresight over the samples that enter the map, in
        degrees: the elevation of the observation, for example for a gain that
        depends on it. :func:`~tolomeo.io.write_map` writes it as ``MEANEL``. None if
        it is not known. Defaults to ``None``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_name: str | None = None
    mjd: float | None = None
    mean_elevation: float | None = None


class MapResult(BaseModel):
    r"""
    A map: the output of :func:`~tolomeo.mapmaking.gls_map` and of
    :func:`~tolomeo.mapmaking.binned_map`.

    The images are arrays of the same shape, one per extension of the FITS file; then come
    what their values are, and where they come from.

    Attributes
    ----------
    image : :class:`~numpy.ndarray` of float64
        The map, in the units of the TOD. Pixel ``(iy, ix)`` is the element
        ``image[iy, ix]``; the flat kernel pixel is ``iy * nx + ix``. Pixels with
        ``hits == 0`` are NaN. Shape ``(ny, nx)``.
    hits : :class:`~numpy.ndarray` of int64
        Number of valid samples that fell in every pixel. Shape ``(ny, nx)``.
    weights : :class:`~numpy.ndarray` of float64, optional
        Noise weight of every pixel, :math:`A_{pp} = \sum_j \ell_j N_{pj}`: the sum,
        over the samples used in the pixel, of the zero-lag weight :math:`\ell_j` of
        their detector (``lag_zero``), with :math:`N_{pj}` the samples of detector
        :math:`j` in pixel :math:`p`. Up to a constant factor it is the diagonal of
        :math:`A = P^T N^{-1} P`, the preconditioner of the solver. For white noise it
        is :math:`f_s/4` times the inverse of the variance of the pixel (see
        :class:`~tolomeo.mapmaking.InverseNoise`); for correlated noise the variance
        is :math:`(A^{-1})_{pp}`, which :math:`1/A_{pp}` only approximates. 0 where
        ``hits == 0``. None if it was not computed. Shape ``(ny, nx)``.
    error : :class:`~numpy.ndarray` of float64, optional
        Error of every pixel (1 sigma), in the units of ``image``, from the noise
        simulations of :func:`~tolomeo.mapmaking.gls_map` (``error_sims``): an estimate
        of :math:`\sqrt{(A^{-1})_{pp}}`, with the correlations of the noise in time. With
        the noise of the data (``error_from="data"``, and always for
        :func:`~tolomeo.mapmaking.destriped_map`) also with those between the detectors,
        and it is NaN where fewer than two subscans see the pixel.
        :func:`~tolomeo.calibration.antenna_gain` uses it, when there is one, in place
        of ``weights``. NaN where ``hits == 0``. For a binned map it is the standard
        deviation of the samples over ``sqrt(hits)``, right only for white noise, and it
        is NaN also where ``hits == 1``. Defaults to ``None``: not computed. Shape
        ``(ny, nx)``.
    geometry : :class:`~tolomeo.map.MapGeometry`
        Geometry the map was made with: the FITS writer needs it for the WCS.
    unit : str, optional
        Unit of ``image``, as a FITS unit string (``"K"`` for a calibrated scan). None
        means not known: the raw units of the instrument.
    temperature_type : {"antenna", "brightness", "cmb"} or None, optional
        Temperature scale of ``image`` when ``unit`` is a temperature: ``"antenna"``,
        :math:`T_A^*` (from :func:`~tolomeo.calibration.antenna_temperature`);
        ``"brightness"``, the Rayleigh-Jeans brightness temperature of a source that
        fills the beam; ``"cmb"``, the thermodynamic temperature of the CMB. None
        when ``unit`` is not a temperature. The one of the TOD the map was made from;
        :func:`~tolomeo.io.write_map` writes it as ``TEMPTYPE``. Defaults to ``None``.
    frequency : float or :class:`~tolomeo.instrument.Bandpass`, optional
        Frequency of the observation, in GHz, or the band: the one of the TOD the map
        was made from, or of the gain of a conversion (see :meth:`to`). The
        brightness temperature needs it. :func:`~tolomeo.io.write_map` writes it as
        ``FREQ`` (the centre of a band) and a band also as the table ``BANDPASS``.
        Defaults to ``None``: not known.
    gain : :class:`~tolomeo.calibration.AntennaGain`, optional
        Antenna gain of the last conversion between a temperature and ``Jy/beam``, by
        :meth:`to`. Written by :func:`~tolomeo.io.write_map` as ``GAIN``. Defaults to
        ``None``: no such conversion.
    solver : SolverInfo
        The solver that made the map, and how it ended.
    noise_sims : NoiseSims, optional
        The simulations of the noise ``error`` comes from. Defaults to ``None``: no
        ``error``, or one that does not come from simulations (a binned map).
    fill_seeds : FillSeeds
        The seeds of the noise that fills the holes of the TOD and the source in the
        spectra. Defaults to an empty one.
    destriper : DestriperInfo, optional
        The destriper whose offsets were removed from the TOD before the map. Defaults to
        ``None``: none.
    observation : Observation
        What was observed, when and at which elevation. Defaults to an empty one: not
        known.
    """

    # numpy arrays are not pydantic types: they are only checked with isinstance
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    # the images, all of shape (ny, nx)
    image: NDArray[np.float64]
    hits: NDArray[np.int64]
    weights: NDArray[np.float64] | None = None
    error: NDArray[np.float64] | None = None

    # what the values are
    geometry: MapGeometry
    unit: str | None = None
    temperature_type: TemperatureType | None = None
    frequency: float | Bandpass | None = None  # in GHz
    gain: AntennaGain | None = None

    # where they come from
    solver: SolverInfo
    noise_sims: NoiseSims | None = None
    fill_seeds: FillSeeds = FillSeeds()
    destriper: DestriperInfo | None = None
    observation: Observation = Observation()

    def model_post_init(self, context: Any, /) -> None:
        """Raise ``ValueError`` if one of the maps does not have the shape ``(ny, nx)``."""
        # all the maps must be 2D, with the shape of the geometry
        shape = (self.geometry.ny, self.geometry.nx)
        for name in ("image", "hits", "weights", "error"):
            array = getattr(self, name)
            if array is None:  # only `weights` and `error` can be missing
                continue
            if array.shape != shape:
                raise ValueError(
                    f"`{name}` must have shape (ny, nx) = {shape}, got {array.shape}."
                )

    def to(
        self,
        unit: str | u.UnitBase,
        *,
        gain: float | str | u.Quantity | AntennaGain | None = None,
        temperature_type: TemperatureType | None = None,
    ) -> Self:
        r"""
        The same map in another unit.

        ``image`` and ``error`` are multiplied by the conversion factor :math:`c` and
        ``weights``, an inverse variance, is divided by :math:`c^2`; ``gain`` keeps the gain of
        the conversion and ``temperature_type`` the new temperature scale; the
        other fields do not change. Between a temperature and a flux density, or
        between two temperature scales or two areas of a flux density (``Jy/beam``,
        ``Jy/sr``, ``Jy/pixel``), the conversion uses the antenna ``gain`` and the
        solid angle of its beam (see Notes); within one scale, or one area, only the
        prefix changes, without the gain.

        Parameters
        ----------
        unit : str or :class:`~astropy.units.UnitBase`
            The new unit, for example ``"mK"``, ``"uK"``, ``"mJy/beam"``,
            ``"MJy/sr"`` or ``"Jy/pixel"``. A string is read as a FITS unit string.
        gain : float, str, Quantity or AntennaGain, optional
            Antenna gain, :math:`T_A / S`, required when converting between a
            temperature and a flux density per beam. A number is in ``K/Jy``, a
            string or a :class:`~astropy.units.Quantity` is converted to ``K/Jy``. An
            :class:`~tolomeo.calibration.AntennaGain` (of
            :func:`~tolomeo.calibration.antenna_gain`, of a gain file or the ``gain``
            of other data) is used as it is, with its errors, its beam and its
            calibrator. The copy stores it in ``gain``. Defaults to ``None``: the gain
            already in ``gain``, if any.
        temperature_type : {"antenna", "brightness", "cmb"} or None, optional
            Temperature scale of the new unit, only when it is a temperature, in any
            case (``"CMB"`` is ``"cmb"``). None keeps the scale of the map, or gives
            ``"antenna"`` from a flux density.
            Defaults to ``None``.

        Returns
        -------
        :class:`~tolomeo.mapmaking.MapResult`
            A copy with the new ``image``, ``weights``, ``error``, ``unit``, ``gain``
            and ``temperature_type``; the unit is in the FITS syntax (``"Jy beam-1"``
            for ``"Jy/beam"``). The other arrays are shared with this map, not
            copied.

        Raises
        ------
        ValueError
            If the unit of this map is not known (None), if ``unit`` is not a FITS
            unit, if the two units cannot be converted into each other, if
            ``temperature_type`` is given for a unit that is not a temperature, if
            the conversion goes through ``Jy/beam`` without a positive ``gain`` (and,
            for the brightness temperature, without its ``beam`` or a
            ``frequency``).

        Warns
        -----
        RuntimeWarning
            If this map already has a ``gain`` and ``gain`` has another value: it
            goes back to :math:`T_A^*` with the first and on with the second (see
            Notes and :func:`~tolomeo.calibration._gain._resolve_gain`). If the map
            and the gain have different frequencies: the map keeps its own.

        Notes
        -----
        A map calibrated on the skydips is on the :math:`T_A^*` scale (see
        :func:`~tolomeo.calibration.antenna_temperature`). The flux density per beam is

        .. math::

            S_\nu = \frac{T_A^*}{G},

        where :math:`G` is the antenna gain in ``K/Jy``, measured on a flux
        calibrator of known flux density (for example a planet or a quasar).
        Equivalently, :math:`G = \eta_A A_\mathrm{geom} / (2 k_B F_\mathrm{eff})`,
        with :math:`\eta_A` the aperture efficiency, :math:`A_\mathrm{geom}` the
        geometric area of the dish and :math:`F_\mathrm{eff}` the forward efficiency
        (without it on the :math:`T_A` scale); it already accounts for the beam size and
        the efficiencies of the telescope. The brightness temperature of a source
        that fills the beam is, in the Rayleigh-Jeans limit,

        .. math::

            T_b = \frac{c^2}{2 k \nu^2\,\Omega_B}\,S_\nu,

        with :math:`\nu` the ``frequency`` of the map (or of the gain, when the map
        has none: the copy keeps it) and :math:`\Omega_B` the solid angle of the beam
        the gain was measured with (``gain.beam.area``); a map in
        :math:`T_A^*` becomes one in :math:`T_b` through :math:`S_\nu`
        (see :func:`~tolomeo._lib.units._conversion_factor`). A surface brightness is
        :math:`I_\nu = S_\nu / \Omega_B`, and a flux density per pixel
        :math:`S_\nu\,\Omega_\mathrm{pix} / \Omega_B`, with
        :math:`\Omega_\mathrm{pix}` the area of a pixel of the map: its sum over a
        source is the flux density of the source.

        For a smoothed map, ``gain`` is the effective gain at the smoothed
        resolution, :math:`G\,\Omega_0 / \Omega_1`, with :math:`\Omega_0` and
        :math:`\Omega_1` the solid angles of the beam before and after the smoothing:
        the smoothing keeps the flux and spreads it over the larger beam. Such a map
        still stores the gain at its original resolution, so the effective gain is a
        new gain: the conversion warns, and goes back to :math:`T_A^*` with the stored
        gain and on with the effective one. That is right also for a map already in
        ``Jy/beam``, which becomes :math:`D\,\Omega_1 / \Omega_0`. A map in ``K``
        can drop the stored gain first, with ``model_copy(update={"gain": None})``,
        to convert without the warning; a map in ``Jy/beam`` cannot, as it needs the
        stored gain to go back.
        """
        before, after = _resolve_gain(current=self.gain, gain=gain)
        frequency = _resolve_frequency(self.frequency, after)
        target_type = _target_temperature_type(
            unit, temperature_type, self.temperature_type
        )
        factor, unit = _conversion_factor(
            self.unit,
            unit,
            gain=before,
            target_gain=after,
            temperature_type=self.temperature_type,
            target_type=target_type,
            frequency=frequency,
            pixel_area=self.geometry.pixel_size**2,
        )

        # new arrays: the copy shares with this map the fields that are not updated
        weights = None if self.weights is None else self.weights / factor**2
        error = None if self.error is None else factor * self.error
        return self.model_copy(
            update={
                "image": factor * self.image,
                "weights": weights,
                "error": error,
                "unit": unit,
                "gain": after,
                "frequency": frequency,
                "temperature_type": target_type,
            }
        )
