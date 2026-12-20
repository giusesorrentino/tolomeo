from __future__ import annotations

from collections.abc import Callable
from typing import Any

import astropy.units as u
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from .._lib.units import _to_unit

__all__ = ["Bandpass"]


class Bandpass(BaseModel):
    r"""
    Passband of a detector: its efficiency at every frequency.

    The power that a detector receives from a source is

    .. math::

        P \propto \int \tau(\nu)\, A\Omega(\nu)\, I_\nu(\nu)\, d\nu,

    with :math:`\tau` the efficiency (``efficiency``), :math:`A\Omega \propto \nu^q`
    the throughput (:math:`q` is ``throughput_exponent``) and :math:`I_\nu` the
    brightness of the source. The averages over the band (:meth:`average`) weight a
    brightness :math:`I_\nu` with :math:`\tau\,\nu^{q}`, for an extended source, and a
    flux density :math:`S_\nu` with :math:`\tau\,\nu^{q + 2}`, for a compact one: with
    a diffraction-limited beam the fraction of the power of a point source that the
    detector collects grows as :math:`\nu^2` against an extended source. A single
    frequency is the limit of a very narrow band.

    Attributes
    ----------
    frequency : :class:`~numpy.ndarray` of float64
        Frequencies, in GHz, increasing. Shape ``(n,)``.
    efficiency : :class:`~numpy.ndarray` of float64
        Efficiency at each frequency, between 0 and 1. Shape ``(n,)``.
    throughput_exponent : float
        Exponent :math:`q` of the throughput, :math:`A\Omega \propto \nu^q`: ``-2``
        for a single-mode detector of a diffraction-limited telescope,
        :math:`A\Omega = \lambda^2` (the antenna theorem), as assumed for MISTRAL;
        ``0`` for a fixed etendue, or for an efficiency measured with the throughput
        already in it. Defaults to ``-2``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    frequency: NDArray[np.float64]
    efficiency: NDArray[np.float64]
    throughput_exponent: float = -2.0

    def model_post_init(self, context: Any, /) -> None:
        """
        Check the arrays: 1-D, of the same length and with at least two points, the
        frequencies positive and increasing, the efficiencies between 0 and 1 and not
        all zero. Raise ``ValueError`` otherwise.
        """
        if self.frequency.ndim != 1:
            raise ValueError(
                f"`frequency` must be 1-D, got shape {self.frequency.shape}."
            )
        if self.efficiency.shape != self.frequency.shape:
            raise ValueError(
                "`frequency` and `efficiency` must have the same shape, got "
                f"{self.frequency.shape} and {self.efficiency.shape}."
            )
        if len(self.frequency) < 2:
            raise ValueError(
                f"A passband needs at least two points, got {len(self.frequency)}."
            )
        if not all(np.diff(self.frequency) > 0):
            raise ValueError(
                "The frequencies must be increasing, each once: sort them "
                "(read_bandpass does)."
            )
        if not all(self.frequency > 0):
            raise ValueError(
                "The frequencies must be positive, in GHz: the first is "
                f"{self.frequency[0]:g}."
            )
        if np.allclose(self.efficiency, 0.0):
            raise ValueError(
                "The efficiency is zero everywhere: the band sees nothing."
            )
        if self.efficiency.max() > 1 or self.efficiency.min() < 0:
            raise ValueError(
                "The efficiency must be between 0 and 1, got values from "
                f"{self.efficiency.min():g} to {self.efficiency.max():g}."
            )

    @property
    def center(self) -> float:
        r"""
        Center of the band, in GHz: the mean frequency weighted by the efficiency,

        .. math::

            \nu_c = \frac{\int \nu\, \tau(\nu)\, d\nu}{\int \tau(\nu)\, d\nu}.

        It is the frequency of the band where one number is needed: the ``FREQ`` of a
        map, the ``frequency`` of a gain. For the band of MISTRAL it is 89.39 GHz.
        """
        return float(
            np.trapezoid(self.frequency * self.efficiency, self.frequency)
            / np.trapezoid(self.efficiency, self.frequency)
        )

    def average(
        self,
        spectrum: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        *,
        extended: bool = False,
    ) -> float:
        r"""
        Average of a spectrum over the band, as the detector sees it.

        .. math::

            \langle f \rangle = \frac{\int \tau\, \nu^{k} f(\nu)\, d\nu}
            {\int \tau\, \nu^{k}\, d\nu},
            \qquad k = q + 2 \ \text{(compact)}, \quad k = q \ \text{(extended)},

        with :math:`q` the ``throughput_exponent``. The integrals are on the points of
        ``frequency``, with the rule of the trapezoids
        (:func:`numpy.trapezoid`). ``spectrum`` is called only where the efficiency is
        not zero: elsewhere it does not count, so a model that does not hold there (a
        brightness temperature out of its range) is not called.

        Parameters
        ----------
        spectrum : callable
            The spectrum: it takes the frequencies in GHz, an array, and returns its
            values there, an array of the same shape. A flux density :math:`S_\nu` for
            a compact source, a brightness :math:`I_\nu` for an extended one, in any
            unit.
        extended : bool, optional
            Whether the source is extended, larger than the beam. Defaults to
            ``False``: compact.

        Returns
        -------
        float
            The average, in the unit of ``spectrum``.
        """
        k = self.throughput_exponent if extended else self.throughput_exponent + 2
        inside = self.efficiency > 0
        values = np.zeros_like(self.frequency)
        values[inside] = spectrum(self.frequency[inside])
        weights = self.efficiency * self.frequency**k
        return float(
            np.trapezoid(weights * values, self.frequency)
            / np.trapezoid(weights, self.frequency)
        )

    def color_correction(self, alpha: float, *, extended: bool = False) -> float:
        r"""
        Average over the band of a power law normalized at the center.

        .. math::

            C(\alpha) = \left\langle \left(\frac{\nu}{\nu_c}\right)^\alpha
            \right\rangle,

        with :math:`\nu_c` the :attr:`center` and the average of :meth:`average`. A
        source with a flux density (compact) or a brightness (extended)
        :math:`\propto \nu^\alpha` gives over the band :math:`C(\alpha)` times its
        value at the center: divide a value averaged over the band by :math:`C` to
        have the one at the center. :math:`C(0) = 1`.

        Parameters
        ----------
        alpha : float
            Spectral index of the flux density (compact) or of the brightness
            (extended).
        extended : bool, optional
            Whether the source is extended, as in :meth:`average`. Defaults to
            ``False``: compact.

        Returns
        -------
        float
            The color correction :math:`C(\alpha)`.
        """
        return self.average(lambda nu: (nu / self.center) ** alpha, extended=extended)

    def effective_frequency(self, alpha: float, *, extended: bool = False) -> float:
        r"""
        Frequency at which a power law takes its average over the band.

        For :math:`f(\nu) = (\nu / \nu_c)^\alpha`, with :math:`\nu_c` the
        :attr:`center`, it is the :math:`\nu_\mathrm{eff}` where
        :math:`f(\nu_\mathrm{eff}) = \langle f \rangle` (:meth:`average`):

        .. math::

            \nu_\mathrm{eff} = \nu_c \left\langle \left(\frac{\nu}{\nu_c}\right)^\alpha
            \right\rangle^{1 / \alpha}.

        A source with this spectrum measured over the band gives the same as at
        :math:`\nu_\mathrm{eff}` alone. For a planet, :math:`\alpha \simeq 2`
        (Rayleigh-Jeans at a constant temperature), it is 89.59 GHz for MISTRAL.

        Parameters
        ----------
        alpha : float
            Spectral index of the flux density (compact) or of the brightness
            (extended). Not zero.
        extended : bool, optional
            Whether the source is extended, as in :meth:`average`. Defaults to
            ``False``: compact.

        Returns
        -------
        float
            The effective frequency, in GHz.

        Raises
        ------
        ValueError
            If ``alpha`` is zero: a flat spectrum is the same at every frequency.
        """
        if np.isclose(alpha, 0.0):
            raise ValueError(
                "`alpha` cannot be zero: a flat spectrum is the same at every "
                "frequency, so every frequency is effective."
            )
        k = self.throughput_exponent if extended else self.throughput_exponent + 2
        weights = self.efficiency * self.frequency**k
        num = np.trapezoid(
            weights * (self.frequency / self.center) ** alpha, self.frequency
        )
        den = np.trapezoid(weights, self.frequency)
        return float(self.center * np.power(num / den, 1 / alpha))


def _as_frequency(frequency: float | str | u.Quantity | Bandpass) -> float:
    """
    A frequency in GHz: the center of a band, or the value converted to GHz.

    For the functions that take a frequency or a :class:`Bandpass` but need one number.
    A number is in GHz; a string (``"90 GHz"``) or a
    :class:`~astropy.units.Quantity` has its unit.
    """
    if isinstance(frequency, Bandpass):
        return frequency.center
    else:
        return _to_unit(frequency, u.GHz)
