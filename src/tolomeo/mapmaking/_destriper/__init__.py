r"""
Destriping map maker: the correlated noise as offsets constant over baselines, one per
detector, and a common mode of all the detectors, found together with the map.

The method of Madam (Keihänen et al. 2010, A&A 510, A57). The TOD is
:math:`y = P m + F a + n`: :math:`P` the pointing, :math:`m` the map, :math:`F a` the
correlated noise and :math:`n` white noise of covariance :math:`C_n`. For the sample
:math:`t` of detector :math:`j`, in the baseline :math:`k`,

.. math::

    y_{tj} = m_{p(t, j)} + a_{kj} + c_t + n_{tj},

with :math:`a_{kj}` the offset of the baseline and :math:`c_t` the common mode, one
unknown per sample and the same for every detector: the atmosphere, which changes
faster than the baselines. The common mode in the model, with one offset per subscan,
is the default of the destriper of G. de Gasperis for MISTRAL (2026). It is optional
here; without it :math:`F` holds the offsets only. The unknowns :math:`a`, offsets and
common mode, solve (eq. 7 of Keihänen et al., without the noise prior)

.. math::

    F^T C_n^{-1} Z F\,a = F^T C_n^{-1} Z\,y, \qquad
    Z = I - P\,(P^T C_n^{-1} P)^{-1} P^T C_n^{-1},

where :math:`Z` removes from a TOD its binned map read back along the pointing; the
map is the binned map of the TOD without them (their eq. 10),
:math:`m = (P^T C_n^{-1} P)^{-1} P^T C_n^{-1} (y - F a)`.

Whatever is in the model comes back: with :math:`y \to y - F b` the solution is
:math:`a - b` and the map does not change. What is not in it (a common mode removed
before with one gain per detector, a slope per subscan) is lost for the map: the TOD
goes to the destriper calibrated and not cleaned.
"""

from ._baselines import Baselines, remove_baselines
from ._destripe import destripe
from ._map import destriped_map

__all__ = ["Baselines", "destripe", "destriped_map", "remove_baselines"]
