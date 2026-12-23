r"""
Transfer function: how much of the sky survives the pipeline.

The cleaning removes the atmosphere and, with it, the part of the sky that looks like it:
the sources as wide as the array. To measure how much, a known sky :math:`s` is added to
the raw TOD :math:`d` (:func:`add_sky`) and the pipeline :math:`\mathcal P` (cleaning,
calibration, patch and map) runs on both,

.. math::

    \Delta m = \mathcal P(d + P s) - \mathcal P(d),

with :math:`P` the pointing. The atmosphere, the noise and the real source are the same
in the two and cancel: :math:`\Delta m` is :math:`s` as the pipeline leaves it. This is
the method of Sayers et al. 2011 (arXiv:1010.1798, section 3.3), who keep the coefficients
of the common mode found on :math:`d`; here the pipeline runs as it is on both. From it:

* :func:`recovered_fraction`, one number for a source of a given shape
  (:func:`beta_model`, :func:`gaussian_model`);
* :func:`transfer_function`, the same at every angular scale, :math:`T(\ell)`, with skies
  of white noise (:func:`white_sky`).

Both hold for the scan, the detectors and the cleaning they are measured with. The real
data are needed because the common mode ``"corr"`` is built from them. It is not linear:
the sky must be faint compared with the atmosphere, for example ``1e-4`` K.
"""

from ._function import TransferFunction, recovered_fraction, transfer_function
from ._inject import add_sky
from ._skies import beta_model, gaussian_model, white_sky

__all__ = [
    "TransferFunction",
    "add_sky",
    "beta_model",
    "gaussian_model",
    "recovered_fraction",
    "transfer_function",
    "white_sky",
]
