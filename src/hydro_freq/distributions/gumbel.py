"""Pure Gumbel maximum-value (EV1) distribution functions.

These functions follow :mod:`scipy.stats.gumbel_r` conventions:

* CDF: ``F(x) = exp(-exp(-(x - loc) / scale))``
* Quantile: ``x(q) = loc - scale * ln(-ln(q))`` for ``0 < q < 1``.

``loc`` is the location parameter (HYFRAN may call it ``u``) and ``scale`` is
the strictly positive scale parameter (HYFRAN may call it ``alpha``).  No
fitting, file I/O, or statistical estimation happens here.

The formulas live in :mod:`hydro_freq.distributions.base` so that GEV can use
the same ``xi = 0`` implementation without importing this module.
"""

from __future__ import annotations

from .base import gumbel_cdf as cdf
from .base import gumbel_isf as isf
from .base import gumbel_ppf as ppf
from .base import gumbel_sf as sf
from .base import validate_parameters, validate_probabilities

# Validators are re-exported for compatibility with earlier import paths.
__all__ = [
    "cdf", "sf", "ppf", "isf",
    "validate_parameters", "validate_probabilities",
]
