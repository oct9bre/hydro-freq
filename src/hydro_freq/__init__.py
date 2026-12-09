"""Hydro-Freq: Gumbel (EV1) flood-frequency analysis for annual maximum series.

Version 1 supports the Gumbel maximum-value distribution only.  Parameters are
named ``loc`` and ``scale`` (``scipy.stats.gumbel_r`` conventions); HYFRAN may
label the same quantities ``u`` and ``alpha``.
"""

from .data import AMSData, load_ams_csv, validate_ams

__all__ = ["AMSData", "load_ams_csv", "validate_ams"]
