"""Shared parametric-bootstrap plumbing for diagnostics and uncertainty.

Both stages simulate from the fitted Gumbel, refit with the *same* estimator
that produced the original fit, and account explicitly for failed replicates.
Randomness is always driven by an explicit integer ``random_state``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from hydro_freq import distributions
from hydro_freq.estimation import Fit, estimator_for_fit

MIN_SUCCESS_RATE = 0.9


@dataclass(frozen=True)
class BootstrapRefits:
    """Successful ``(replicate_sample, refit)`` pairs plus failure count."""

    replicates: list[tuple[np.ndarray, Fit]]
    n_failed: int

    @property
    def fits(self) -> list[Fit]:
        return [fit for _, fit in self.replicates]


def validate_bootstrap_settings(n_bootstrap: int, random_state: int) -> None:
    """Validate explicit replicate count and seed."""
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int):
        raise TypeError("n_bootstrap must be an integer.")
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100.")
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise TypeError("random_state must be an explicit integer seed.")


def bootstrap_refits(
    fit: Fit,
    n_bootstrap: int,
    random_state: int,
) -> BootstrapRefits:
    """Simulate replicates from ``fit`` and refit using ``fit.method``.

    A failed replicate is one whose estimator raises or yields
    non-finite/non-positive parameters; it is counted, never silently replaced
    by an estimate from another distribution or estimator.
    """
    validate_bootstrap_settings(n_bootstrap, random_state)
    estimator = estimator_for_fit(fit)
    rng = np.random.default_rng(random_state)
    replicates: list[tuple[np.ndarray, Fit]] = []
    failed = 0

    for _ in range(n_bootstrap):
        sample = distributions.rvs(rng, fit, fit.sample_size)
        try:
            candidate = estimator(sample)
        except (ValueError, RuntimeError, FloatingPointError):
            failed += 1
            continue
        if not (np.isfinite(candidate.loc) and np.isfinite(candidate.scale)):
            failed += 1
            continue
        if candidate.scale <= 0:
            failed += 1
            continue
        replicates.append((sample, candidate))

    return BootstrapRefits(replicates=replicates, n_failed=failed)


def ensure_enough_successes(
    successes: Sequence[object], n_bootstrap: int, *, context: str
) -> None:
    """Raise clearly when too few bootstrap fits succeeded."""
    minimum = int(np.ceil(MIN_SUCCESS_RATE * n_bootstrap))
    if len(successes) < minimum:
        raise RuntimeError(
            f"{context}: only {len(successes)} of {n_bootstrap} bootstrap fits "
            f"succeeded; at least {minimum} ({MIN_SUCCESS_RATE:.0%}) are required."
        )
