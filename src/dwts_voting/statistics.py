"""Shared resampling utilities."""

from __future__ import annotations

import numpy as np


def season_bootstrap_ci(
    values: np.ndarray, n_bootstrap: int, rng: np.random.Generator
) -> tuple[float, float]:
    """Bootstrap a mean with season blocks and return a 95% interval."""
    if len(values) < 2:
        return (float(values.mean()) if len(values) else np.nan,) * 2
    means = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        take = rng.integers(0, len(values), size=len(values))
        means[b] = values[take].mean()
    return tuple(float(v) for v in np.quantile(means, [0.025, 0.975]))
