"""Simple GAN-inspired synthetic tail sampler for risk experiments.

This module intentionally uses a lightweight approximation instead of a deep GAN
to stay within project constraints while still stress-testing tail behavior.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.risk_metrics import cvar_historical, semivariance, var_historical


class GanModelError(Exception):
    """Raised when synthetic GAN-style sampling fails."""


def _clean_returns(returns: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(returns, dtype=float).reshape(-1)
    arr = arr[~np.isnan(arr)]
    if arr.size < 20:
        raise GanModelError("At least 20 observations are required.")
    return arr


def simulate_gan_like_returns(
    returns: Sequence[float] | np.ndarray | pd.Series,
    *,
    n_sims: int = 10_000,
    tail_focus_quantile: float = 0.10,
    tail_oversample_weight: float = 3.0,
    noise_scale: float = 0.15,
    random_state: int = 42,
) -> np.ndarray:
    """Generate synthetic returns with explicit emphasis on downside tails."""
    r = _clean_returns(returns)
    if not 0 < tail_focus_quantile < 0.5:
        raise GanModelError("tail_focus_quantile must be in (0, 0.5).")
    if tail_oversample_weight <= 0:
        raise GanModelError("tail_oversample_weight must be positive.")
    if noise_scale < 0:
        raise GanModelError("noise_scale must be non-negative.")

    tail_cutoff = np.quantile(r, tail_focus_quantile)
    tail_mask = r <= tail_cutoff

    weights = np.ones_like(r, dtype=float)
    weights[tail_mask] = tail_oversample_weight
    weights = weights / weights.sum()

    rng = np.random.default_rng(random_state)
    base = rng.choice(r, size=n_sims, p=weights, replace=True)
    jitter = rng.normal(loc=0.0, scale=np.std(r, ddof=1) * noise_scale, size=n_sims)
    return base + jitter


def estimate_gan_risk(
    returns: Sequence[float] | np.ndarray | pd.Series,
    *,
    confidence_level: float = 0.95,
    target_return: float = 0.0,
    n_sims: int = 10_000,
    tail_focus_quantile: float = 0.10,
    tail_oversample_weight: float = 3.0,
    noise_scale: float = 0.15,
    random_state: int = 42,
) -> dict[str, float]:
    """Estimate risk metrics using GAN-inspired synthetic return generation."""
    sims = simulate_gan_like_returns(
        returns,
        n_sims=n_sims,
        tail_focus_quantile=tail_focus_quantile,
        tail_oversample_weight=tail_oversample_weight,
        noise_scale=noise_scale,
        random_state=random_state,
    )
    return {
        "VaR": var_historical(sims, confidence_level=confidence_level),
        "CVaR": cvar_historical(sims, confidence_level=confidence_level),
        "Semivariance": semivariance(sims, target_return=target_return),
    }
