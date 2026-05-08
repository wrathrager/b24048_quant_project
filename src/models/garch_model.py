"""GARCH-style volatility model utilities for risk forecasting."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.risk_metrics import cvar_historical, semivariance, var_historical


class GarchModelError(Exception):
    """Raised when GARCH modeling fails."""


def _clean_returns(returns: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(returns, dtype=float).reshape(-1)
    arr = arr[~np.isnan(arr)]
    if arr.size < 20:
        raise GarchModelError("At least 20 return observations are required for GARCH.")
    return arr


def estimate_garch_variance_path(
    returns: Sequence[float] | np.ndarray | pd.Series,
    *,
    omega: float | None = None,
    alpha: float = 0.08,
    beta: float = 0.90,
) -> np.ndarray:
    """Estimate conditional variance path with a GARCH(1,1)-style recursion."""
    r = _clean_returns(returns)
    if alpha < 0 or beta < 0 or alpha + beta >= 1:
        raise GarchModelError("Require alpha >= 0, beta >= 0, and alpha + beta < 1.")

    centered = r - np.mean(r)
    unconditional_var = np.var(centered, ddof=1)
    if unconditional_var <= 0:
        raise GarchModelError("Non-positive unconditional variance; invalid returns input.")

    if omega is None:
        omega = unconditional_var * (1 - alpha - beta)
    if omega <= 0:
        raise GarchModelError("omega must be positive.")

    sigma2 = np.empty_like(centered)
    sigma2[0] = unconditional_var

    for t in range(1, centered.size):
        sigma2[t] = omega + alpha * centered[t - 1] ** 2 + beta * sigma2[t - 1]

    return sigma2


def simulate_garch_returns(
    returns: Sequence[float] | np.ndarray | pd.Series,
    *,
    n_sims: int = 10_000,
    random_state: int = 42,
    omega: float | None = None,
    alpha: float = 0.08,
    beta: float = 0.90,
) -> np.ndarray:
    """Simulate one-step-ahead returns from the latest conditional GARCH variance."""
    r = _clean_returns(returns)
    sigma2 = estimate_garch_variance_path(r, omega=omega, alpha=alpha, beta=beta)
    sigma_next = float(np.sqrt(sigma2[-1]))
    mean_next = float(np.mean(r))
    rng = np.random.default_rng(random_state)
    return mean_next + sigma_next * rng.standard_normal(size=n_sims)


def estimate_garch_risk(
    returns: Sequence[float] | np.ndarray | pd.Series,
    *,
    confidence_level: float = 0.95,
    target_return: float = 0.0,
    n_sims: int = 10_000,
    random_state: int = 42,
    omega: float | None = None,
    alpha: float = 0.08,
    beta: float = 0.90,
) -> dict[str, float]:
    """Estimate risk metrics from simulated GARCH one-step returns."""
    sims = simulate_garch_returns(
        returns,
        n_sims=n_sims,
        random_state=random_state,
        omega=omega,
        alpha=alpha,
        beta=beta,
    )
    return {
        "VaR": var_historical(sims, confidence_level=confidence_level),
        "CVaR": cvar_historical(sims, confidence_level=confidence_level),
        "Semivariance": semivariance(sims, target_return=target_return),
    }
