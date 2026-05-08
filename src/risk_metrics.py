"""Risk metric implementations: VaR, CVaR, and semivariance."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


class RiskMetricError(Exception):
    """Raised when risk metric computation fails."""


def _to_1d_array(returns: Sequence[float] | pd.Series | np.ndarray) -> np.ndarray:
    values = np.asarray(returns, dtype=float).reshape(-1)
    clean_values = values[~np.isnan(values)]
    if clean_values.size == 0:
        raise RiskMetricError("Returns input is empty after removing NaN values.")
    return clean_values


def var_historical(
    returns: Sequence[float] | pd.Series | np.ndarray,
    *,
    confidence_level: float = 0.95,
) -> float:
    """Historical Value-at-Risk at the given confidence level."""
    if not 0 < confidence_level < 1:
        raise RiskMetricError("confidence_level must be in the open interval (0, 1).")

    r = _to_1d_array(returns)
    tail_quantile = np.quantile(r, 1 - confidence_level)
    return float(-tail_quantile)


def cvar_historical(
    returns: Sequence[float] | pd.Series | np.ndarray,
    *,
    confidence_level: float = 0.95,
) -> float:
    """Historical Conditional Value-at-Risk (Expected Shortfall)."""
    if not 0 < confidence_level < 1:
        raise RiskMetricError("confidence_level must be in the open interval (0, 1).")

    r = _to_1d_array(returns)
    cutoff = np.quantile(r, 1 - confidence_level)
    tail_losses = r[r <= cutoff]
    if tail_losses.size == 0:
        raise RiskMetricError("No tail losses found for the specified confidence level.")
    return float(-tail_losses.mean())


def semivariance(
    returns: Sequence[float] | pd.Series | np.ndarray,
    *,
    target_return: float = 0.0,
) -> float:
    """Downside semivariance relative to a target return."""
    r = _to_1d_array(returns)
    downside_diff = np.minimum(r - target_return, 0.0)
    return float(np.mean(np.square(downside_diff)))


def compute_risk_metrics(
    returns: Sequence[float] | pd.Series | np.ndarray,
    *,
    confidence_level: float = 0.95,
    target_return: float = 0.0,
) -> dict[str, float]:
    """Compute VaR, CVaR, and semivariance for a return series."""
    return {
        "VaR": var_historical(returns, confidence_level=confidence_level),
        "CVaR": cvar_historical(returns, confidence_level=confidence_level),
        "Semivariance": semivariance(returns, target_return=target_return),
    }
