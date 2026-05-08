"""Historical simulation model for market risk estimation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.risk_metrics import compute_risk_metrics


class HistoricalSimulationError(Exception):
    """Raised when historical simulation cannot be computed."""


def _clean_returns(returns: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(returns, dtype=float).reshape(-1)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise HistoricalSimulationError("Empty returns series after removing NaN values.")
    return arr


def estimate_hs_risk(
    returns: Sequence[float] | np.ndarray | pd.Series,
    *,
    confidence_level: float = 0.95,
    target_return: float = 0.0,
) -> dict[str, float]:
    """Estimate VaR/CVaR/Semivariance directly from empirical returns."""
    r = _clean_returns(returns)
    return compute_risk_metrics(
        r,
        confidence_level=confidence_level,
        target_return=target_return,
    )
