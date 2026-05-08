"""Backtesting utilities for VaR model evaluation."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
import pandas as pd


class BacktestError(Exception):
    """Raised when backtesting inputs are invalid."""


def _clean_returns(returns: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(returns, dtype=float).reshape(-1)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise BacktestError("Returns input is empty.")
    return arr


def var_violations(
    returns: Sequence[float] | np.ndarray | pd.Series,
    *,
    var_level: float,
) -> tuple[int, float]:
    """Count VaR violations where realized return falls below -VaR."""
    r = _clean_returns(returns)
    if var_level < 0:
        raise BacktestError("var_level must be non-negative.")
    hits = int(np.sum(r < -var_level))
    rate = float(hits / r.size)
    return hits, rate


def kupiec_pof_test(
    returns: Sequence[float] | np.ndarray | pd.Series,
    *,
    var_level: float,
    confidence_level: float,
) -> dict[str, float]:
    """Kupiec proportion-of-failures test for VaR exception frequency."""
    if not 0 < confidence_level < 1:
        raise BacktestError("confidence_level must be in (0, 1).")

    r = _clean_returns(returns)
    n = r.size
    x, obs_rate = var_violations(r, var_level=var_level)
    p = 1.0 - confidence_level

    if x == 0 or x == n:
        lr_pof = 0.0
    else:
        term1 = (n - x) * math.log((1 - p) / (1 - obs_rate))
        term2 = x * math.log(p / obs_rate)
        lr_pof = -2.0 * (term1 + term2)

    return {
        "exceptions": float(x),
        "observations": float(n),
        "expected_exception_rate": p,
        "observed_exception_rate": obs_rate,
        "lr_pof": float(lr_pof),
    }
