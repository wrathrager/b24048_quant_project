"""Student-t simulation utilities for heavy-tail risk experiments."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.risk_metrics import cvar_historical, semivariance, var_historical

try:
    from scipy import stats
except Exception:  # pragma: no cover - optional dependency
    stats = None


class StudentTSimulationError(Exception):
    """Raised when Student-t simulation fails."""


def _clean_returns(returns: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(returns, dtype=float).reshape(-1)
    arr = arr[~np.isnan(arr)]
    if arr.size < 20:
        raise StudentTSimulationError("At least 20 observations are needed.")
    return arr


def fit_student_t(returns: Sequence[float] | np.ndarray | pd.Series) -> tuple[float, float, float]:
    """Fit Student-t parameters (df, loc, scale) to returns."""
    r = _clean_returns(returns)
    if stats is None:
        loc = float(np.mean(r))
        scale = float(np.std(r, ddof=1))
        df = 6.0
        return df, loc, scale

    try:
        df, loc, scale = stats.t.fit(r)
    except Exception:
        loc = float(np.mean(r))
        scale = float(np.std(r, ddof=1))
        df = 6.0

    # Bound parameters for numerical stability on highly irregular datasets.
    df = float(np.clip(df, 2.1, 30.0))
    loc = float(loc)
    scale = float(max(scale, 1e-6))
    return df, loc, scale


def simulate_student_t_returns(
    returns: Sequence[float] | np.ndarray | pd.Series,
    *,
    n_sims: int = 10_000,
    random_state: int = 42,
) -> np.ndarray:
    """Generate synthetic returns from fitted Student-t distribution."""
    df, loc, scale = fit_student_t(returns)
    rng = np.random.default_rng(random_state)
    if stats is None:
        return loc + scale * rng.standard_t(df, size=n_sims)
    return stats.t.rvs(df, loc=loc, scale=scale, size=n_sims, random_state=rng)


def estimate_student_t_risk(
    returns: Sequence[float] | np.ndarray | pd.Series,
    *,
    confidence_level: float = 0.95,
    target_return: float = 0.0,
    n_sims: int = 10_000,
    random_state: int = 42,
) -> dict[str, float]:
    """Estimate risk metrics under Student-t synthetic return simulation."""
    sims = simulate_student_t_returns(
        returns,
        n_sims=n_sims,
        random_state=random_state,
    )
    return {
        "VaR": var_historical(sims, confidence_level=confidence_level),
        "CVaR": cvar_historical(sims, confidence_level=confidence_level),
        "Semivariance": semivariance(sims, target_return=target_return),
    }
