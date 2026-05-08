"""Risk-managed strategy comparison: VaR vs CVaR vs Semivariance targeting."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from src.risk_metrics import cvar_historical, semivariance, var_historical
except ModuleNotFoundError:  # pragma: no cover
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.risk_metrics import cvar_historical, semivariance, var_historical


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
ANNUALIZATION = 252


def _load_base_returns() -> pd.DataFrame:
    files = {
        "NIFTY": PROCESSED_DIR / "returns_nifty.csv",
        "BTC": PROCESSED_DIR / "returns_btc.csv",
        "YIELD": PROCESSED_DIR / "returns_yield.csv",
    }
    parts: list[pd.DataFrame] = []
    for k, p in files.items():
        df = pd.read_csv(p)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["log_return"] = pd.to_numeric(df["log_return"], errors="coerce")
        df = df.dropna(subset=["Date", "log_return"])[["Date", "log_return"]]
        df = df.rename(columns={"log_return": k})
        parts.append(df)
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on="Date", how="inner")
    out = out.sort_values("Date").reset_index(drop=True)
    out["Base"] = out[["NIFTY", "BTC", "YIELD"]].mean(axis=1)
    return out


def _perf(r: np.ndarray) -> dict[str, float]:
    mean = float(np.mean(r))
    vol = float(np.std(r, ddof=1))
    ann_ret = (1.0 + mean) ** ANNUALIZATION - 1.0
    ann_vol = vol * np.sqrt(ANNUALIZATION)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    eq = np.cumprod(1.0 + r)
    dd = eq / np.maximum.accumulate(eq) - 1.0
    return {
        "TotalReturn": float(eq[-1] - 1.0),
        "AnnualizedReturn": float(ann_ret),
        "AnnualizedVolatility": float(ann_vol),
        "SharpeLike": float(sharpe),
        "MaxDrawdown": float(dd.min()),
    }


def _rolling_risk(window: np.ndarray, mode: str) -> float:
    if mode == "VaR":
        return float(var_historical(window, confidence_level=0.95))
    if mode == "CVaR":
        return float(cvar_historical(window, confidence_level=0.95))
    if mode == "Semivariance":
        return float(np.sqrt(max(semivariance(window, target_return=0.0), 1e-12)))
    raise ValueError(mode)


def _run_strategy(
    base_returns: np.ndarray,
    *,
    lookback: int,
    mode: str,
    target_risk: float,
    max_leverage: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(base_returns)
    lev = np.ones(n)
    out = np.zeros(n)
    for t in range(n):
        if t < lookback:
            lev[t] = 1.0
        else:
            window = base_returns[t - lookback : t]
            risk = max(_rolling_risk(window, mode), 1e-6)
            lev[t] = np.clip(target_risk / risk, 0.0, max_leverage)
        out[t] = lev[t] * base_returns[t]
    return out, lev


def run_risk_managed_strategy_experiment(
    *,
    lookback: int = 252,
    target_risk: float = 0.02,
) -> dict[str, Path]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = _load_base_returns()
    r = df["Base"].to_numpy(dtype=float)

    baseline = r.copy()
    r_var, lev_var = _run_strategy(r, lookback=lookback, mode="VaR", target_risk=target_risk)
    r_cvar, lev_cvar = _run_strategy(r, lookback=lookback, mode="CVaR", target_risk=target_risk)
    r_semi, lev_semi = _run_strategy(
        r, lookback=lookback, mode="Semivariance", target_risk=target_risk
    )

    perf_df = pd.DataFrame(
        [
            {"Strategy": "BaselineEqualWeight", **_perf(baseline)},
            {"Strategy": "VaRManaged", **_perf(r_var)},
            {"Strategy": "CVaRManaged", **_perf(r_cvar)},
            {"Strategy": "SemivarianceManaged", **_perf(r_semi)},
        ]
    )

    lev_df = pd.DataFrame(
        {
            "Date": df["Date"],
            "Leverage_VaR": lev_var,
            "Leverage_CVaR": lev_cvar,
            "Leverage_Semivariance": lev_semi,
        }
    )
    ret_df = pd.DataFrame(
        {
            "Date": df["Date"],
            "BaselineEqualWeight": baseline,
            "VaRManaged": r_var,
            "CVaRManaged": r_cvar,
            "SemivarianceManaged": r_semi,
        }
    )

    perf_path = TABLES_DIR / "risk_managed_strategy_performance.csv"
    lev_path = TABLES_DIR / "risk_managed_strategy_leverage.csv"
    ret_path = TABLES_DIR / "risk_managed_strategy_returns.csv"
    perf_df.to_csv(perf_path, index=False)
    lev_df.to_csv(lev_path, index=False)
    ret_df.to_csv(ret_path, index=False)

    plt.figure(figsize=(10, 4.5))
    for c in ["BaselineEqualWeight", "VaRManaged", "CVaRManaged", "SemivarianceManaged"]:
        curve = np.cumprod(1.0 + ret_df[c].to_numpy())
        plt.plot(df["Date"], curve, label=c, linewidth=1.2)
    plt.title("Risk-Managed Strategy Cumulative Growth")
    plt.xlabel("Date")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.tight_layout()
    cum_plot = PLOTS_DIR / "risk_managed_strategy_cumulative.png"
    plt.savefig(cum_plot, dpi=180)
    plt.close()

    plt.figure(figsize=(10, 4.5))
    plt.plot(df["Date"], lev_var, label="VaR leverage", linewidth=1.0)
    plt.plot(df["Date"], lev_cvar, label="CVaR leverage", linewidth=1.0)
    plt.plot(df["Date"], lev_semi, label="Semivariance leverage", linewidth=1.0)
    plt.title("Dynamic Leverage by Risk Measure")
    plt.xlabel("Date")
    plt.ylabel("Leverage")
    plt.legend()
    plt.tight_layout()
    lev_plot = PLOTS_DIR / "risk_managed_strategy_leverage.png"
    plt.savefig(lev_plot, dpi=180)
    plt.close()

    return {
        "performance": perf_path,
        "leverage": lev_path,
        "returns": ret_path,
        "plot_cumulative": cum_plot,
        "plot_leverage": lev_plot,
    }


if __name__ == "__main__":
    outputs = run_risk_managed_strategy_experiment()
    print("Generated risk-managed strategy assets:")
    for k, v in outputs.items():
        print(f"- {k}: {v}")
