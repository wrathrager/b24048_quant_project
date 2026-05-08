"""Experiment 4: Portfolio optimization with Mean-Variance, Mean-CVaR, Mean-Semivariance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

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


@dataclass
class PortfolioResult:
    name: str
    weights: np.ndarray


def _load_aligned_returns() -> pd.DataFrame:
    files = {
        "NIFTY": PROCESSED_DIR / "returns_nifty.csv",
        "BTC": PROCESSED_DIR / "returns_btc.csv",
        "YIELD": PROCESSED_DIR / "returns_yield.csv",
    }
    parts: list[pd.DataFrame] = []
    for asset, path in files.items():
        df = pd.read_csv(path)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["log_return"] = pd.to_numeric(df["log_return"], errors="coerce")
        df = df.dropna(subset=["Date", "log_return"])[["Date", "log_return"]]
        df = df.rename(columns={"log_return": asset})
        parts.append(df)

    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on="Date", how="inner")
    out = out.sort_values("Date").reset_index(drop=True)
    return out


def _max_drawdown(returns: np.ndarray) -> float:
    equity = np.cumprod(1.0 + returns)
    running_max = np.maximum.accumulate(equity)
    drawdown = (equity / running_max) - 1.0
    return float(drawdown.min())


def _portfolio_metrics(returns: np.ndarray) -> dict[str, float]:
    mean_daily = float(np.mean(returns))
    std_daily = float(np.std(returns, ddof=1))
    ann_return = (1.0 + mean_daily) ** ANNUALIZATION - 1.0
    ann_vol = std_daily * np.sqrt(ANNUALIZATION)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
    total_return = float(np.prod(1.0 + returns) - 1.0)
    return {
        "TotalReturn": total_return,
        "AnnualizedReturn": float(ann_return),
        "AnnualizedVolatility": float(ann_vol),
        "SharpeLike": float(sharpe),
        "MaxDrawdown": _max_drawdown(returns),
        "VaR95": float(var_historical(returns, confidence_level=0.95)),
        "CVaR95": float(cvar_historical(returns, confidence_level=0.95)),
        "Semivariance": float(semivariance(returns, target_return=0.0)),
    }


def _equal_weight(n: int) -> np.ndarray:
    return np.ones(n, dtype=float) / n


def _optimize_mean_variance(train: np.ndarray) -> np.ndarray:
    n = train.shape[1]
    mu = np.mean(train, axis=0)
    cov = np.cov(train, rowvar=False)

    def objective(w: np.ndarray) -> float:
        ret = float(np.dot(mu, w))
        vol = float(np.sqrt(max(np.dot(w, cov @ w), 1e-12)))
        return -(ret / vol)

    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0)] * n
    x0 = _equal_weight(n)
    res = minimize(objective, x0=x0, method="SLSQP", bounds=bounds, constraints=cons)
    return res.x if res.success else x0


def _optimize_mean_cvar(train: np.ndarray, target_return: float, alpha: float = 0.95) -> np.ndarray:
    n = train.shape[1]
    mu = np.mean(train, axis=0)

    def objective(w: np.ndarray) -> float:
        p = train @ w
        return float(cvar_historical(p, confidence_level=alpha))

    cons = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "ineq", "fun": lambda w: float(np.dot(mu, w) - target_return)},
    ]
    bounds = [(0.0, 1.0)] * n
    x0 = _equal_weight(n)
    res = minimize(objective, x0=x0, method="SLSQP", bounds=bounds, constraints=cons)
    return res.x if res.success else x0


def _optimize_mean_semivariance(train: np.ndarray, target_return: float) -> np.ndarray:
    n = train.shape[1]
    mu = np.mean(train, axis=0)

    def objective(w: np.ndarray) -> float:
        p = train @ w
        return float(semivariance(p, target_return=0.0))

    cons = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "ineq", "fun": lambda w: float(np.dot(mu, w) - target_return)},
    ]
    bounds = [(0.0, 1.0)] * n
    x0 = _equal_weight(n)
    res = minimize(objective, x0=x0, method="SLSQP", bounds=bounds, constraints=cons)
    return res.x if res.success else x0


def _plot_cumulative(test_dates: pd.Series, series: dict[str, np.ndarray]) -> None:
    plt.figure(figsize=(10, 4.5))
    for name, r in series.items():
        curve = np.cumprod(1.0 + r)
        plt.plot(test_dates, curve, label=name, linewidth=1.3)
    plt.title("Portfolio Cumulative Growth (Out-of-Sample)")
    plt.xlabel("Date")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "portfolio_cumulative_growth_test.png", dpi=180)
    plt.close()


def _plot_drawdowns(test_dates: pd.Series, series: dict[str, np.ndarray]) -> None:
    plt.figure(figsize=(10, 4.5))
    for name, r in series.items():
        eq = np.cumprod(1.0 + r)
        dd = eq / np.maximum.accumulate(eq) - 1.0
        plt.plot(test_dates, dd, label=name, linewidth=1.3)
    plt.title("Portfolio Drawdowns (Out-of-Sample)")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "portfolio_drawdowns_test.png", dpi=180)
    plt.close()


def _plot_weights(weights_df: pd.DataFrame) -> None:
    plot_df = weights_df.melt(id_vars="Portfolio", var_name="Asset", value_name="Weight")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for portfolio in plot_df["Portfolio"].unique():
        sub = plot_df[plot_df["Portfolio"] == portfolio]
        ax.bar(
            [f"{portfolio}\n{asset}" for asset in sub["Asset"]],
            sub["Weight"],
            label=portfolio,
            alpha=0.85,
        )
    ax.set_title("Optimized Portfolio Weights")
    ax.set_ylabel("Weight")
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "portfolio_weights.png", dpi=180)
    plt.close(fig)


def run_portfolio_optimization_experiment(
    *,
    train_end: str = "2022-12-31",
) -> dict[str, Path]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = _load_aligned_returns()
    train_df = df[df["Date"] <= pd.Timestamp(train_end)].copy()
    test_df = df[df["Date"] > pd.Timestamp(train_end)].copy()
    if len(train_df) < 252 or len(test_df) < 50:
        raise ValueError("Not enough train/test observations for robust portfolio experiment.")

    asset_cols = ["NIFTY", "BTC", "YIELD"]
    train = train_df[asset_cols].to_numpy(dtype=float)
    test = test_df[asset_cols].to_numpy(dtype=float)

    target_ret = float(np.mean(train @ _equal_weight(len(asset_cols))))

    p_mv = PortfolioResult("MeanVariance", _optimize_mean_variance(train))
    p_cvar = PortfolioResult("MeanCVaR", _optimize_mean_cvar(train, target_return=target_ret))
    p_semi = PortfolioResult(
        "MeanSemivariance", _optimize_mean_semivariance(train, target_return=target_ret)
    )
    portfolios = [p_mv, p_cvar, p_semi]

    weights_rows = []
    for p in portfolios:
        weights_rows.append({"Portfolio": p.name, **{asset: w for asset, w in zip(asset_cols, p.weights)}})
    weights_df = pd.DataFrame(weights_rows)

    train_rows = []
    test_rows = []
    test_series: dict[str, np.ndarray] = {}
    for p in portfolios:
        r_train = train @ p.weights
        r_test = test @ p.weights
        train_rows.append({"Portfolio": p.name, **_portfolio_metrics(r_train)})
        test_rows.append({"Portfolio": p.name, **_portfolio_metrics(r_test)})
        test_series[p.name] = r_test

    train_perf_df = pd.DataFrame(train_rows).sort_values("Portfolio").reset_index(drop=True)
    test_perf_df = pd.DataFrame(test_rows).sort_values("Portfolio").reset_index(drop=True)

    # Save tables
    weights_path = TABLES_DIR / "portfolio_weights.csv"
    train_perf_path = TABLES_DIR / "portfolio_performance_train.csv"
    test_perf_path = TABLES_DIR / "portfolio_performance_test.csv"
    split_path = TABLES_DIR / "portfolio_train_test_split.csv"

    weights_df.to_csv(weights_path, index=False)
    train_perf_df.to_csv(train_perf_path, index=False)
    test_perf_df.to_csv(test_perf_path, index=False)
    pd.DataFrame(
        [
            {
                "TrainStart": str(train_df["Date"].min().date()),
                "TrainEnd": str(train_df["Date"].max().date()),
                "TrainObservations": int(len(train_df)),
                "TestStart": str(test_df["Date"].min().date()),
                "TestEnd": str(test_df["Date"].max().date()),
                "TestObservations": int(len(test_df)),
            }
        ]
    ).to_csv(split_path, index=False)

    # Save plots
    _plot_cumulative(test_df["Date"], test_series)
    _plot_drawdowns(test_df["Date"], test_series)
    _plot_weights(weights_df)

    return {
        "weights": weights_path,
        "performance_train": train_perf_path,
        "performance_test": test_perf_path,
        "split": split_path,
        "plot_cumulative": PLOTS_DIR / "portfolio_cumulative_growth_test.png",
        "plot_drawdown": PLOTS_DIR / "portfolio_drawdowns_test.png",
        "plot_weights": PLOTS_DIR / "portfolio_weights.png",
    }


if __name__ == "__main__":
    outputs = run_portfolio_optimization_experiment()
    print("Generated portfolio experiment assets:")
    for key, value in outputs.items():
        print(f"- {key}: {value}")
