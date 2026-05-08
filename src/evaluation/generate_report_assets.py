"""Generate report-ready tables and plots for the paper."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    from src.evaluation.backtesting import kupiec_pof_test, var_violations
    from src.evaluation.metrics import PROCESSED_FILES
    from src.evaluation.run_experiments import run_all_experiments
    from src.evaluation.run_portfolio_optimization import run_portfolio_optimization_experiment
    from src.models.gan_model import estimate_gan_risk
    from src.models.garch_model import estimate_garch_risk
    from src.models.historical_simulation import estimate_hs_risk
    from src.models.student_t_simulation import estimate_student_t_risk
except ModuleNotFoundError:  # pragma: no cover
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.evaluation.backtesting import kupiec_pof_test, var_violations
    from src.evaluation.metrics import PROCESSED_FILES
    from src.evaluation.run_experiments import run_all_experiments
    from src.evaluation.run_portfolio_optimization import run_portfolio_optimization_experiment
    from src.models.gan_model import estimate_gan_risk
    from src.models.garch_model import estimate_garch_risk
    from src.models.historical_simulation import estimate_hs_risk
    from src.models.student_t_simulation import estimate_student_t_risk


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

sns.set_theme(style="whitegrid")


def _load_returns() -> dict[str, pd.Series]:
    datasets: dict[str, pd.Series] = {}
    for dataset_name, file_name in PROCESSED_FILES.items():
        df = pd.read_csv(PROCESSED_DATA_DIR / file_name)
        series = pd.to_numeric(df["log_return"], errors="coerce").dropna()
        datasets[dataset_name] = series.reset_index(drop=True)
    return datasets


def _save_table(df: pd.DataFrame, file_name: str) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES_DIR / file_name, index=False)


def _summary_stats_table(data: dict[str, pd.Series]) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for name, r in data.items():
        rows.append(
            {
                "Dataset": name,
                "Observations": int(r.shape[0]),
                "Mean": float(r.mean()),
                "StdDev": float(r.std(ddof=1)),
                "Skewness": float(r.skew()),
                "ExcessKurtosis": float(r.kurt()),
                "Min": float(r.min()),
                "Max": float(r.max()),
                "Q01": float(r.quantile(0.01)),
                "Q05": float(r.quantile(0.05)),
                "Median": float(r.quantile(0.50)),
                "Q95": float(r.quantile(0.95)),
                "Q99": float(r.quantile(0.99)),
            }
        )
    return pd.DataFrame(rows).sort_values("Dataset").reset_index(drop=True)


def _tail_risk_table(data: dict[str, pd.Series]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for name, r in data.items():
        loss = -r
        rows.append(
            {
                "Dataset": name,
                "ExpectedLoss": float(loss.mean()),
                "TailMean_5pct": float(loss[loss >= loss.quantile(0.95)].mean()),
                "TailMean_1pct": float(loss[loss >= loss.quantile(0.99)].mean()),
                "WorstLoss": float(loss.max()),
            }
        )
    return pd.DataFrame(rows).sort_values("Dataset").reset_index(drop=True)


def _correlation_table(data: dict[str, pd.Series]) -> pd.DataFrame:
    aligned = pd.concat(data, axis=1).dropna()
    corr = aligned.corr().reset_index().rename(columns={"index": "Dataset"})
    return corr


def _rolling_risk_table(data: dict[str, pd.Series], window: int = 60) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for name, r in data.items():
        df = pd.DataFrame({"r": r})
        rolling_var = (
            df["r"].rolling(window).quantile(0.05).dropna().mul(-1.0)
        )  # 95% VaR
        rolling_cvar = (
            df["r"]
            .rolling(window)
            .apply(
                lambda x: -np.mean(x[x <= np.quantile(x, 0.05)]) if len(x) else np.nan,
                raw=True,
            )
            .dropna()
        )
        rows.append(
            {
                "Dataset": name,
                "Window": window,
                "AvgRollingVaR95": float(rolling_var.mean()),
                "MaxRollingVaR95": float(rolling_var.max()),
                "AvgRollingCVaR95": float(rolling_cvar.mean()),
                "MaxRollingCVaR95": float(rolling_cvar.max()),
            }
        )
    return pd.DataFrame(rows).sort_values("Dataset").reset_index(drop=True)


def _model_backtest_table(data: dict[str, pd.Series], confidence_level: float) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for dataset_name, r in data.items():
        models = {
            "HS": estimate_hs_risk(r, confidence_level=confidence_level),
            "GARCH": estimate_garch_risk(r, confidence_level=confidence_level),
            "Student-t": estimate_student_t_risk(r, confidence_level=confidence_level),
            "GAN-like": estimate_gan_risk(r, confidence_level=confidence_level),
        }
        for model_name, metrics in models.items():
            v = float(metrics["VaR"])
            exceptions, exc_rate = var_violations(r, var_level=v)
            kupiec = kupiec_pof_test(r, var_level=v, confidence_level=confidence_level)
            rows.append(
                {
                    "Dataset": dataset_name,
                    "Model": model_name,
                    "ConfidenceLevel": confidence_level,
                    "VaR": v,
                    "Exceptions": int(exceptions),
                    "ExceptionRate": float(exc_rate),
                    "ExpectedExceptionRate": float(1.0 - confidence_level),
                    "Kupiec_LR_POF": float(kupiec["lr_pof"]),
                }
            )
    return pd.DataFrame(rows).sort_values(["Dataset", "Model"]).reset_index(drop=True)


def _plot_time_series(data: dict[str, pd.Series]) -> None:
    for name, r in data.items():
        plt.figure(figsize=(11, 4))
        plt.plot(r.values, linewidth=0.8)
        plt.title(f"{name}: Log Returns Time Series")
        plt.xlabel("Index")
        plt.ylabel("Log Return")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"timeseries_{name.lower().replace(' ', '_')}.png", dpi=180)
        plt.close()


def _plot_histograms(data: dict[str, pd.Series]) -> None:
    for name, r in data.items():
        plt.figure(figsize=(9, 5))
        sns.histplot(r, bins=60, kde=True, stat="density")
        plt.title(f"{name}: Return Distribution")
        plt.xlabel("Log Return")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"distribution_{name.lower().replace(' ', '_')}.png", dpi=180)
        plt.close()


def _plot_rolling_volatility(data: dict[str, pd.Series], window: int = 30) -> None:
    for name, r in data.items():
        vol = r.rolling(window).std()
        plt.figure(figsize=(11, 4))
        plt.plot(vol.values, color="#b33a3a", linewidth=1.0)
        plt.title(f"{name}: {window}-Day Rolling Volatility")
        plt.xlabel("Index")
        plt.ylabel("Std Dev")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"rolling_vol_{window}_{name.lower().replace(' ', '_')}.png", dpi=180)
        plt.close()


def _plot_rolling_var_cvar(data: dict[str, pd.Series], window: int = 60) -> None:
    for name, r in data.items():
        df = pd.DataFrame({"r": r})
        rolling_var = df["r"].rolling(window).quantile(0.05).mul(-1.0)
        rolling_cvar = df["r"].rolling(window).apply(
            lambda x: -np.mean(x[x <= np.quantile(x, 0.05)]) if len(x) else np.nan,
            raw=True,
        )
        plt.figure(figsize=(11, 4))
        plt.plot(rolling_var.values, label="Rolling VaR 95%", linewidth=1.0)
        plt.plot(rolling_cvar.values, label="Rolling CVaR 95%", linewidth=1.0)
        plt.title(f"{name}: Rolling VaR vs CVaR ({window}-day)")
        plt.xlabel("Index")
        plt.ylabel("Risk Level")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"rolling_var_cvar_{window}_{name.lower().replace(' ', '_')}.png", dpi=180)
        plt.close()


def _plot_metric_bars(model_file: str, suffix: str) -> None:
    df = pd.read_csv(TABLES_DIR / model_file)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    sns.barplot(data=df, x="Dataset", y="VaR", hue="Model", ax=axes[0])
    axes[0].set_title("VaR")
    sns.barplot(data=df, x="Dataset", y="CVaR", hue="Model", ax=axes[1])
    axes[1].set_title("CVaR")
    sns.barplot(data=df, x="Dataset", y="Semivariance", hue="Model", ax=axes[2])
    axes[2].set_title("Semivariance")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend_.remove()
    fig.legend(handles, labels, loc="upper center", ncol=4)
    plt.savefig(PLOTS_DIR / f"bars_model_metrics_{suffix}.png", dpi=180)
    plt.close()


def _plot_heatmap_cvar_gap(model_file: str, suffix: str) -> None:
    df = pd.read_csv(TABLES_DIR / model_file)
    pivot = df.pivot(index="Dataset", columns="Model", values="CVaR_minus_VaR")
    plt.figure(figsize=(8, 4))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlOrRd")
    plt.title(f"CVaR - VaR Gap Heatmap ({suffix})")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"heatmap_cvar_minus_var_{suffix}.png", dpi=180)
    plt.close()


def _plot_option_a() -> None:
    df = pd.read_csv(TABLES_DIR / "option_a_normal_vs_student_t_99.csv")
    plt.figure(figsize=(9, 4.5))
    sns.barplot(data=df, x="Dataset", y="CVaR_minus_VaR", hue="Distribution")
    plt.title("Option A: Tail Penalty (CVaR - VaR), Normal vs Student-t (99%)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "option_a_tail_penalty_99.png", dpi=180)
    plt.close()


def _plot_option_b() -> None:
    df = pd.read_csv(TABLES_DIR / "option_b_hs_vs_gan_99.csv")
    melt = df.melt(
        id_vars=["Dataset"],
        value_vars=["HS_CVaR", "GAN_CVaR"],
        var_name="Model",
        value_name="CVaR",
    )
    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=melt, x="Dataset", y="CVaR", hue="Model")
    plt.title("Option B: HS vs GAN-like CVaR (99%)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "option_b_hs_vs_gan_cvar_99.png", dpi=180)
    plt.close()


def _plot_correlation_heatmap(corr_df: pd.DataFrame) -> None:
    mat = corr_df.set_index("Dataset")
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Dataset Return Correlation")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=180)
    plt.close()


def generate_all_assets() -> dict[str, int]:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    run_all_experiments()
    run_portfolio_optimization_experiment()
    data = _load_returns()

    summary = _summary_stats_table(data)
    tail = _tail_risk_table(data)
    corr = _correlation_table(data)
    rolling = _rolling_risk_table(data, window=60)
    backtest_95 = _model_backtest_table(data, confidence_level=0.95)
    backtest_99 = _model_backtest_table(data, confidence_level=0.99)

    _save_table(summary, "summary_statistics.csv")
    _save_table(tail, "tail_risk_statistics.csv")
    _save_table(corr, "dataset_correlation.csv")
    _save_table(rolling, "rolling_risk_summary_60d.csv")
    _save_table(backtest_95, "backtesting_var_95.csv")
    _save_table(backtest_99, "backtesting_var_99.csv")

    _plot_time_series(data)
    _plot_histograms(data)
    _plot_rolling_volatility(data, window=30)
    _plot_rolling_var_cvar(data, window=60)
    _plot_metric_bars("model_comparison_95.csv", "95")
    _plot_metric_bars("model_comparison_99.csv", "99")
    _plot_heatmap_cvar_gap("model_comparison_95.csv", "95")
    _plot_heatmap_cvar_gap("model_comparison_99.csv", "99")
    _plot_option_a()
    _plot_option_b()
    _plot_correlation_heatmap(corr)

    return {
        "num_tables": len(list(TABLES_DIR.glob("*.csv"))),
        "num_plots": len(list(PLOTS_DIR.glob("*.png"))),
    }


if __name__ == "__main__":
    result = generate_all_assets()
    print(f"Generated {result['num_tables']} CSV tables and {result['num_plots']} plots.")
