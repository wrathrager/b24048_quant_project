"""Walk-forward deep cGAN retraining across Yield, NIFTY, and BTC."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from src.models.deep_gan_returns import (
        TENOR_COLUMNS_9,
        generate_targets,
        inverse_standardize,
        load_yield_curve_panel,
        standardize_windows,
        train_deep_cgan,
    )
    from src.models.gan_model import simulate_gan_like_returns
    from src.models.student_t_simulation import simulate_student_t_returns
    from src.risk_metrics import compute_risk_metrics
except ModuleNotFoundError:  # pragma: no cover
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.models.deep_gan_returns import (
        TENOR_COLUMNS_9,
        generate_targets,
        inverse_standardize,
        load_yield_curve_panel,
        standardize_windows,
        train_deep_cgan,
    )
    from src.models.gan_model import simulate_gan_like_returns
    from src.models.student_t_simulation import simulate_student_t_returns
    from src.risk_metrics import compute_risk_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_YIELD_PATH = PROJECT_ROOT / "data" / "raw" / "yield_curve.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"


def _make_windows(
    values: np.ndarray,
    dates: pd.Series,
    *,
    window_len: int = 20,
    condition_len: int = 10,
) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    windows = np.stack(
        [values[i : i + window_len] for i in range(values.shape[0] - window_len + 1)],
        axis=0,
    )
    cond = windows[:, :condition_len, :]
    target = windows[:, condition_len:, :]
    end_dates = dates.iloc[window_len - 1 :].reset_index(drop=True)
    return cond, target, end_dates


def _load_dataset_panels() -> dict[str, tuple[pd.Series, np.ndarray, int, str]]:
    datasets: dict[str, tuple[pd.Series, np.ndarray, int, str]] = {}

    y = load_yield_curve_panel(csv_path=RAW_YIELD_PATH, tenors=TENOR_COLUMNS_9)
    y_vals = y[TENOR_COLUMNS_9].to_numpy(dtype=float)
    idx_10y = TENOR_COLUMNS_9.index("10 yr")
    datasets["YieldCurve"] = (y["Date"], y_vals, idx_10y, "10Y_change")

    for name, file in [("NIFTY", "returns_nifty.csv"), ("BTC", "returns_btc.csv")]:
        df = pd.read_csv(PROCESSED_DIR / file)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["log_return"] = pd.to_numeric(df["log_return"], errors="coerce")
        df = df.dropna(subset=["Date", "log_return"]).sort_values("Date").reset_index(drop=True)
        vals = df[["log_return"]].to_numpy(dtype=float)
        datasets[name] = (df["Date"], vals, 0, "next_return")

    return datasets


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _safe_scale(values: np.ndarray, *, eps: float = 1e-12) -> float:
    scale = float(np.std(values.reshape(-1), ddof=0))
    return scale if scale > eps else eps


def run_deep_gan_walkforward(
    *,
    window_len: int = 20,
    condition_len: int = 10,
    epochs: int = 8,
    batch_size: int = 64,
    noise_dim: int = 64,
    test_block: int = 126,
    max_blocks: int = 3,
) -> dict[str, Path]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, float | int | str]] = []
    risk_rows: list[dict[str, float | str | int]] = []

    for dataset_name, (dates, values, anchor_idx, anchor_type) in _load_dataset_panels().items():
        cond, target, w_dates = _make_windows(
            values, dates, window_len=window_len, condition_len=condition_len
        )
        n_windows = cond.shape[0]
        initial_train = max(500, int(0.55 * n_windows))
        block_count = 0

        for start in range(initial_train, n_windows - test_block + 1, test_block):
            if block_count >= max_blocks:
                break
            end = start + test_block
            block_count += 1

            x_train, y_train = cond[:start], target[:start]
            x_test, y_test = cond[start:end], target[start:end]
            dates_test = w_dates.iloc[start:end].reset_index(drop=True)

            x_train_std, y_train_std, x_test_std, y_test_std, mean, std = standardize_windows(
                x_train, y_train, x_test, y_test
            )
            art = train_deep_cgan(
                x_train_std,
                y_train_std,
                noise_dim=noise_dim,
                batch_size=batch_size,
                epochs=epochs,
            )
            y_pred_std = generate_targets(
                art.generator,
                x_test_std,
                noise_dim=noise_dim,
                n_samples=5,
                target_len=window_len - condition_len,
                num_features=values.shape[1],
            )
            y_pred = inverse_standardize(y_pred_std, mean, std)

            rmse = _rmse(y_test.reshape(-1), y_pred.reshape(-1))
            mae = _mae(y_test.reshape(-1), y_pred.reshape(-1))
            target_scale = _safe_scale(y_test)
            nrmse = rmse / target_scale
            nmae = mae / target_scale

            # Build anchor series for risk comparison
            if anchor_type == "10Y_change":
                real_anchor = y_test[:, 0, anchor_idx] - x_test[:, -1, anchor_idx]
                deep_anchor = y_pred[:, 0, anchor_idx] - x_test[:, -1, anchor_idx]
                train_anchor = y_train[:, 0, anchor_idx] - x_train[:, -1, anchor_idx]
            else:
                real_anchor = y_test[:, 0, anchor_idx]
                deep_anchor = y_pred[:, 0, anchor_idx]
                train_anchor = y_train[:, 0, anchor_idx]

            student_anchor = simulate_student_t_returns(
                train_anchor, n_sims=len(real_anchor), random_state=42 + block_count
            )
            gan_like_anchor = simulate_gan_like_returns(
                train_anchor, n_sims=len(real_anchor), random_state=42 + block_count
            )

            real_metrics = compute_risk_metrics(real_anchor, confidence_level=0.99)
            deep_metrics = compute_risk_metrics(deep_anchor, confidence_level=0.99)
            student_metrics = compute_risk_metrics(student_anchor, confidence_level=0.99)
            gan_like_metrics = compute_risk_metrics(gan_like_anchor, confidence_level=0.99)

            all_rows.append(
                {
                    "Dataset": dataset_name,
                    "Block": int(block_count),
                    "TrainWindows": int(start),
                    "TestWindows": int(test_block),
                    "TestStart": str(dates_test.min().date()),
                    "TestEnd": str(dates_test.max().date()),
                    "RMSE": rmse,
                    "MAE": mae,
                    "NRMSE": nrmse,
                    "NMAE": nmae,
                    "TargetStd": target_scale,
                    "Realized_VaR99": float(real_metrics["VaR"]),
                    "DeepGAN_VaR99": float(deep_metrics["VaR"]),
                    "StudentT_VaR99": float(student_metrics["VaR"]),
                    "GANLike_VaR99": float(gan_like_metrics["VaR"]),
                    "Realized_CVaR99": float(real_metrics["CVaR"]),
                    "DeepGAN_CVaR99": float(deep_metrics["CVaR"]),
                    "StudentT_CVaR99": float(student_metrics["CVaR"]),
                    "GANLike_CVaR99": float(gan_like_metrics["CVaR"]),
                }
            )

            for model_name, metrics in [
                ("DeepGAN", deep_metrics),
                ("Student-t", student_metrics),
                ("GAN-like", gan_like_metrics),
            ]:
                risk_rows.append(
                    {
                        "Dataset": dataset_name,
                        "Block": int(block_count),
                        "Model": model_name,
                        "AbsError_VaR99": abs(float(metrics["VaR"]) - float(real_metrics["VaR"])),
                        "AbsError_CVaR99": abs(float(metrics["CVaR"]) - float(real_metrics["CVaR"])),
                        "AbsError_Semivariance": abs(
                            float(metrics["Semivariance"]) - float(real_metrics["Semivariance"])
                        ),
                    }
                )

    block_df = pd.DataFrame(all_rows)
    risk_df = pd.DataFrame(risk_rows)
    summary_df = (
        block_df.groupby("Dataset", as_index=False)
        .agg(
            Blocks=("Block", "count"),
            Mean_RMSE=("RMSE", "mean"),
            Mean_MAE=("MAE", "mean"),
            Mean_NRMSE=("NRMSE", "mean"),
            Mean_NMAE=("NMAE", "mean"),
            Mean_DeepGAN_CVaR99=("DeepGAN_CVaR99", "mean"),
            Mean_StudentT_CVaR99=("StudentT_CVaR99", "mean"),
            Mean_GANLike_CVaR99=("GANLike_CVaR99", "mean"),
            Mean_Realized_CVaR99=("Realized_CVaR99", "mean"),
        )
        .sort_values("Dataset")
        .reset_index(drop=True)
    )

    risk_summary_df = (
        risk_df.groupby(["Dataset", "Model"], as_index=False)
        .agg(
            MeanAbsError_VaR99=("AbsError_VaR99", "mean"),
            MeanAbsError_CVaR99=("AbsError_CVaR99", "mean"),
            MeanAbsError_Semivariance=("AbsError_Semivariance", "mean"),
        )
        .sort_values(["Dataset", "Model"])
        .reset_index(drop=True)
    )

    block_path = TABLES_DIR / "deep_gan_walkforward_block_results.csv"
    summary_path = TABLES_DIR / "deep_gan_walkforward_summary.csv"
    risk_path = TABLES_DIR / "deep_gan_walkforward_risk_errors.csv"
    risk_summary_path = TABLES_DIR / "deep_gan_walkforward_risk_errors_summary.csv"
    block_df.to_csv(block_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    risk_df.to_csv(risk_path, index=False)
    risk_summary_df.to_csv(risk_summary_path, index=False)

    # Plots
    plt.figure(figsize=(9, 4.5))
    for d in block_df["Dataset"].unique():
        sub = block_df[block_df["Dataset"] == d]
        plt.plot(sub["Block"], sub["RMSE"], marker="o", label=d)
    plt.title("Walk-Forward DeepGAN RMSE by Block")
    plt.xlabel("Block")
    plt.ylabel("RMSE")
    plt.legend()
    plt.tight_layout()
    rmse_plot = PLOTS_DIR / "deep_gan_walkforward_rmse.png"
    plt.savefig(rmse_plot, dpi=180)
    plt.close()

    plt.figure(figsize=(9, 4.5))
    for d in block_df["Dataset"].unique():
        sub = block_df[block_df["Dataset"] == d]
        plt.plot(sub["Block"], sub["NRMSE"], marker="o", label=d)
    plt.title("Walk-Forward DeepGAN Normalized RMSE by Block")
    plt.xlabel("Block")
    plt.ylabel("NRMSE (RMSE / test-target std)")
    plt.legend()
    plt.tight_layout()
    nrmse_plot = PLOTS_DIR / "deep_gan_walkforward_nrmse.png"
    plt.savefig(nrmse_plot, dpi=180)
    plt.close()

    plt.figure(figsize=(10, 5))
    pivot = risk_summary_df.pivot(index="Dataset", columns="Model", values="MeanAbsError_CVaR99")
    x = np.arange(len(pivot.index))
    width = 0.25
    for i, col in enumerate(pivot.columns):
        plt.bar(x + (i - 1) * width, pivot[col].values, width=width, label=col)
    plt.xticks(x, pivot.index)
    plt.ylabel("Mean Absolute Error (CVaR99)")
    plt.title("Walk-Forward Risk Error: DeepGAN vs Student-t vs GAN-like")
    plt.legend()
    plt.tight_layout()
    risk_plot = PLOTS_DIR / "deep_gan_walkforward_cvar_error.png"
    plt.savefig(risk_plot, dpi=180)
    plt.close()

    return {
        "block_results": block_path,
        "summary": summary_path,
        "risk_errors": risk_path,
        "risk_errors_summary": risk_summary_path,
        "plot_rmse": rmse_plot,
        "plot_nrmse": nrmse_plot,
        "plot_cvar_error": risk_plot,
    }


if __name__ == "__main__":
    out = run_deep_gan_walkforward()
    print("Generated walk-forward deep GAN assets:")
    for k, v in out.items():
        print(f"- {k}: {v}")
