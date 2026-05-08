"""Train and evaluate deep cGAN yield-curve model with paper-ready outputs."""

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
        make_sliding_windows,
        standardize_windows,
        train_deep_cgan,
        train_test_split_windows,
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
        make_sliding_windows,
        standardize_windows,
        train_deep_cgan,
        train_test_split_windows,
    )
    from src.models.gan_model import simulate_gan_like_returns
    from src.models.student_t_simulation import simulate_student_t_returns
    from src.risk_metrics import compute_risk_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_YIELD_PATH = PROJECT_ROOT / "data" / "raw" / "yield_curve.csv"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _plot_losses(g_losses: list[float], d_losses: list[float]) -> None:
    plt.figure(figsize=(8.5, 4))
    plt.plot(g_losses, label="Generator Loss", linewidth=1.2)
    plt.plot(d_losses, label="Discriminator Loss", linewidth=1.2)
    plt.title("Deep cGAN Training Losses")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "deep_gan_training_losses.png", dpi=180)
    plt.close()


def _plot_window_images(condition: np.ndarray, target_true: np.ndarray, target_pred: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    im0 = axes[0].imshow(condition, aspect="auto", cmap="viridis")
    axes[0].set_title("Condition (10x9)")
    axes[0].set_xlabel("Tenor")
    axes[0].set_ylabel("Day")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(target_true, aspect="auto", cmap="viridis")
    axes[1].set_title("True Target (10x9)")
    axes[1].set_xlabel("Tenor")
    axes[1].set_ylabel("Day")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(target_pred, aspect="auto", cmap="viridis")
    axes[2].set_title("Generated Target (10x9)")
    axes[2].set_xlabel("Tenor")
    axes[2].set_ylabel("Day")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    plt.savefig(PLOTS_DIR / "deep_gan_yield_image_analogy.png", dpi=180)
    plt.close(fig)


def _plot_distribution_compare(
    real_changes: np.ndarray, deep_changes: np.ndarray, student_changes: np.ndarray, gan_like_changes: np.ndarray
) -> None:
    plt.figure(figsize=(9, 4.5))
    bins = 60
    plt.hist(real_changes, bins=bins, density=True, alpha=0.35, label="Real")
    plt.hist(deep_changes, bins=bins, density=True, alpha=0.35, label="DeepGAN")
    plt.hist(student_changes, bins=bins, density=True, alpha=0.35, label="Student-t")
    plt.hist(gan_like_changes, bins=bins, density=True, alpha=0.35, label="GAN-like")
    plt.title("Next-Day 10Y Yield Change Distribution (Test vs Models)")
    plt.xlabel("Change")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "deep_gan_distribution_comparison.png", dpi=180)
    plt.close()


def run_deep_gan_experiment(
    *,
    split_date: str = "2019-12-31",
    epochs: int = 60,
    batch_size: int = 64,
    noise_dim: int = 64,
) -> dict[str, Path]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    panel = load_yield_curve_panel(csv_path=RAW_YIELD_PATH, tenors=TENOR_COLUMNS_9)
    windows = make_sliding_windows(panel, tenors=TENOR_COLUMNS_9, window_len=20, condition_len=10)
    x_train, y_train, x_test, y_test, test_dates = train_test_split_windows(windows, split_date=split_date)

    x_train_std, y_train_std, x_test_std, y_test_std, mean, std = standardize_windows(
        x_train, y_train, x_test, y_test
    )

    artifacts = train_deep_cgan(
        x_train_std,
        y_train_std,
        noise_dim=noise_dim,
        batch_size=batch_size,
        epochs=epochs,
    )

    y_pred_test_std = generate_targets(
        artifacts.generator,
        x_test_std,
        noise_dim=noise_dim,
        n_samples=5,
    )

    y_pred_test = inverse_standardize(y_pred_test_std, mean, std)
    y_true_test = y_test
    x_cond_test = x_test

    # Point-forecast diagnostics on full 10x9 targets
    overall_rmse = _rmse(y_true_test.reshape(-1), y_pred_test.reshape(-1))
    overall_mae = _mae(y_true_test.reshape(-1), y_pred_test.reshape(-1))

    per_tenor_rows = []
    for i, tenor in enumerate(TENOR_COLUMNS_9):
        per_tenor_rows.append(
            {
                "Tenor": tenor,
                "RMSE": _rmse(y_true_test[:, :, i].reshape(-1), y_pred_test[:, :, i].reshape(-1)),
                "MAE": _mae(y_true_test[:, :, i].reshape(-1), y_pred_test[:, :, i].reshape(-1)),
            }
        )
    per_tenor_df = pd.DataFrame(per_tenor_rows)

    # Distribution comparison on next-day 10Y change (day 11 minus day 10)
    idx_10y = TENOR_COLUMNS_9.index("10 yr")
    real_changes_test = y_true_test[:, 0, idx_10y] - x_cond_test[:, -1, idx_10y]
    deep_changes_test = y_pred_test[:, 0, idx_10y] - x_cond_test[:, -1, idx_10y]

    train_changes_10y = y_train[:, 0, idx_10y] - x_train[:, -1, idx_10y]
    student_changes = simulate_student_t_returns(train_changes_10y, n_sims=len(real_changes_test), random_state=42)
    gan_like_changes = simulate_gan_like_returns(train_changes_10y, n_sims=len(real_changes_test), random_state=42)

    realized_metrics = compute_risk_metrics(real_changes_test, confidence_level=0.99)
    deep_metrics = compute_risk_metrics(deep_changes_test, confidence_level=0.99)
    student_metrics = compute_risk_metrics(student_changes, confidence_level=0.99)
    gan_like_metrics = compute_risk_metrics(gan_like_changes, confidence_level=0.99)

    risk_df = pd.DataFrame(
        [
            {"Model": "RealizedTest", **realized_metrics},
            {"Model": "DeepGAN", **deep_metrics},
            {"Model": "Student-t", **student_metrics},
            {"Model": "GAN-like", **gan_like_metrics},
        ]
    )
    real_row = risk_df[risk_df["Model"] == "RealizedTest"].iloc[0]
    for metric in ["VaR", "CVaR", "Semivariance"]:
        risk_df[f"AbsError_{metric}"] = np.where(
            risk_df["Model"] == "RealizedTest",
            0.0,
            np.abs(risk_df[metric] - float(real_row[metric])),
        )

    summary_df = pd.DataFrame(
        [
            {
                "TrainWindows": int(x_train.shape[0]),
                "TestWindows": int(x_test.shape[0]),
                "TestStart": str(test_dates.min().date()),
                "TestEnd": str(test_dates.max().date()),
                "OverallRMSE": overall_rmse,
                "OverallMAE": overall_mae,
            }
        ]
    )

    loss_df = pd.DataFrame(
        {
            "Epoch": np.arange(1, len(artifacts.g_losses) + 1),
            "GeneratorLoss": artifacts.g_losses,
            "DiscriminatorLoss": artifacts.d_losses,
        }
    )

    # Save tables
    summary_path = TABLES_DIR / "deep_gan_summary.csv"
    tenor_path = TABLES_DIR / "deep_gan_per_tenor_errors.csv"
    risk_path = TABLES_DIR / "deep_gan_vs_student_ganlike_risk.csv"
    loss_path = TABLES_DIR / "deep_gan_training_losses.csv"
    summary_df.to_csv(summary_path, index=False)
    per_tenor_df.to_csv(tenor_path, index=False)
    risk_df.to_csv(risk_path, index=False)
    loss_df.to_csv(loss_path, index=False)

    # Save plots
    _plot_losses(artifacts.g_losses, artifacts.d_losses)
    _plot_window_images(x_cond_test[0], y_true_test[0], y_pred_test[0])
    _plot_distribution_compare(real_changes_test, deep_changes_test, student_changes, gan_like_changes)

    return {
        "summary": summary_path,
        "per_tenor_errors": tenor_path,
        "risk_comparison": risk_path,
        "training_losses": loss_path,
        "plot_losses": PLOTS_DIR / "deep_gan_training_losses.png",
        "plot_image_analogy": PLOTS_DIR / "deep_gan_yield_image_analogy.png",
        "plot_distribution": PLOTS_DIR / "deep_gan_distribution_comparison.png",
    }


if __name__ == "__main__":
    outputs = run_deep_gan_experiment()
    print("Generated deep GAN assets:")
    for k, v in outputs.items():
        print(f"- {k}: {v}")
