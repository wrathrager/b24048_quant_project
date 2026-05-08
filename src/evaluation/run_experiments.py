"""Run core project experiments and export report-ready comparison tables."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

try:
    from src.evaluation.metrics import PROCESSED_FILES
    from src.models.gan_model import estimate_gan_risk, simulate_gan_like_returns
    from src.models.garch_model import estimate_garch_risk
    from src.models.historical_simulation import estimate_hs_risk
    from src.models.student_t_simulation import estimate_student_t_risk
    from src.risk_metrics import compute_risk_metrics
except ModuleNotFoundError:  # pragma: no cover - runtime fallback for script execution
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.evaluation.metrics import PROCESSED_FILES
    from src.models.gan_model import estimate_gan_risk, simulate_gan_like_returns
    from src.models.garch_model import estimate_garch_risk
    from src.models.historical_simulation import estimate_hs_risk
    from src.models.student_t_simulation import estimate_student_t_risk
    from src.risk_metrics import compute_risk_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"


class ExperimentError(Exception):
    """Raised when experiment execution fails."""


def _load_returns(dataset_file: str) -> np.ndarray:
    df = pd.read_csv(PROCESSED_DATA_DIR / dataset_file)
    if "log_return" not in df.columns:
        raise ExperimentError(f"'log_return' column not found in {dataset_file}.")
    returns = pd.to_numeric(df["log_return"], errors="coerce").dropna().to_numpy(dtype=float)
    if returns.size == 0:
        raise ExperimentError(f"No valid returns found in {dataset_file}.")
    return returns


def _normal_simulation_risk(
    returns: np.ndarray,
    *,
    confidence_level: float,
    n_sims: int = 20_000,
    random_state: int = 42,
) -> dict[str, float]:
    mu = float(np.mean(returns))
    sigma = float(np.std(returns, ddof=1))
    rng = np.random.default_rng(random_state)
    sims = mu + sigma * rng.standard_normal(size=n_sims)
    return compute_risk_metrics(sims, confidence_level=confidence_level)


def _historical_bootstrap(
    returns: np.ndarray, *, n_sims: int = 20_000, random_state: int = 7
) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    return rng.choice(returns, size=n_sims, replace=True)


def build_model_comparison_table(confidence_level: float = 0.95) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []

    for dataset_name, file_name in PROCESSED_FILES.items():
        r = _load_returns(file_name)
        model_outputs = {
            "HS": estimate_hs_risk(r, confidence_level=confidence_level),
            "GARCH": estimate_garch_risk(r, confidence_level=confidence_level),
            "Student-t": estimate_student_t_risk(r, confidence_level=confidence_level),
            "GAN-like": estimate_gan_risk(r, confidence_level=confidence_level),
        }

        for model_name, metrics in model_outputs.items():
            rows.append(
                {
                    "Dataset": dataset_name,
                    "Model": model_name,
                    "ConfidenceLevel": confidence_level,
                    "VaR": metrics["VaR"],
                    "CVaR": metrics["CVaR"],
                    "Semivariance": metrics["Semivariance"],
                    "CVaR_minus_VaR": metrics["CVaR"] - metrics["VaR"],
                }
            )

    return pd.DataFrame(rows).sort_values(["Dataset", "Model"]).reset_index(drop=True)


def build_option_a_table(confidence_level: float = 0.99) -> pd.DataFrame:
    """Option A: VaR vs CVaR under Normal vs Student-t heavy-tail assumptions."""
    rows: list[dict[str, float | str]] = []

    for dataset_name, file_name in PROCESSED_FILES.items():
        r = _load_returns(file_name)
        normal_metrics = _normal_simulation_risk(r, confidence_level=confidence_level)
        student_t_metrics = estimate_student_t_risk(r, confidence_level=confidence_level)

        rows.extend(
            [
                {
                    "Dataset": dataset_name,
                    "Distribution": "Normal",
                    "ConfidenceLevel": confidence_level,
                    "VaR": normal_metrics["VaR"],
                    "CVaR": normal_metrics["CVaR"],
                    "CVaR_minus_VaR": normal_metrics["CVaR"] - normal_metrics["VaR"],
                },
                {
                    "Dataset": dataset_name,
                    "Distribution": "Student-t",
                    "ConfidenceLevel": confidence_level,
                    "VaR": student_t_metrics["VaR"],
                    "CVaR": student_t_metrics["CVaR"],
                    "CVaR_minus_VaR": student_t_metrics["CVaR"] - student_t_metrics["VaR"],
                },
            ]
        )

    return pd.DataFrame(rows).sort_values(["Dataset", "Distribution"]).reset_index(drop=True)


def build_option_b_table(confidence_level: float = 0.99) -> pd.DataFrame:
    """Option B: Compare historical simulation vs GAN-like tail generation."""
    rows: list[dict[str, float | str]] = []

    for dataset_name, file_name in PROCESSED_FILES.items():
        r = _load_returns(file_name)
        hs_metrics = estimate_hs_risk(r, confidence_level=confidence_level)
        gan_metrics = estimate_gan_risk(r, confidence_level=confidence_level)

        hs_tail = _historical_bootstrap(r, n_sims=20_000, random_state=7)
        gan_tail = simulate_gan_like_returns(r, n_sims=20_000, random_state=7)
        hs_1pct = float(np.quantile(hs_tail, 0.01))
        gan_1pct = float(np.quantile(gan_tail, 0.01))

        rows.append(
            {
                "Dataset": dataset_name,
                "HS_VaR": hs_metrics["VaR"],
                "HS_CVaR": hs_metrics["CVaR"],
                "GAN_VaR": gan_metrics["VaR"],
                "GAN_CVaR": gan_metrics["CVaR"],
                "HS_CVaR_minus_VaR": hs_metrics["CVaR"] - hs_metrics["VaR"],
                "GAN_CVaR_minus_VaR": gan_metrics["CVaR"] - gan_metrics["VaR"],
                "HS_1pct_quantile": hs_1pct,
                "GAN_1pct_quantile": gan_1pct,
            }
        )

    return pd.DataFrame(rows).sort_values(["Dataset"]).reset_index(drop=True)


def _save_table(df: pd.DataFrame, filename: str) -> Path:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = TABLES_DIR / filename
    df.to_csv(output_path, index=False)
    return output_path


def _save_markdown(df: pd.DataFrame, filename: str) -> Path:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = TABLES_DIR / filename
    header = "| " + " | ".join(df.columns) + " |"
    divider = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = []
    for _, row in df.iterrows():
        values = []
        for value in row.tolist():
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    output_path.write_text("\n".join([header, divider, *rows]) + "\n", encoding="utf-8")
    return output_path


def run_all_experiments() -> dict[str, Path]:
    outputs: dict[str, Path] = {}
    model_95 = build_model_comparison_table(confidence_level=0.95)
    model_99 = build_model_comparison_table(confidence_level=0.99)
    option_a_99 = build_option_a_table(confidence_level=0.99)
    option_b_99 = build_option_b_table(confidence_level=0.99)

    outputs["model_comparison_95.csv"] = _save_table(model_95, "model_comparison_95.csv")
    outputs["model_comparison_95.md"] = _save_markdown(model_95, "model_comparison_95.md")
    outputs["model_comparison_99.csv"] = _save_table(model_99, "model_comparison_99.csv")
    outputs["model_comparison_99.md"] = _save_markdown(model_99, "model_comparison_99.md")
    outputs["option_a_normal_vs_student_t_99.csv"] = _save_table(
        option_a_99, "option_a_normal_vs_student_t_99.csv"
    )
    outputs["option_a_normal_vs_student_t_99.md"] = _save_markdown(
        option_a_99, "option_a_normal_vs_student_t_99.md"
    )
    outputs["option_b_hs_vs_gan_99.csv"] = _save_table(
        option_b_99, "option_b_hs_vs_gan_99.csv"
    )
    outputs["option_b_hs_vs_gan_99.md"] = _save_markdown(
        option_b_99, "option_b_hs_vs_gan_99.md"
    )
    return outputs


if __name__ == "__main__":
    generated = run_all_experiments()
    print("Generated tables:")
    for name, path in generated.items():
        print(f"- {name}: {path}")
