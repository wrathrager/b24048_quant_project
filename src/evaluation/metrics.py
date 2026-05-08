"""Evaluation utilities for comparing risk metrics across datasets."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

try:
    from src.risk_metrics import compute_risk_metrics
except ModuleNotFoundError:  # pragma: no cover - runtime fallback for script execution
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.risk_metrics import compute_risk_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

PROCESSED_FILES = {
    "NIFTY 50": "returns_nifty.csv",
    "Bitcoin": "returns_btc.csv",
    "Yield Curve": "returns_yield.csv",
}


class EvaluationError(Exception):
    """Raised when evaluation table creation fails."""


def _load_returns(file_path: Path, return_column: str = "log_return") -> pd.Series:
    if not file_path.exists():
        raise EvaluationError(f"Processed file not found: {file_path}")

    df = pd.read_csv(file_path)
    if return_column not in df.columns:
        raise EvaluationError(
            f"Column '{return_column}' not found in {file_path.name}. Available: {list(df.columns)}"
        )

    returns = pd.to_numeric(df[return_column], errors="coerce").dropna()
    if returns.empty:
        raise EvaluationError(f"No valid returns in: {file_path}")
    return returns


def build_risk_comparison_table(
    *,
    processed_dir: str | Path = PROCESSED_DATA_DIR,
    confidence_level: float = 0.95,
    target_return: float = 0.0,
) -> pd.DataFrame:
    """Build a comparison table of VaR, CVaR, and semivariance for all datasets."""
    processed_path = Path(processed_dir)
    rows: list[dict[str, float | str | int]] = []

    for dataset_name, filename in PROCESSED_FILES.items():
        returns = _load_returns(processed_path / filename)
        metrics = compute_risk_metrics(
            returns, confidence_level=confidence_level, target_return=target_return
        )
        rows.append(
            {
                "Dataset": dataset_name,
                "Observations": int(returns.shape[0]),
                "ConfidenceLevel": confidence_level,
                "VaR": metrics["VaR"],
                "CVaR": metrics["CVaR"],
                "Semivariance": metrics["Semivariance"],
            }
        )

    table = pd.DataFrame(rows)
    return table.sort_values(by="Dataset").reset_index(drop=True)


def save_risk_comparison_table(
    *,
    output_path: str | Path = TABLES_DIR / "risk_metrics_comparison.csv",
    confidence_level: float = 0.95,
    target_return: float = 0.0,
) -> pd.DataFrame:
    """Create and save the risk comparison table to CSV."""
    table = build_risk_comparison_table(
        confidence_level=confidence_level,
        target_return=target_return,
    )
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_file, index=False)
    return table


def save_risk_comparison_markdown(
    table: pd.DataFrame,
    *,
    output_path: str | Path,
) -> None:
    """Save a report-friendly markdown table."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "| Dataset | Observations | Confidence Level | VaR | CVaR | Semivariance |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for _, row in table.iterrows():
        lines.append(
            f"| {row['Dataset']} | {int(row['Observations'])} | "
            f"{float(row['ConfidenceLevel']):.2f} | {float(row['VaR']):.6f} | "
            f"{float(row['CVaR']):.6f} | {float(row['Semivariance']):.6f} |"
        )

    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    comparison_95 = save_risk_comparison_table(
        output_path=TABLES_DIR / "risk_metrics_comparison.csv",
        confidence_level=0.95,
    )
    save_risk_comparison_markdown(
        comparison_95,
        output_path=TABLES_DIR / "risk_metrics_comparison.md",
    )

    comparison_99 = save_risk_comparison_table(
        output_path=TABLES_DIR / "risk_metrics_comparison_99.csv",
        confidence_level=0.99,
    )
    save_risk_comparison_markdown(
        comparison_99,
        output_path=TABLES_DIR / "risk_metrics_comparison_99.md",
    )

    print("95% comparison:")
    print(comparison_95.to_string(index=False))
    print("\n99% comparison:")
    print(comparison_99.to_string(index=False))
