"""Preprocessing utilities for financial time-series datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.data_loader import RAW_DATA_DIR, load_all_datasets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

PRICE_COLUMN_CANDIDATES = (
    "Adj Close",
    "Close",
    "close",
    "Price",
    "price",
    "Value",
    "value",
    "Yield",
    "yield",
)

OUTPUT_STEM_MAP = {
    "nifty50": "returns_nifty.csv",
    "btc": "returns_btc.csv",
    "yield_curve": "returns_yield.csv",
}


class PreprocessingError(Exception):
    """Raised when preprocessing fails."""


def infer_price_column(
    df: pd.DataFrame, candidates: Iterable[str] = PRICE_COLUMN_CANDIDATES
) -> str:
    """Infer the most likely numeric price column."""
    for column in candidates:
        if column in df.columns:
            return column

    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_columns:
        raise PreprocessingError("No numeric column available for return calculation.")

    positive_only: list[tuple[str, int]] = []
    for col in numeric_columns:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if values.empty:
            continue
        if (values > 0).all():
            positive_only.append((col, int(values.shape[0])))

    if positive_only:
        positive_only.sort(key=lambda item: item[1], reverse=True)
        return positive_only[0][0]

    return numeric_columns[0]


def compute_log_returns(
    df: pd.DataFrame,
    *,
    price_column: str | None = None,
    date_column: str = "Date",
    output_column: str = "log_return",
) -> pd.DataFrame:
    """Compute log returns from a DataFrame containing a price column."""
    if df.empty:
        raise PreprocessingError("Input DataFrame is empty.")

    col = price_column or infer_price_column(df)
    if col not in df.columns:
        raise PreprocessingError(f"Price column not found: {col}")

    work_df = df.copy()
    if date_column in work_df.columns:
        work_df = work_df.sort_values(by=date_column).reset_index(drop=True)

    prices = pd.to_numeric(work_df[col], errors="coerce")
    if prices.isna().all():
        raise PreprocessingError(f"Price column contains no valid numeric values: {col}")

    # Log returns are defined only for positive values; non-positive observations are excluded.
    prices = prices.where(prices > 0)
    if prices.notna().sum() < 2:
        raise PreprocessingError(
            f"Not enough positive observations to compute log returns for column: {col}"
        )

    log_returns = np.log(prices / prices.shift(1))
    result = pd.DataFrame({output_column: log_returns})

    if date_column in work_df.columns:
        result.insert(0, date_column, work_df[date_column])

    result = result.dropna(subset=[output_column]).reset_index(drop=True)

    return result


def _output_filename(dataset_stem: str) -> str:
    return OUTPUT_STEM_MAP.get(dataset_stem, f"returns_{dataset_stem}.csv")


def process_all_datasets(
    *,
    raw_dir: str | Path = RAW_DATA_DIR,
    processed_dir: str | Path = PROCESSED_DATA_DIR,
    date_column: str = "Date",
) -> dict[str, pd.DataFrame]:
    """Load all raw datasets, compute log returns, and save processed CSV files."""
    processed_path = Path(processed_dir)
    processed_path.mkdir(parents=True, exist_ok=True)

    datasets = load_all_datasets(raw_dir=raw_dir, date_column=date_column)
    processed: dict[str, pd.DataFrame] = {}

    for name, df in datasets.items():
        returns_df = compute_log_returns(df, date_column=date_column)
        output_file = processed_path / _output_filename(name)
        returns_df.to_csv(output_file, index=False)
        processed[name] = returns_df

    return processed
