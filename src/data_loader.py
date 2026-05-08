"""Utilities for loading raw financial datasets from CSV files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_FILE_MAP = {
    "nifty": "nifty50.csv",
    "nifty50": "nifty50.csv",
    "btc": "btc.csv",
    "bitcoin": "btc.csv",
    "yield": "yield_curve.csv",
    "yield_curve": "yield_curve.csv",
}


class DataLoaderError(Exception):
    """Raised when dataset loading fails."""


def _normalize_yfinance_export(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    """Normalize yfinance CSV exports with extra metadata rows."""
    if df.empty:
        return df

    first_col = str(df.columns[0]).strip()
    if first_col.lower() != "price":
        return df

    marker_values = (
        df.iloc[:, 0].astype(str).str.strip().str.lower().fillna("")
        if len(df.columns) > 0
        else pd.Series(dtype=str)
    )
    if not marker_values.isin(["ticker", "date"]).any():
        return df

    cleaned = df.loc[~marker_values.isin(["ticker", "date"])].copy()
    cleaned = cleaned.rename(columns={df.columns[0]: date_column})
    return cleaned.reset_index(drop=True)


def _normalize_date_column(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    """Rename date-like columns to a canonical date column name."""
    if date_column in df.columns:
        return df

    target = date_column.lower()
    for col in df.columns:
        if str(col).strip().lower() == target:
            return df.rename(columns={col: date_column})

    return df


def _validate_csv_path(path: Path) -> None:
    if not path.exists():
        raise DataLoaderError(f"CSV file not found: {path}")
    if not path.is_file():
        raise DataLoaderError(f"Path is not a file: {path}")
    if path.suffix.lower() != ".csv":
        raise DataLoaderError(f"Expected a CSV file, got: {path.suffix}")
    if path.stat().st_size == 0:
        raise DataLoaderError(f"CSV file is empty: {path}")


def load_csv(
    file_path: str | Path,
    *,
    parse_dates: bool = True,
    date_column: str | None = "Date",
    sort_by_date: bool = True,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load a single CSV file as a pandas DataFrame."""
    path = Path(file_path)
    _validate_csv_path(path)

    kwargs = dict(read_csv_kwargs)
    kwargs.pop("parse_dates", None)

    df = pd.read_csv(path, **kwargs)
    if df.empty:
        raise DataLoaderError(f"CSV contains no rows: {path}")

    if date_column:
        df = _normalize_yfinance_export(df, date_column)
        df = _normalize_date_column(df, date_column)

    if parse_dates and date_column and date_column in df.columns:
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")
        df = df.loc[df[date_column].notna()].reset_index(drop=True)

    if sort_by_date and date_column and date_column in df.columns:
        df = df.sort_values(by=date_column).reset_index(drop=True)

    return df


def load_dataset(
    dataset_name: str,
    *,
    raw_dir: str | Path = RAW_DATA_DIR,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """Load a named dataset from the raw data directory."""
    key = dataset_name.strip().lower()
    filename = DATASET_FILE_MAP.get(key, f"{dataset_name}.csv")
    file_path = Path(raw_dir) / filename
    return load_csv(file_path, **read_csv_kwargs)


def load_all_datasets(
    *,
    raw_dir: str | Path = RAW_DATA_DIR,
    **read_csv_kwargs: Any,
) -> dict[str, pd.DataFrame]:
    """Load all CSV datasets from the raw data directory."""
    raw_path = Path(raw_dir)
    if not raw_path.exists() or not raw_path.is_dir():
        raise DataLoaderError(f"Raw data directory not found: {raw_path}")

    csv_files = sorted(raw_path.glob("*.csv"))
    if not csv_files:
        raise DataLoaderError(f"No CSV files found in: {raw_path}")

    datasets: dict[str, pd.DataFrame] = {}
    for csv_file in csv_files:
        datasets[csv_file.stem] = load_csv(csv_file, **read_csv_kwargs)

    return datasets
