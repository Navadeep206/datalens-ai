"""Shared low-level data conversion and type-checking utilities."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd


def to_native_scalar(value: Any) -> Any:
    """Convert Pandas/NumPy scalar or NA values into clean native Python primitives."""
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def df_to_clean_records(
    df: pd.DataFrame, max_rows: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Serialize DataFrame rows into dictionaries with native Python values."""
    subset = df if max_rows is None else df.head(max(0, max_rows))
    return [
        {str(col): to_native_scalar(val) for col, val in row.items()}
        for row in subset.to_dict(orient="records")
    ]


def dataframe_to_safe_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame while neutralizing spreadsheet formula cells."""
    safe_df = df.copy()

    def escape_formula(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        formula_candidate = value.lstrip(" \t\r\n")
        if value.startswith(("\t", "\r", "\n")) or formula_candidate.startswith(
            ("=", "+", "-", "@")
        ):
            return "'" + value
        return value

    for column in safe_df.columns:
        safe_df[column] = safe_df[column].map(escape_formula)
    return safe_df.to_csv(index=False).encode("utf-8")


def is_numeric_metric_series(series: pd.Series) -> bool:
    """Return True if a Series is numeric and not boolean."""
    return bool(
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    )


def quote_ident(identifier: str) -> str:
    """Safely double-quote a DuckDB table or column identifier."""
    return '"' + str(identifier).replace('"', '""') + '"'

