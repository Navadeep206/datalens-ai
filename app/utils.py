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


def is_numeric_metric_series(series: pd.Series) -> bool:
    """Return True if a Series is numeric and not boolean."""
    return bool(
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    )

