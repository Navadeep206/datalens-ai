"""Shared low-level data conversion and type-checking utilities."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import pandas as pd

_SQL_CLAUSE_PATTERN = re.compile(
    r"\s+\b("
    r"FROM|WHERE|GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT|OFFSET|"
    r"LEFT\s+(?:OUTER\s+)?JOIN|RIGHT\s+(?:OUTER\s+)?JOIN|"
    r"FULL\s+(?:OUTER\s+)?JOIN|INNER\s+JOIN|CROSS\s+JOIN|JOIN|"
    r"UNION\s+ALL|UNION|INTERSECT|EXCEPT"
    r")\b",
    flags=re.IGNORECASE,
)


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
    return str(safe_df.to_csv(index=False)).encode("utf-8")


def is_numeric_metric_series(series: pd.Series) -> bool:
    """Return True if a Series is numeric and not boolean."""
    return bool(
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    )


def quote_ident(identifier: str) -> str:
    """Safely double-quote a DuckDB table or column identifier."""
    return '"' + str(identifier).replace('"', '""') + '"'


def advance_sql_quoted(sql: str, start_idx: int) -> int:
    """Advance past a single- or double-quoted SQL literal/identifier."""
    quote = sql[start_idx]
    idx = start_idx + 1
    length = len(sql)
    while idx < length:
        if sql[idx] == quote and idx + 1 < length and sql[idx + 1] == quote:
            idx += 2
            continue
        if sql[idx] == quote:
            return idx + 1
        idx += 1
    return idx


def format_sql_for_display(sql: str) -> str:
    """Format single-line SQL queries onto readable clause lines without altering literals."""
    cleaned = sql.strip()
    if not cleaned or "\n" in cleaned:
        return cleaned

    out: List[str] = []
    idx = 0
    length = len(cleaned)
    paren_depth = 0
    chunk_start = 0

    def _flush_plain(end_idx: int) -> None:
        segment = cleaned[chunk_start:end_idx]
        if paren_depth == 0:
            segment = _SQL_CLAUSE_PATTERN.sub(lambda m: f"\n{m.group(1).upper()}", segment)
        out.append(segment)

    while idx < length:
        ch = cleaned[idx]
        if ch in ("'", '"'):
            _flush_plain(idx)
            lit_end = advance_sql_quoted(cleaned, idx)
            out.append(cleaned[idx:lit_end])
            idx = chunk_start = lit_end
            continue
        if ch in ("(", ")"):
            _flush_plain(idx + 1 if ch == "(" else idx)
            if ch == ")":
                out.append(")")
                paren_depth = max(0, paren_depth - 1)
            else:
                paren_depth += 1
            idx += 1
            chunk_start = idx
            continue
        idx += 1

    _flush_plain(length)
    return "".join(out).strip()

