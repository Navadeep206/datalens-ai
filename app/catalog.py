"""Data quality profiling and multi-file catalog builder for DuckDB tables."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import duckdb
import pandas as pd

from app.utils import df_to_clean_records, quote_ident

NUMERIC_TYPE_PREFIXES: Tuple[str, ...] = (
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "INT",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "FLOAT",
    "DOUBLE",
    "REAL",
    "DECIMAL",
    "NUMERIC",
)
DATE_TYPE_PREFIXES: Tuple[str, ...] = ("DATE", "TIMESTAMP")
PURE_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
YEAR_MONTH_RE = re.compile(r"^\d{4}-(?:0[1-9]|1[0-2])$")


@dataclass(frozen=True)
class NumericStats:
    """Summary statistics for a non-empty numeric column."""

    min: float
    max: float
    mean: float


@dataclass(frozen=True)
class DateRangeStats:
    """Minimum and maximum date/timestamp bounds for a temporal column."""

    min: str
    max: str


@dataclass(frozen=True)
class ColumnQuality:
    """Column-level data quality metrics."""

    name: str
    dtype: str
    missing_count: int
    missing_pct: float
    distinct_count: int
    numeric_stats: Optional[NumericStats] = None
    date_range: Optional[DateRangeStats] = None


@dataclass(frozen=True)
class DataQualityReport:
    """Dataset-level data quality summary."""

    table_name: str
    row_count: int
    column_count: int
    duplicate_row_count: int
    columns: Dict[str, ColumnQuality]

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation of the quality report."""
        return {
            "table_name": self.table_name,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "duplicate_row_count": self.duplicate_row_count,
            "columns": {
                col_name: {
                    "dtype": col.dtype,
                    "missing_count": col.missing_count,
                    "missing_pct": col.missing_pct,
                    "distinct_count": col.distinct_count,
                    "numeric_stats": (
                        {
                            "min": col.numeric_stats.min,
                            "max": col.numeric_stats.max,
                            "mean": col.numeric_stats.mean,
                        }
                        if col.numeric_stats
                        else None
                    ),
                    "date_range": (
                        {"min": col.date_range.min, "max": col.date_range.max}
                        if col.date_range
                        else None
                    ),
                }
                for col_name, col in self.columns.items()
            },
        }


@dataclass(frozen=True)
class JoinCandidate:
    """Potential join key detected across two or more tables."""

    column_name: str
    tables: List[str]
    column_types: Dict[str, str]
    type_compatible: bool


@dataclass(frozen=True)
class TableCatalogEntry:
    """Combined schema, sample rows, and data quality profile for a loaded table."""

    table_name: str
    filename: str
    row_count: int
    column_count: int
    columns: Dict[str, str]
    sample_rows: List[Dict[str, Any]]
    quality: DataQualityReport


@dataclass(frozen=True)
class DataCatalog:
    """Multi-file catalog and LLM-ready schema/quality context."""

    tables: List[TableCatalogEntry] = field(default_factory=list)
    join_keys: List[JoinCandidate] = field(default_factory=list)
    temporal_join_hints: List[str] = field(default_factory=list)
    llm_context: str = ""

    @property
    def table_count(self) -> int:
        """Return the number of cataloged tables."""
        return len(self.tables)


def _is_numeric_dtype(dtype: str) -> bool:
    """Return True if a DuckDB type string represents a numeric type."""
    normalized = dtype.strip().upper()
    base = normalized.split("(")[0].strip()
    return base in NUMERIC_TYPE_PREFIXES


def _is_temporal_dtype(dtype: str) -> bool:
    """Return True if a DuckDB type string represents a native date or timestamp."""
    normalized = dtype.strip().upper()
    return any(normalized.startswith(prefix) for prefix in DATE_TYPE_PREFIXES)


def _are_types_join_compatible(dtypes: Sequence[str]) -> bool:
    """Check whether column types across tables are compatible for SQL equality joins."""
    categories = set()
    for dtype in dtypes:
        upper = dtype.strip().upper()
        if _is_numeric_dtype(upper):
            categories.add("numeric")
        elif _is_temporal_dtype(upper):
            categories.add("temporal")
        elif "BOOL" in upper:
            categories.add("boolean")
        else:
            categories.add("string")
    return len(categories) <= 1


def _assert_table_exists(con: duckdb.DuckDBPyConnection, table_name: str) -> List[Tuple[str, str]]:
    """Verify table exists in DuckDB and return list of `(column_name, dtype)` tuples."""
    quoted_table = quote_ident(table_name)
    try:
        rows = con.execute(f"DESCRIBE {quoted_table}").fetchall()
    except duckdb.Error as exc:
        raise ValueError(f"Table '{table_name}' does not exist in DuckDB: {exc}") from exc

    if not rows:
        raise ValueError(f"Table '{table_name}' has no columns.")
    return [(str(row[0]), str(row[1])) for row in rows]


def _format_timestamp_bound(ts: pd.Timestamp) -> str:
    """Format a parsed timestamp concisely (date-only if midnight, else ISO datetime)."""
    if ts.hour == 0 and ts.minute == 0 and ts.second == 0 and ts.microsecond == 0:
        return str(ts.strftime("%Y-%m-%d"))
    return str(ts.strftime("%Y-%m-%d %H:%M:%S"))


def _infer_varchar_date_range(
    con: duckdb.DuckDBPyConnection, table_name: str, col_name: str
) -> Optional[DateRangeStats]:
    """Detect and compute min/max bounds for parseable date/timestamp VARCHAR columns."""
    quoted_table = quote_ident(table_name)
    quoted_col = quote_ident(col_name)
    sample_rows = con.execute(
        f"SELECT DISTINCT CAST({quoted_col} AS VARCHAR) AS val "
        f"FROM {quoted_table} "
        f"WHERE {quoted_col} IS NOT NULL AND TRIM(CAST({quoted_col} AS VARCHAR)) <> '' "
        f"LIMIT 500"
    ).fetchall()
    values = [str(row[0]).strip() for row in sample_rows if row[0] is not None]
    if not values:
        return None

    # Reject purely numeric IDs/amounts or pure YYYY-MM month strings unless column hints date
    if any(PURE_NUMBER_RE.match(v) for v in values):
        return None
    if all(YEAR_MONTH_RE.match(v) for v in values):
        return DateRangeStats(min=min(values), max=max(values))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(pd.Series(values), errors="coerce")

    valid_ratio = float(parsed.notna().mean())
    if valid_ratio < 0.8:
        return None

    # If the sample passed, compute bounds across the full column when small or via DuckDB/Pandas
    all_rows = con.execute(
        f"SELECT CAST({quoted_col} AS VARCHAR) FROM {quoted_table} WHERE {quoted_col} IS NOT NULL"
    ).fetchall()
    all_values = [str(row[0]).strip() for row in all_rows if row[0] is not None and str(row[0]).strip()]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        all_parsed = pd.to_datetime(pd.Series(all_values), errors="coerce").dropna()

    if all_parsed.empty:
        return None

    return DateRangeStats(
        min=_format_timestamp_bound(all_parsed.min()),
        max=_format_timestamp_bound(all_parsed.max()),
    )


def _compute_date_range(
    con: duckdb.DuckDBPyConnection, table_name: str, col_name: str, dtype: str
) -> Optional[DateRangeStats]:
    """Compute min/max date bounds for native temporal columns or parseable string dates."""
    if _is_temporal_dtype(dtype):
        row = con.execute(
            f"SELECT MIN({quote_ident(col_name)}), MAX({quote_ident(col_name)}) "
            f"FROM {quote_ident(table_name)}"
        ).fetchone()
        if row is None or row[0] is None or row[1] is None:
            return None
        return DateRangeStats(
            min=_format_timestamp_bound(pd.Timestamp(row[0])),
            max=_format_timestamp_bound(pd.Timestamp(row[1])),
        )

    if "VARCHAR" in dtype.upper() or "TEXT" in dtype.upper():
        return _infer_varchar_date_range(con, table_name, col_name)

    return None


def _compute_numeric_stats(
    con: duckdb.DuckDBPyConnection, table_name: str, col_name: str
) -> Optional[NumericStats]:
    """Compute min, max, and mean for a numeric DuckDB column."""
    quoted_col = quote_ident(col_name)
    row = con.execute(
        f"SELECT MIN({quoted_col})::DOUBLE, MAX({quoted_col})::DOUBLE, AVG({quoted_col})::DOUBLE "
        f"FROM {quote_ident(table_name)}"
    ).fetchone()
    if row is None or row[0] is None or row[1] is None or row[2] is None:
        return None
    return NumericStats(
        min=round(float(row[0]), 4),
        max=round(float(row[1]), 4),
        mean=round(float(row[2]), 4),
    )


def compute_data_quality(
    con: duckdb.DuckDBPyConnection,
    dataset: Union[Any, str],
) -> DataQualityReport:
    """Compute column-level and dataset-level quality metrics for a DuckDB table.

    Args:
        con: Active DuckDB connection.
        dataset: A `DatasetMeta` instance or a DuckDB table name string.
    """
    table_name = dataset.table_name if hasattr(dataset, "table_name") else str(dataset)
    schema = _assert_table_exists(con, table_name)
    quoted_table = quote_ident(table_name)

    count_row = con.execute(f"SELECT COUNT(*) FROM {quoted_table}").fetchone()
    row_count = int(count_row[0]) if count_row is not None else 0
    column_count = len(schema)

    if row_count == 0:
        duplicate_row_count = 0
    else:
        distinct_row = con.execute(
            f"SELECT COUNT(*) FROM (SELECT DISTINCT * FROM {quoted_table})"
        ).fetchone()
        distinct_row_count = int(distinct_row[0]) if distinct_row is not None else row_count
        duplicate_row_count = max(0, row_count - distinct_row_count)

    columns_quality: Dict[str, ColumnQuality] = {}
    for col_name, dtype in schema:
        quoted_col = quote_ident(col_name)
        col_stats = con.execute(
            f"SELECT COUNT({quoted_col}), COUNT(DISTINCT {quoted_col}) FROM {quoted_table}"
        ).fetchone()
        non_null_count = int(col_stats[0]) if col_stats is not None else 0
        distinct_count = int(col_stats[1]) if col_stats is not None else 0
        missing_count = max(0, row_count - int(non_null_count))
        missing_pct = round((missing_count / row_count) * 100.0, 2) if row_count > 0 else 0.0

        numeric_stats = (
            _compute_numeric_stats(con, table_name, col_name)
            if row_count > 0 and _is_numeric_dtype(dtype)
            else None
        )
        date_range = (
            _compute_date_range(con, table_name, col_name, dtype)
            if row_count > 0 and not _is_numeric_dtype(dtype)
            else None
        )

        columns_quality[col_name] = ColumnQuality(
            name=col_name,
            dtype=dtype,
            missing_count=missing_count,
            missing_pct=missing_pct,
            distinct_count=int(distinct_count),
            numeric_stats=numeric_stats,
            date_range=date_range,
        )

    return DataQualityReport(
        table_name=table_name,
        row_count=row_count,
        column_count=column_count,
        duplicate_row_count=duplicate_row_count,
        columns=columns_quality,
    )


def _find_join_candidates(entries: Sequence[TableCatalogEntry]) -> List[JoinCandidate]:
    """Identify shared column names across two or more tables."""
    if len(entries) < 2:
        return []

    column_locations: Dict[str, List[Tuple[str, str]]] = {}
    for entry in entries:
        for col_name, dtype in entry.columns.items():
            column_locations.setdefault(col_name, []).append((entry.table_name, dtype))

    candidates: List[JoinCandidate] = []
    for col_name, locations in sorted(column_locations.items()):
        if len(locations) < 2:
            continue
        tables = [tbl for tbl, _ in locations]
        col_types = {tbl: dtype for tbl, dtype in locations}
        candidates.append(
            JoinCandidate(
                column_name=col_name,
                tables=tables,
                column_types=col_types,
                type_compatible=_are_types_join_compatible(list(col_types.values())),
            )
        )
    return candidates


def _find_temporal_join_hints(entries: Sequence[TableCatalogEntry]) -> List[str]:
    """Detect obvious date-to-month join opportunities (e.g., YYYY-MM-DD vs YYYY-MM)."""
    if len(entries) < 2:
        return []

    month_cols: List[Tuple[str, str]] = []
    date_cols: List[Tuple[str, str]] = []
    for entry in entries:
        for col_name, col_q in entry.quality.columns.items():
            if col_q.date_range is None:
                continue
            if YEAR_MONTH_RE.match(col_q.date_range.min) and YEAR_MONTH_RE.match(col_q.date_range.max):
                month_cols.append((entry.table_name, col_name))
            elif len(col_q.date_range.min) >= 10:
                date_cols.append((entry.table_name, col_name))

    hints: List[str] = []
    for dt_table, dt_col in date_cols:
        for mo_table, mo_col in month_cols:
            if dt_table != mo_table:
                hints.append(
                    f"SUBSTR(CAST({dt_table}.{dt_col} AS VARCHAR), 1, 7) = {mo_table}.{mo_col}"
                )
    return hints


def _format_table_quality_lines(entry: TableCatalogEntry) -> List[str]:
    """Format one loaded table's schema, stats, and sample rows for LLM prompts."""
    q = entry.quality
    lines = [
        f"\nTable `{entry.table_name}` (file: {entry.filename}, "
        f"rows: {q.row_count}, cols: {q.column_count}, "
        f"duplicate_rows: {q.duplicate_row_count})"
    ]
    for col_name, col_q in q.columns.items():
        missing_str = (
            f"missing={col_q.missing_count} ({col_q.missing_pct}%)"
            if col_q.missing_count > 0
            else "missing=0"
        )
        parts = [f"{col_q.dtype}", f"distinct={col_q.distinct_count}", missing_str]
        if col_q.numeric_stats is not None:
            ns = col_q.numeric_stats
            parts.append(f"range=[{ns.min}, {ns.max}], mean={ns.mean}")
        elif col_q.date_range is not None:
            dr = col_q.date_range
            parts.append(f"date_range=[{dr.min} .. {dr.max}]")
        lines.append(f"  - {col_name}: {', '.join(parts)}")

    if entry.sample_rows:
        sample_preview = json.dumps(entry.sample_rows[:2], default=str)
        lines.append(f"  Sample rows: {sample_preview}")
    return lines


def _format_join_keys_lines(
    table_count: int,
    join_keys: Sequence[JoinCandidate],
    temporal_join_hints: Sequence[str],
) -> List[str]:
    """Format cross-table join keys and temporal join hints."""
    if table_count == 1:
        return ["\nJOIN KEYS: Single-table mode (no cross-table joins available)."]
    if not join_keys and not temporal_join_hints:
        return ["\nPOTENTIAL JOIN KEYS: No matching column names detected across tables."]

    lines = ["\nPOTENTIAL JOIN KEYS:"]
    for jk in join_keys:
        compat = "compatible" if jk.type_compatible else "type_mismatch"
        lines.append(f"  - `{jk.column_name}` across {', '.join(jk.tables)} ({compat})")
    for hint in temporal_join_hints:
        lines.append(f"  - Temporal expression: {hint}")
    return lines


def format_catalog_for_llm(
    entries: Sequence[TableCatalogEntry],
    join_keys: Sequence[JoinCandidate],
    temporal_join_hints: Sequence[str] = (),
) -> str:
    """Format a compact, grounded schema and data-quality summary for LLM prompts."""
    if not entries:
        return "No datasets are currently loaded."

    lines: List[str] = ["LOADED TABLES & DATA QUALITY:"]
    for entry in entries:
        lines.extend(_format_table_quality_lines(entry))
    lines.extend(_format_join_keys_lines(len(entries), join_keys, temporal_join_hints))
    return "\n".join(lines)


def _resolve_entry_metadata(
    con: duckdb.DuckDBPyConnection,
    item: Union[Any, str],
) -> Tuple[str, str, Dict[str, str], List[Dict[str, Any]]]:
    """Extract table metadata from either a `DatasetMeta` or a table name string."""
    if hasattr(item, "table_name") and hasattr(item, "columns"):
        return (
            str(item.table_name),
            str(getattr(item, "filename", f"{item.table_name}.csv")),
            dict(item.columns),
            list(getattr(item, "sample_rows", [])),
        )

    table_name = str(item)
    schema = _assert_table_exists(con, table_name)
    columns = {col: dtype for col, dtype in schema}
    sample_df = con.execute(f"SELECT * FROM {quote_ident(table_name)} LIMIT 3").df()
    sample_rows = df_to_clean_records(sample_df, max_rows=3)
    return table_name, f"{table_name}.csv", columns, sample_rows


def pick_primary_date_column(entry: TableCatalogEntry) -> Optional[str]:
    """Select the first full-date temporal column suitable for time-series analysis."""
    for col_name, col_q in entry.quality.columns.items():
        if col_q.date_range is not None and not YEAR_MONTH_RE.match(col_q.date_range.min):
            return col_name
    return None


def select_primary_table(
    catalog: DataCatalog, table_name: Optional[str] = None
) -> Optional[TableCatalogEntry]:
    """Select a specific catalog table or default to the largest loaded table."""
    if not catalog.tables:
        return None
    if table_name is not None:
        return next((t for t in catalog.tables if t.table_name == table_name), None)
    return max(catalog.tables, key=lambda t: t.row_count)


def build_data_catalog(
    con: duckdb.DuckDBPyConnection,
    datasets: Sequence[Union[Any, str]],
) -> DataCatalog:
    """Inspect all loaded datasets in DuckDB and build a multi-file catalog.

    Args:
        con: Active DuckDB connection containing the loaded tables.
        datasets: Sequence of `DatasetMeta` objects or DuckDB table name strings.

    Returns:
        `DataCatalog` containing per-table quality reports, potential join keys,
        and a compact `llm_context` string.
    """
    entries: List[TableCatalogEntry] = []
    for item in datasets:
        table_name, filename, columns, sample_rows = _resolve_entry_metadata(con, item)
        quality = compute_data_quality(con, table_name)
        entries.append(
            TableCatalogEntry(
                table_name=table_name,
                filename=filename,
                row_count=quality.row_count,
                column_count=quality.column_count,
                columns=columns,
                sample_rows=sample_rows,
                quality=quality,
            )
        )

    join_keys = _find_join_candidates(entries)
    temporal_hints = _find_temporal_join_hints(entries)
    llm_context = format_catalog_for_llm(entries, join_keys, temporal_hints)

    return DataCatalog(
        tables=entries,
        join_keys=join_keys,
        temporal_join_hints=temporal_hints,
        llm_context=llm_context,
    )

