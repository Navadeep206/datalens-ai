"""CSV ingestion, validation, and DuckDB registration module."""

from __future__ import annotations

import csv
import io
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import pandas as pd

from app.config import settings

SUPPORTED_ENCODINGS: Tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin1")
CANDIDATE_DELIMITERS = ",;\t|"
DEFAULT_SAMPLE_ROWS = 5


@dataclass(frozen=True)
class DatasetMeta:
    """Metadata describing an ingested and DuckDB-registered dataset."""

    table_name: str
    filename: str
    row_count: int
    column_count: int
    columns: Dict[str, str]
    sample_rows: List[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "table_name": self.table_name,
            "filename": self.filename,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "columns": dict(self.columns),
            "sample_rows": list(self.sample_rows),
            "warnings": list(self.warnings),
        }


@dataclass
class BatchIngestionResult:
    """Aggregated outcome from loading multiple CSV inputs in a single pass."""

    datasets: List[DatasetMeta] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def success_count(self) -> int:
        """Number of files successfully ingested."""
        return len(self.datasets)

    @property
    def error_count(self) -> int:
        """Number of files that failed validation or parsing."""
        return len(self.errors)

    @property
    def has_errors(self) -> bool:
        """Return True if at least one file in the batch failed."""
        return bool(self.errors)


def sanitize_identifier(raw_name: Any, fallback: str = "col", digit_prefix: str = "col") -> str:
    """Convert an arbitrary label into a safe lowercase SQL snake_case identifier."""
    text = str(raw_name).strip() if raw_name is not None else ""
    if not text:
        return fallback

    # Split camelCase / PascalCase boundaries before lowercasing
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")

    if not text:
        return fallback

    if text[0].isdigit():
        text = f"{digit_prefix}_{text}"

    return text


def sanitize_table_name(filename: str) -> str:
    """Derive a safe SQL table name from a CSV filename."""
    stem = Path(filename).stem if filename else ""
    return sanitize_identifier(stem, fallback="dataset", digit_prefix="tbl")


def sanitize_columns(columns: Iterable[Any]) -> List[str]:
    """Sanitize and deduplicate a sequence of DataFrame column names."""
    seen: Dict[str, int] = {}
    sanitized: List[str] = []

    for idx, raw_col in enumerate(columns, start=1):
        base = sanitize_identifier(raw_col, fallback=f"col_{idx}", digit_prefix="col")
        candidate = base
        if candidate in seen:
            suffix = seen[candidate] + 1
            while f"{base}_{suffix}" in seen:
                suffix += 1
            seen[base] = suffix
            candidate = f"{base}_{suffix}"
        seen[candidate] = 1
        sanitized.append(candidate)

    return sanitized


def _extract_filename(file_input: Any, explicit_filename: Optional[str]) -> Tuple[str, bool]:
    """Resolve display/validation filename and whether an extension check applies."""
    if explicit_filename is not None:
        cleaned = Path(explicit_filename).name.strip()
        if not cleaned:
            raise ValueError("Provided filename cannot be empty.")
        return cleaned, True

    if isinstance(file_input, (str, Path)):
        return Path(file_input).name, True

    inferred_name = getattr(file_input, "name", None)
    if isinstance(inferred_name, str) and inferred_name.strip():
        return Path(inferred_name).name, True

    return "uploaded.csv", False


def _validate_csv_extension(filename: str) -> None:
    """Ensure the provided filename has a `.csv` extension."""
    if Path(filename).suffix.lower() != ".csv":
        raise ValueError(
            f"Unsupported file type for '{filename}'. Only '.csv' files are supported."
        )


def _read_raw_bytes(file_input: Any, max_bytes: int, filename: str) -> bytes:
    """Read raw bytes from a path or file-like object while enforcing max size."""
    if isinstance(file_input, (str, Path)):
        path = Path(file_input)
        if not path.exists() or not path.is_file():
            raise ValueError(f"CSV file not found: '{path}'.")

        file_size = path.stat().st_size
        if file_size == 0:
            raise ValueError(f"CSV file '{filename}' is empty (0 bytes).")
        if file_size > max_bytes:
            max_mb = max_bytes / (1024 * 1024)
            raise ValueError(
                f"CSV file '{filename}' exceeds the maximum upload size of {max_mb:.0f} MB."
            )
        return path.read_bytes()

    if not hasattr(file_input, "read"):
        raise ValueError(
            f"Unsupported input type for '{filename}': expected a file path or file-like object."
        )

    declared_size = getattr(file_input, "size", None)
    if isinstance(declared_size, int) and declared_size > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ValueError(
            f"CSV file '{filename}' exceeds the maximum upload size of {max_mb:.0f} MB."
        )

    if hasattr(file_input, "seekable") and file_input.seekable():
        file_input.seek(0)

    content = file_input.read(max_bytes + 1)
    if isinstance(content, str):
        raw_bytes = content.encode("utf-8")
    elif isinstance(content, (bytes, bytearray)):
        raw_bytes = bytes(content)
    else:
        raise ValueError(f"Unable to read bytes from '{filename}'.")

    if not raw_bytes:
        raise ValueError(f"CSV file '{filename}' is empty (0 bytes).")
    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ValueError(
            f"CSV file '{filename}' exceeds the maximum upload size of {max_mb:.0f} MB."
        )

    return raw_bytes


def _decode_csv_bytes(raw_bytes: bytes, filename: str) -> Tuple[str, Optional[str]]:
    """Decode CSV bytes using common encodings and reject binary content."""
    if b"\x00" in raw_bytes:
        raise ValueError(
            f"CSV file '{filename}' appears to be binary or contains null bytes."
        )

    for encoding in SUPPORTED_ENCODINGS:
        try:
            text = raw_bytes.decode(encoding)
            if not text.strip():
                raise ValueError(f"CSV file '{filename}' contains only whitespace.")
            warning = (
                f"Decoded '{filename}' using fallback encoding '{encoding}'."
                if encoding not in ("utf-8-sig", "utf-8")
                else None
            )
            return text, warning
        except UnicodeDecodeError:
            continue

    raise ValueError(
        f"Unable to decode '{filename}' with supported encodings: {', '.join(SUPPORTED_ENCODINGS)}."
    )


def _detect_delimiter(text: str) -> str:
    """Detect the CSV delimiter from the leading non-empty lines, defaulting to comma."""
    sample_lines = [line for line in text.splitlines()[:20] if line.strip()]
    sample = "\n".join(sample_lines)
    if not sample:
        return ","

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=CANDIDATE_DELIMITERS)
        return dialect.delimiter
    except csv.Error:
        for delim in CANDIDATE_DELIMITERS:
            counts = [line.count(delim) for line in sample_lines]
            if counts[0] > 0 and all(count == counts[0] for count in counts):
                return delim
        return ","


def _parse_csv_text(text: str, delimiter: str, filename: str) -> pd.DataFrame:
    """Parse decoded CSV text into a validated, non-empty Pandas DataFrame."""
    try:
        df = pd.read_csv(io.StringIO(text), sep=delimiter)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file '{filename}' contains no columns or data.") from exc
    except (pd.errors.ParserError, csv.Error, ValueError) as exc:
        raise ValueError(f"Failed to parse CSV file '{filename}': {exc}") from exc

    if df.shape[1] == 0:
        raise ValueError(f"CSV file '{filename}' contains 0 columns.")
    if df.shape[0] == 0:
        raise ValueError(f"CSV file '{filename}' contains a header but 0 data rows.")

    df = df.dropna(how="all")
    if df.empty:
        raise ValueError(f"CSV file '{filename}' contains only blank rows.")

    return df


def _to_python_scalar(value: Any) -> Any:
    """Convert Pandas/NumPy scalar values into clean Python primitives."""
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _extract_sample_rows(df: pd.DataFrame, sample_size: int) -> List[Dict[str, Any]]:
    """Return up to `sample_size` rows as dictionaries with native Python values."""
    head_df = df.head(max(0, sample_size))
    return [
        {col: _to_python_scalar(val) for col, val in row.items()}
        for row in head_df.to_dict(orient="records")
    ]


def _register_dataframe_in_duckdb(
    con: duckdb.DuckDBPyConnection, table_name: str, df: pd.DataFrame
) -> Dict[str, str]:
    """Register a DataFrame as a DuckDB table and return column name -> DuckDB type."""
    temp_view = f"__tmp_ingest_{uuid.uuid4().hex}"
    con.register(temp_view, df)
    try:
        con.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM "{temp_view}"')
    finally:
        con.unregister(temp_view)

    schema_rows = con.execute(f'DESCRIBE "{table_name}"').fetchall()
    return {str(row[0]): str(row[1]) for row in schema_rows}


def ingest_csv(
    con: duckdb.DuckDBPyConnection,
    file_input: Any,
    filename: Optional[str] = None,
    table_name: Optional[str] = None,
    max_upload_mb: Optional[int] = None,
    sample_size: int = DEFAULT_SAMPLE_ROWS,
) -> DatasetMeta:
    """Validate, sanitize, and load a single CSV input into DuckDB.

    Args:
        con: Active DuckDB connection where the table will be created.
        file_input: File path (`str` or `Path`), file-like object, or Streamlit `UploadedFile`.
        filename: Optional explicit filename override (recommended for unnamed streams).
        table_name: Optional explicit target SQL table name (sanitized before use).
        max_upload_mb: Optional max file size override in megabytes.
        sample_size: Number of sample rows to include in `DatasetMeta`.

    Returns:
        `DatasetMeta` describing the registered table.

    Raises:
        ValueError: If validation, decoding, or CSV parsing fails.
    """
    resolved_filename, should_check_ext = _extract_filename(file_input, filename)
    if should_check_ext:
        _validate_csv_extension(resolved_filename)

    effective_max_mb = max_upload_mb if max_upload_mb is not None else settings.max_upload_mb
    if effective_max_mb < 1:
        raise ValueError(f"max_upload_mb must be >= 1, got {effective_max_mb}.")
    max_bytes = effective_max_mb * 1024 * 1024

    raw_bytes = _read_raw_bytes(file_input, max_bytes=max_bytes, filename=resolved_filename)
    text, encoding_warning = _decode_csv_bytes(raw_bytes, filename=resolved_filename)
    delimiter = _detect_delimiter(text)
    df = _parse_csv_text(text, delimiter=delimiter, filename=resolved_filename)

    df = df.copy()
    df.columns = sanitize_columns(df.columns)

    resolved_table_name = (
        sanitize_identifier(table_name, fallback="dataset", digit_prefix="tbl")
        if table_name is not None
        else sanitize_table_name(resolved_filename)
    )

    columns_schema = _register_dataframe_in_duckdb(con, resolved_table_name, df)
    sample_rows = _extract_sample_rows(df, sample_size=sample_size)
    warnings = [encoding_warning] if encoding_warning else []

    return DatasetMeta(
        table_name=resolved_table_name,
        filename=resolved_filename,
        row_count=int(df.shape[0]),
        column_count=int(df.shape[1]),
        columns=columns_schema,
        sample_rows=sample_rows,
        warnings=warnings,
    )


def _unpack_batch_item(item: Any) -> Tuple[Any, Optional[str]]:
    """Normalize a batch entry into `(file_input, optional_filename)`."""
    if isinstance(item, tuple) and len(item) == 2:
        return item[0], item[1]
    return item, None


def _deduplicate_table_name(desired_name: str, used_names: set) -> Tuple[str, bool]:
    """Ensure table names within a batch do not silently overwrite each other."""
    if desired_name not in used_names:
        return desired_name, False
    suffix = 2
    while f"{desired_name}_{suffix}" in used_names:
        suffix += 1
    return f"{desired_name}_{suffix}", True


def load_multiple_csvs(
    con: duckdb.DuckDBPyConnection,
    files: Sequence[Any],
    max_upload_mb: Optional[int] = None,
    sample_size: int = DEFAULT_SAMPLE_ROWS,
) -> BatchIngestionResult:
    """Validate and ingest multiple CSV files in one pass without aborting on single errors.

    Each item in `files` may be a path, file-like object, Streamlit `UploadedFile`,
    or a `(file_input, filename)` tuple.
    """
    result = BatchIngestionResult()
    used_tables: set = set()

    for idx, item in enumerate(files, start=1):
        file_input, explicit_filename = _unpack_batch_item(item)
        try:
            display_name, _ = _extract_filename(file_input, explicit_filename)
        except ValueError as exc:
            result.errors[f"file_{idx}"] = str(exc)
            continue

        desired_table = sanitize_table_name(display_name)
        target_table, was_renamed = _deduplicate_table_name(desired_table, used_tables)

        try:
            meta = ingest_csv(
                con=con,
                file_input=file_input,
                filename=explicit_filename,
                table_name=target_table,
                max_upload_mb=max_upload_mb,
                sample_size=sample_size,
            )
        except ValueError as exc:
            error_key = display_name if display_name not in result.errors else f"{display_name}_{idx}"
            result.errors[error_key] = str(exc)
            continue

        used_tables.add(meta.table_name)
        if was_renamed:
            rename_warning = (
                f"Table name collision for '{display_name}'; registered as '{meta.table_name}'."
            )
            meta.warnings.append(rename_warning)

        result.datasets.append(meta)
        result.warnings.extend(meta.warnings)

    return result


from app.catalog import (  # noqa: E402
    ColumnQuality,
    DataCatalog,
    DataQualityReport,
    DateRangeStats,
    JoinCandidate,
    NumericStats,
    TableCatalogEntry,
    build_data_catalog,
    compute_data_quality,
    format_catalog_for_llm,
)

__all__ = [
    "BatchIngestionResult",
    "ColumnQuality",
    "DataCatalog",
    "DataQualityReport",
    "DatasetMeta",
    "DateRangeStats",
    "JoinCandidate",
    "NumericStats",
    "TableCatalogEntry",
    "build_data_catalog",
    "compute_data_quality",
    "format_catalog_for_llm",
    "ingest_csv",
    "load_multiple_csvs",
    "sanitize_columns",
    "sanitize_identifier",
    "sanitize_table_name",
]

