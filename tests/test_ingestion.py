"""Unit tests for CSV ingestion, validation, and DuckDB registration."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import duckdb
import pytest

from app.ingestion import (
    DatasetMeta,
    ingest_csv,
    load_multiple_csvs,
    sanitize_columns,
    sanitize_identifier,
    sanitize_table_name,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class DummyUploadedFile(io.BytesIO):
    """Minimal Streamlit UploadedFile stand-in with `.name` and `.size` attributes."""

    def __init__(self, data: bytes, name: str, size: Optional[int] = None) -> None:
        super().__init__(data)
        self.name = name
        self.size = len(data) if size is None else size


def test_sanitize_identifier_and_columns() -> None:
    assert sanitize_identifier("OrderDate") == "order_date"
    assert sanitize_identifier("Unit Price ($)") == "unit_price"
    assert sanitize_identifier("2026_Revenue") == "col_2026_revenue"
    assert sanitize_identifier("$$$", fallback="missing") == "missing"
    assert sanitize_table_name("2026-Sales Report.CSV") == "tbl_2026_sales_report"

    cols = sanitize_columns(["Total ($)", "total", "Total %", "2026Value", "   "])
    assert cols == ["total", "total_2", "total_3", "col_2026_value", "col_5"]


def test_ingest_sample_csv_files_from_disk() -> None:
    con = duckdb.connect(":memory:")
    sales_path = PROJECT_ROOT / "data" / "sales_data.csv"

    meta = ingest_csv(con, sales_path)

    assert isinstance(meta, DatasetMeta)
    assert meta.table_name == "sales_data"
    assert meta.filename == "sales_data.csv"
    assert meta.row_count == 210
    assert meta.column_count == 10
    assert set(meta.columns.keys()) == {
        "order_id",
        "order_date",
        "region",
        "category",
        "product",
        "customer_id",
        "units_sold",
        "unit_price",
        "discount_pct",
        "revenue",
    }
    assert len(meta.sample_rows) == 5
    db_count = con.execute("SELECT COUNT(*) FROM sales_data").fetchone()[0]
    assert db_count == 210


def test_ingest_uploaded_file_sanitizes_headers_and_registers_duckdb() -> None:
    con = duckdb.connect(":memory:")
    csv_bytes = (
        b"Order ID,OrderDate,2026 Total ($),2026 total (%)\n"
        b"1,2026-01-10,100.5,10\n"
        b"2,2026-01-11,,20\n"
    )
    uploaded = DummyUploadedFile(csv_bytes, name="Q1-Sales Report.csv")

    meta = ingest_csv(con, uploaded)

    assert meta.table_name == "q1_sales_report"
    assert meta.row_count == 2
    assert list(meta.columns.keys()) == [
        "order_id",
        "order_date",
        "col_2026_total",
        "col_2026_total_2",
    ]
    assert meta.sample_rows[1]["col_2026_total"] is None
    result = con.execute("SELECT SUM(col_2026_total_2) FROM q1_sales_report").fetchone()[0]
    assert result == 30


def test_ingest_supports_encodings_and_delimiters() -> None:
    con = duckdb.connect(":memory:")

    # UTF-8 BOM with semicolon delimiter
    bom_stream = io.BytesIO("\ufeffcity;sales\nMünchen;1200\nZurich;950\n".encode("utf-8"))
    meta_bom = ingest_csv(con, bom_stream, filename="euro_sales.csv")
    assert meta_bom.row_count == 2
    assert list(meta_bom.columns.keys()) == ["city", "sales"]
    assert meta_bom.warnings == []

    # cp1252 fallback encoding with tab delimiter
    cp1252_bytes = "customer\tnotes\nAlice\tCafé\nBob\tRésumé\n".encode("cp1252")
    meta_cp = ingest_csv(con, io.BytesIO(cp1252_bytes), filename="notes.csv")
    assert meta_cp.row_count == 2
    assert any("fallback encoding" in w for w in meta_cp.warnings)

    # Single-column CSV fallback
    single_col = io.StringIO("region\nNorth\nSouth\n")
    meta_single = ingest_csv(con, single_col, filename="regions.csv")
    assert meta_single.column_count == 1
    assert meta_single.row_count == 2


def test_ingest_validation_errors() -> None:
    con = duckdb.connect(":memory:")

    # Non-CSV extension
    with pytest.raises(ValueError, match="Only '.csv' files are supported"):
        ingest_csv(con, io.BytesIO(b"a,b\n1,2\n"), filename="report.xlsx")

    # Exceeds MAX_UPLOAD_MB
    oversized = DummyUploadedFile(b"a,b\n1,2\n", name="big.csv", size=2 * 1024 * 1024)
    with pytest.raises(ValueError, match="exceeds the maximum upload size"):
        ingest_csv(con, oversized, max_upload_mb=1)

    # Actual payload exceeds max_upload_mb without .size attribute
    big_stream = io.BytesIO(b"a,b\n" + b"1,2\n" * (300 * 1024))
    with pytest.raises(ValueError, match="exceeds the maximum upload size"):
        ingest_csv(con, big_stream, filename="big_stream.csv", max_upload_mb=1)

    # Empty file
    with pytest.raises(ValueError, match="empty"):
        ingest_csv(con, io.BytesIO(b""), filename="empty.csv")

    # Whitespace-only file
    with pytest.raises(ValueError, match="whitespace"):
        ingest_csv(con, io.BytesIO(b"   \n  \n"), filename="blank.csv")

    # Header only (0 data rows)
    with pytest.raises(ValueError, match="0 data rows"):
        ingest_csv(con, io.BytesIO(b"col_a,col_b\n"), filename="header_only.csv")

    # Blank rows only
    with pytest.raises(ValueError, match="only blank rows"):
        ingest_csv(con, io.BytesIO(b"col_a,col_b\n,\n,\n"), filename="nan_rows.csv")

    # Binary content with null bytes
    with pytest.raises(ValueError, match="binary"):
        ingest_csv(con, io.BytesIO(b"\x00\x01\x02\x03"), filename="binary.csv")

    # Missing path on disk
    with pytest.raises(ValueError, match="not found"):
        ingest_csv(con, PROJECT_ROOT / "data" / "does_not_exist.csv")


def test_ingest_temporary_files_including_zero_column_and_oversized(tmp_path: Path) -> None:
    con = duckdb.connect(":memory:")

    valid_file = tmp_path / "metrics.csv"
    valid_file.write_text("region,revenue\nNorth,1200\nSouth,850\n", encoding="utf-8")
    meta = ingest_csv(con, valid_file)
    assert meta.table_name == "metrics"
    assert meta.row_count == 2

    empty_file = tmp_path / "empty.csv"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        ingest_csv(con, empty_file)

    zero_col_file = tmp_path / "zero_cols.csv"
    zero_col_file.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="whitespace|0 columns|no columns"):
        ingest_csv(con, zero_col_file)

    oversized_file = tmp_path / "oversized.csv"
    oversized_file.write_bytes(b"a,b\n" + b"1,2\n" * (300 * 1024))
    with pytest.raises(ValueError, match="exceeds the maximum upload size"):
        ingest_csv(con, oversized_file, max_upload_mb=1)


def test_load_multiple_csvs_partial_failure_and_table_dedup() -> None:
    con = duckdb.connect(":memory:")
    sales_path = PROJECT_ROOT / "data" / "sales_data.csv"
    targets_path = PROJECT_ROOT / "data" / "regional_targets.csv"
    colliding_sales = DummyUploadedFile(b"id,val\n1,10\n", name="sales-data.csv")
    invalid_file = DummyUploadedFile(b"", name="broken.csv")
    bad_ext = (io.BytesIO(b"x"), "bad.txt")

    batch = load_multiple_csvs(
        con,
        [sales_path, targets_path, colliding_sales, invalid_file, bad_ext],
    )

    assert batch.success_count == 3
    assert batch.error_count == 2
    assert batch.has_errors is True
    assert [d.table_name for d in batch.datasets] == [
        "sales_data",
        "regional_targets",
        "sales_data_2",
    ]
    assert "broken.csv" in batch.errors
    assert "bad.txt" in batch.errors
    assert any("collision" in w.lower() for w in batch.warnings)

    # Confirm multi-table SQL join works across the loaded tables
    joined_count = con.execute(
        """
        SELECT COUNT(*)
        FROM sales_data s
        JOIN regional_targets t
          ON s.region = t.region
         AND SUBSTR(s.order_date, 1, 7) = t.month
        """
    ).fetchone()[0]
    assert joined_count == 210
