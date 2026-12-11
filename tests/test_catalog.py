"""Unit tests for data quality profiling and multi-file catalog generation."""

from __future__ import annotations

import io
from pathlib import Path

import duckdb
import pytest

from app.ingestion import (
    DataCatalog,
    DataQualityReport,
    build_data_catalog,
    compute_data_quality,
    ingest_csv,
    load_multiple_csvs,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_compute_data_quality_on_sales_data() -> None:
    con = duckdb.connect(":memory:")
    meta = ingest_csv(con, PROJECT_ROOT / "data" / "sales_data.csv")

    report = compute_data_quality(con, meta)

    assert isinstance(report, DataQualityReport)
    assert report.table_name == "sales_data"
    assert report.row_count == 210
    assert report.column_count == 10
    assert report.duplicate_row_count == 0

    assert report.columns["region"].distinct_count == 5
    assert report.columns["region"].missing_count == 0
    assert report.columns["region"].missing_pct == 0.0
    assert report.columns["region"].numeric_stats is None
    assert report.columns["region"].date_range is None

    rev_stats = report.columns["revenue"].numeric_stats
    assert rev_stats is not None
    assert rev_stats.min == -6000.0
    assert rev_stats.max == 239400.0
    assert rev_stats.mean > 0

    date_range = report.columns["order_date"].date_range
    assert date_range is not None
    assert date_range.min == "2025-12-02"
    assert date_range.max == "2026-11-30"


def test_compute_data_quality_missing_duplicates_and_edge_cases() -> None:
    con = duckdb.connect(":memory:")

    # Duplicate rows, missing values, all-null column, and native DATE column
    con.execute(
        """
        CREATE TABLE "order" (
            id INTEGER,
            "group" VARCHAR,
            amount DOUBLE,
            empty_col VARCHAR,
            created_at DATE
        );
        INSERT INTO "order" VALUES
            (1, 'A', 10.0, NULL, DATE '2026-01-01'),
            (1, 'A', 10.0, NULL, DATE '2026-01-01'),
            (2, NULL, NULL, NULL, DATE '2026-01-15'),
            (3, 'B', 30.0, NULL, NULL);
        """
    )

    report = compute_data_quality(con, "order")
    assert report.row_count == 4
    assert report.column_count == 5
    assert report.duplicate_row_count == 1

    assert report.columns["group"].missing_count == 1
    assert report.columns["group"].missing_pct == 25.0
    assert report.columns["group"].distinct_count == 2

    assert report.columns["amount"].numeric_stats is not None
    assert report.columns["amount"].numeric_stats.min == 10.0
    assert report.columns["amount"].numeric_stats.max == 30.0

    assert report.columns["empty_col"].missing_count == 4
    assert report.columns["empty_col"].missing_pct == 100.0
    assert report.columns["empty_col"].distinct_count == 0
    assert report.columns["empty_col"].date_range is None

    assert report.columns["created_at"].date_range is not None
    assert report.columns["created_at"].date_range.min == "2026-01-01"
    assert report.columns["created_at"].date_range.max == "2026-01-15"

    # 1-row table
    con.execute("CREATE TABLE one_row AS SELECT 42 AS val, 'x' AS label")
    one_row_report = compute_data_quality(con, "one_row")
    assert one_row_report.row_count == 1
    assert one_row_report.duplicate_row_count == 0
    assert one_row_report.columns["val"].numeric_stats is not None
    assert one_row_report.columns["val"].numeric_stats.min == 42.0
    assert one_row_report.columns["val"].numeric_stats.max == 42.0
    assert one_row_report.columns["val"].numeric_stats.mean == 42.0

    # 0-row table
    con.execute("CREATE TABLE empty_tbl (id INTEGER, name VARCHAR)")
    empty_report = compute_data_quality(con, "empty_tbl")
    assert empty_report.row_count == 0
    assert empty_report.duplicate_row_count == 0
    assert empty_report.columns["id"].missing_pct == 0.0
    assert empty_report.columns["id"].numeric_stats is None


def test_build_data_catalog_multi_file_and_single_file_modes() -> None:
    con = duckdb.connect(":memory:")
    batch = load_multiple_csvs(
        con,
        [
            PROJECT_ROOT / "data" / "sales_data.csv",
            PROJECT_ROOT / "data" / "regional_targets.csv",
        ],
    )

    # Multi-file mode with DatasetMeta objects
    catalog = build_data_catalog(con, batch.datasets)
    assert isinstance(catalog, DataCatalog)
    assert catalog.table_count == 2
    assert len(catalog.join_keys) == 1
    assert catalog.join_keys[0].column_name == "region"
    assert catalog.join_keys[0].tables == ["sales_data", "regional_targets"]
    assert catalog.join_keys[0].type_compatible is True
    assert any("order_date" in hint and "month" in hint for hint in catalog.temporal_join_hints)

    assert "Table `sales_data`" in catalog.llm_context
    assert "Table `regional_targets`" in catalog.llm_context
    assert "POTENTIAL JOIN KEYS:" in catalog.llm_context
    assert "`region`" in catalog.llm_context

    # Single-file mode using plain table name string
    single_catalog = build_data_catalog(con, ["sales_data"])
    assert single_catalog.table_count == 1
    assert single_catalog.join_keys == []
    assert "Single-table mode" in single_catalog.llm_context

    # Empty dataset sequence
    empty_catalog = build_data_catalog(con, [])
    assert empty_catalog.table_count == 0
    assert "No datasets are currently loaded" in empty_catalog.llm_context


def test_build_data_catalog_type_mismatch_and_missing_table_errors() -> None:
    con = duckdb.connect(":memory:")
    ingest_csv(con, io.BytesIO(b"customer_id,amount\n101,50\n"), filename="a.csv")
    ingest_csv(con, io.BytesIO(b"customer_id,name\nCUST-101,Alice\n"), filename="b.csv")

    catalog = build_data_catalog(con, ["a", "b"])
    assert len(catalog.join_keys) == 1
    assert catalog.join_keys[0].column_name == "customer_id"
    assert catalog.join_keys[0].type_compatible is False
    assert "type_mismatch" in catalog.llm_context

    with pytest.raises(ValueError, match="does not exist"):
        compute_data_quality(con, "nonexistent_table")

