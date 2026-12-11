"""Unit tests for numeric and time-series anomaly detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.anomalies import (
    AnomalyReport,
    detect_numeric_anomalies,
    detect_timeseries_anomalies,
    run_anomaly_scan,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_detect_numeric_anomalies_iqr_and_zscore_on_sales_data() -> None:
    df = pd.read_csv(PROJECT_ROOT / "data" / "sales_data.csv")

    iqr_findings = detect_numeric_anomalies(df, method="iqr")
    assert len(iqr_findings) > 0
    flagged_orders = {f.context.get("order_id") for f in iqr_findings}

    # Key injected anomalies in sales_data.csv should be caught with clear explanations
    assert "ORD-1156" in flagged_orders  # 180 units / $239,400 revenue spike
    assert "ORD-1114" in flagged_orders  # 0.85 discount_pct
    assert "ORD-1179" in flagged_orders  # $49,500 revenue outlier

    spike = next(
        f for f in iqr_findings if f.context.get("order_id") == "ORD-1156" and f.column == "revenue"
    )
    assert spike.severity == "high"
    assert "upper IQR fence" in spike.reason
    assert "239,400.00" in spike.reason

    # Z-score method also flags extreme spikes
    z_findings = detect_numeric_anomalies(df, columns=["revenue", "discount_pct"], method="zscore")
    z_orders = {f.context.get("order_id") for f in z_findings}
    assert "ORD-1156" in z_orders
    assert "ORD-1114" in z_orders
    assert all("z-score" in f.reason for f in z_findings)

    # Synthetic numeric spikes and drops with both IQR and z-score
    synth = pd.DataFrame(
        {"metric": [100.0, 102.0, 98.0, 101.0, 99.0, 100.5, 99.5, 101.5, 5000.0, -2500.0]}
    )
    iqr_synth = detect_numeric_anomalies(synth, method="iqr")
    assert {f.value for f in iqr_synth} == {5000.0, -2500.0}
    z_synth = detect_numeric_anomalies(synth, method="zscore", z_threshold=2.0)
    assert len(z_synth) >= 1 and 5000.0 in {f.value for f in z_synth}


def test_detect_numeric_anomalies_id_exclusion_and_edge_cases() -> None:
    # ID columns should be skipped unless explicitly requested
    df_ids = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 9999],
            "customer_id": [10, 11, 12, 13, 14, 99999],
            "amount": [100.0, 102.0, 99.0, 101.0, 98.0, 100.5],
        }
    )
    assert detect_numeric_anomalies(df_ids, method="iqr") == []
    explicit_id_findings = detect_numeric_anomalies(df_ids, columns=["customer_id"], method="iqr")
    assert len(explicit_id_findings) == 1
    assert explicit_id_findings[0].value == 99999.0

    # Small datasets (< 4 non-null rows), zero variance, and NaNs must not crash
    small_df = pd.DataFrame({"val": [1.0, 2.0, 100.0]})
    assert detect_numeric_anomalies(small_df, method="iqr") == []
    assert detect_numeric_anomalies(small_df, method="zscore") == []

    const_df = pd.DataFrame({"val": [5.0, 5.0, 5.0, 5.0, np.nan]})
    assert detect_numeric_anomalies(const_df, method="iqr") == []
    assert detect_numeric_anomalies(const_df, method="zscore") == []

    empty_df = pd.DataFrame({"val": pd.Series(dtype="float64")})
    assert detect_numeric_anomalies(empty_df) == []


def test_detect_timeseries_anomalies_spikes_and_drops() -> None:
    sales_df = pd.read_csv(PROJECT_ROOT / "data" / "sales_data.csv")
    monthly_findings = detect_timeseries_anomalies(
        sales_df, date_col="order_date", value_col="revenue", freq="M", z_threshold=2.0
    )
    assert len(monthly_findings) >= 1
    assert monthly_findings[0].period == "2026-09"
    assert monthly_findings[0].direction == "spike"
    assert "2026-09" in monthly_findings[0].reason

    # Synthetic daily series with a sharp drop
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    values = [100.0, 102.0, 98.0, 101.0, 99.0, 100.0, 10.0, 101.0, 99.0, 100.0]
    ts_df = pd.DataFrame({"dt": dates, "metric": values})

    daily_findings = detect_timeseries_anomalies(
        ts_df, date_col="dt", value_col="metric", freq="D", z_threshold=2.0
    )
    assert len(daily_findings) == 1
    assert daily_findings[0].period == "2026-01-07"
    assert daily_findings[0].direction == "drop"
    assert daily_findings[0].pct_deviation is not None and daily_findings[0].pct_deviation < 0


def test_run_anomaly_scan_unified_report() -> None:
    df = pd.read_csv(PROJECT_ROOT / "data" / "sales_data.csv")

    report = run_anomaly_scan(df, date_col="order_date", method="iqr")
    assert isinstance(report, AnomalyReport)
    assert report.summary["total_anomalies"] == (
        report.summary["numeric_anomalies"] + report.summary["timeseries_anomalies"]
    )
    assert report.summary["numeric_anomalies"] > 0
    assert report.summary["timeseries_anomalies"] >= 1
    assert report.summary["value_col"] == "revenue"
    assert not report.anomalies_df.empty
    assert {"anomaly_type", "target", "record_or_period", "value", "method", "severity", "reason"}.issubset(
        report.anomalies_df.columns
    )
    assert "order_id" in report.anomalies_df.columns
    assert len(report.explanations) == report.summary["total_anomalies"]

    # Without date_col, skips time-series scan cleanly
    numeric_only = run_anomaly_scan(df, method="zscore")
    assert numeric_only.summary["timeseries_anomalies"] == 0
    assert numeric_only.summary["freq"] is None


def test_anomaly_validation_errors() -> None:
    df = pd.DataFrame({"dt": ["2026-01-01"], "cat": ["A"], "val": [10.0]})

    with pytest.raises(ValueError, match="not found"):
        detect_numeric_anomalies(df, columns=["missing"])

    with pytest.raises(ValueError, match="not numeric"):
        detect_numeric_anomalies(df, columns=["cat"])

    with pytest.raises(ValueError, match="Unsupported anomaly detection method"):
        detect_numeric_anomalies(df, method="invalid")

    with pytest.raises(ValueError, match="not found"):
        detect_timeseries_anomalies(df, date_col="missing_dt", value_col="val")

    with pytest.raises(ValueError, match="Unsupported frequency"):
        detect_timeseries_anomalies(df, date_col="dt", value_col="val", freq="Q")

    bad_dates = pd.DataFrame({"dt": ["not-a-date", "also-bad"], "val": [10.0, 20.0]})
    with pytest.raises(ValueError, match="could not be parsed"):
        detect_timeseries_anomalies(bad_dates, date_col="dt", value_col="val")


def test_detect_numeric_anomalies_preserves_string_index() -> None:
    df = pd.DataFrame(
        {"val": [10.0, 11.0, 9.5, 10.5, 10.0, 999.0]},
        index=["row_a", "row_b", "row_c", "row_d", "row_e", "row_spike"],
    )
    findings = detect_numeric_anomalies(df, method="iqr")
    assert len(findings) == 1
    assert findings[0].row_index == "row_spike"
