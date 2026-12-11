"""Unit tests for Plotly chart builder and Streamlit UI / export helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from app.charts import build_chart, build_chart_safe
from app.main import (
    _fetch_full_result_df,
    build_session_markdown_report,
    get_sample_data_paths,
    run_manual_anomaly_scan_turn,
)
from app.query_engine import create_safe_connection
from app.session_manager import load_datasets_into_session
from app.utils import dataframe_to_safe_csv_bytes

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("chart_type", ["bar", "line", "scatter", "pie", "area", "box", "histogram"])
def test_build_chart_supported_types(chart_type: str) -> None:
    df = pd.DataFrame(
        {
            "region": ["North", "South", "East", "West"],
            "revenue": [100.0, 40.0, 70.0, 85.0],
            "segment": ["Enterprise", "SMB", "Enterprise", "SMB"],
        }
    )
    spec = {
        "type": chart_type,
        "x": "REGION",
        "y": "Revenue" if chart_type != "histogram" else None,
        "color": "segment",
        "title": f"{chart_type.title()} Chart",
    }
    fig = build_chart(df, spec)
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == f"{chart_type.title()} Chart"


def test_build_chart_validation_and_safe_fallback() -> None:
    df = pd.DataFrame({"region": ["North"], "revenue": [100.0]})

    with pytest.raises(ValueError, match="empty DataFrame"):
        build_chart(df.iloc[0:0], {"type": "bar", "x": "region", "y": "revenue"})

    with pytest.raises(ValueError, match="Unsupported chart type"):
        build_chart(df, {"type": "radar", "x": "region", "y": "revenue"})

    with pytest.raises(ValueError, match="not found"):
        build_chart(df, {"type": "bar", "x": "region", "y": "profit"})

    assert build_chart_safe(df, {"type": "radar", "x": "region", "y": "revenue"}) is None
    assert build_chart_safe(None, {"type": "bar", "x": "region", "y": "revenue"}) is None


def test_csv_export_neutralizes_spreadsheet_formulas() -> None:
    df = pd.DataFrame({"value": ["=1+1", "  @SUM(A1:A2)", "ordinary", 42]})

    csv_text = dataframe_to_safe_csv_bytes(df).decode("utf-8")

    assert "'=1+1" in csv_text
    assert "'  @SUM(A1:A2)" in csv_text
    assert "ordinary" in csv_text
    assert "42" in csv_text


def test_stale_assistant_turn_uses_saved_preview_not_new_dataset() -> None:
    con = create_safe_connection()
    con.execute("CREATE TABLE metrics AS SELECT 999 AS value")
    state: Dict[str, Any] = {"con": con, "_dataset_version": 2}
    old_turn = {
        "sql": "SELECT value FROM metrics",
        "dataset_version": 1,
        "result_preview": {"sample_rows": [{"value": 100}]},
    }

    result = _fetch_full_result_df(old_turn, state)

    assert result is not None
    assert result.iloc[0]["value"] == 100


def test_session_markdown_report_and_manual_anomaly_scan() -> None:
    sample_paths = get_sample_data_paths()
    assert len(sample_paths) == 2

    state: Dict[str, Any] = {}
    load_datasets_into_session(sample_paths, state=state)
    resp = run_manual_anomaly_scan_turn(state=state, table_name="sales_data")

    assert resp.anomaly_report is not None
    assert resp.anomaly_report.summary["total_anomalies"] > 0
    assert len(state["messages"]) == 2

    md_report = build_session_markdown_report(state["messages"], state["catalog"])
    assert "# DataLens AI — Session Summary Report" in md_report
    assert "`sales_data`" in md_report
    assert "### Q1: Run anomaly scan on `sales_data`" in md_report
    assert "**Anomaly Scan:**" in md_report


def test_streamlit_app_boots_loads_sample_data_and_runs_anomaly_scan() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "main.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Click "Load Sample Data" in the sidebar
    load_btn = next(btn for btn in at.sidebar.button if btn.label == "Load Sample Data")
    load_btn.click().run()
    assert not at.exception
    assert any("Loaded Tables (2)" in md.value for md in at.sidebar.markdown)

    # Click "Run Anomaly Scan" in the sidebar
    scan_btn = next(btn for btn in at.sidebar.button if btn.label == "Run Anomaly Scan")
    scan_btn.click().run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 2
    assert any("Anomaly Findings:" in md.value for md in at.markdown)

    # Execute a read-only SQL query in SQL Workbench
    sql_box = next(ta for ta in at.text_area if ta.key == "workbench_sql_input")
    sql_box.set_value("SELECT region, COUNT(*) AS orders FROM sales_data GROUP BY region")
    run_sql_btn = next(btn for btn in at.button if btn.key == "run_workbench_sql")
    run_sql_btn.click().run()
    assert not at.exception
    assert at.session_state["_workbench_result"].row_count == 5

    # Clear Chat resets messages while keeping loaded datasets
    clear_chat_btn = next(btn for btn in at.sidebar.button if btn.label == "Clear Chat")
    clear_chat_btn.click().run()
    assert not at.exception
    assert at.session_state["messages"] == []
    assert len(at.session_state["datasets"]) == 2


def test_load_settings_backfills_empty_env_and_configures_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.config import configure_logging, load_settings

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=test-from-dotenv\nLOG_LEVEL=DEBUG\n", encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")

    loaded = load_settings(env_path=env_file)
    assert loaded.gemini_api_key == "test-from-dotenv"
    assert loaded.log_level == "WARNING"
    configure_logging(loaded.log_level)

