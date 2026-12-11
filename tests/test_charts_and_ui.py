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
    build_session_markdown_report,
    get_sample_data_paths,
    run_manual_anomaly_scan_turn,
)
from app.session_manager import load_datasets_into_session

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

