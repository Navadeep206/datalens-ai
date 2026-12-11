"""Unit tests for the two-step grounded LLM analyst and reasoning layer."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import duckdb
import pandas as pd
import pytest

from app.ingestion import build_data_catalog, load_multiple_csvs
from app.query_engine import create_safe_connection
from app.llm_analyst import (
    AnalystResponse,
    LLMAnalyst,
    parse_json_response,
    validate_chart_spec,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _setup_sample_context():
    con = create_safe_connection()
    batch = load_multiple_csvs(
        con,
        [
            PROJECT_ROOT / "data" / "sales_data.csv",
            PROJECT_ROOT / "data" / "regional_targets.csv",
        ],
    )
    catalog = build_data_catalog(con, batch.datasets)
    return con, catalog


def test_parse_json_response_variants() -> None:
    assert parse_json_response('{"a": 1}') == {"a": 1}

    fenced = 'Here is the plan:\n```json\n{"sql": "SELECT 1", "needs_anomaly_scan": false}\n```'
    assert parse_json_response(fenced)["sql"] == "SELECT 1"

    with_prose = 'Sure! {"answer": "North led.", "insights": ["A", "B"]} Hope that helps.'
    assert parse_json_response(with_prose)["answer"] == "North led."

    with pytest.raises(ValueError, match="empty"):
        parse_json_response("   ")

    with pytest.raises(ValueError, match="malformed JSON"):
        parse_json_response("not json at all")


def test_validate_chart_spec() -> None:
    df = pd.DataFrame({"region": ["North", "South"], "total_revenue": [100.0, 50.0]})

    valid = validate_chart_spec(
        {"type": "BAR", "x": "Region", "y": "TOTAL_REVENUE", "color": "missing", "title": "Sales"},
        df,
    )
    assert valid == {
        "type": "bar",
        "x": "region",
        "y": "total_revenue",
        "title": "Sales",
    }

    # Unsupported chart type -> None
    assert validate_chart_spec({"type": "radar", "x": "region", "y": "total_revenue"}, df) is None
    # Non-existent column -> None
    assert validate_chart_spec({"type": "bar", "x": "region", "y": "profit"}, df) is None
    # Empty DataFrame -> None
    assert validate_chart_spec({"type": "bar", "x": "region", "y": "total_revenue"}, df.iloc[0:0]) is None


def test_two_step_grounded_analysis_flow() -> None:
    con, catalog = _setup_sample_context()
    captured_calls: List[List[Dict[str, str]]] = []

    def fake_llm(messages: List[Dict[str, str]]) -> str:
        captured_calls.append(messages)
        if len(captured_calls) == 1:
            return json.dumps(
                {
                    "sql": (
                        "SELECT region, ROUND(SUM(revenue), 2) AS total_revenue "
                        "FROM sales_data GROUP BY region ORDER BY total_revenue DESC"
                    ),
                    "pandas_code": (
                        "result = dfs['sales_data'].groupby('region')['revenue'].sum()"
                        ".sort_values(ascending=False)"
                    ),
                    "chart": {
                        "type": "bar",
                        "x": "region",
                        "y": "total_revenue",
                        "title": "Revenue by Region",
                    },
                    "needs_anomaly_scan": False,
                    "initial_reasoning": "Aggregate revenue by region descending.",
                }
            )
        return json.dumps(
            {
                "answer": "North generated the highest revenue at $877,335.63.",
                "insights": [
                    "North leads all regions at $877,335.63, followed by West at $696,677.31.",
                    "South trails at $175,315.06, roughly one-fifth of North's total.",
                ],
                "reasoning": "Grouped sales_data by region and summed revenue; chose a bar chart for category comparison.",
            }
        )

    analyst = LLMAnalyst(api_key="test-key", completion_fn=fake_llm)
    resp = analyst.analyze(
        question="Which region generated the highest revenue?",
        con=con,
        catalog=catalog,
        chat_history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
    )

    assert isinstance(resp, AnalystResponse)
    assert len(captured_calls) == 2
    # Step 2 synthesis received real DuckDB rows
    assert "877335.63" in captured_calls[1][1]["content"]
    assert resp.error is None
    assert resp.query_result is not None
    assert resp.query_result.row_count == 5
    assert resp.chart == {
        "type": "bar",
        "x": "region",
        "y": "total_revenue",
        "title": "Revenue by Region",
    }
    assert len(resp.insights) == 2
    assert "North" in resp.answer


def test_sql_self_correction_retry_and_exhaustion() -> None:
    con, catalog = _setup_sample_context()
    calls: List[List[Dict[str, str]]] = []

    def retry_then_succeed(messages: List[Dict[str, str]]) -> str:
        calls.append(messages)
        if len(calls) == 1:
            return json.dumps(
                {
                    "sql": "SELECT nonexistent_col FROM sales_data",
                    "pandas_code": None,
                    "chart": None,
                    "needs_anomaly_scan": False,
                    "initial_reasoning": "Initial guess.",
                }
            )
        if len(calls) == 2:
            # Verify DuckDB error was fed back into retry prompt
            assert "nonexistent_col" in messages[1]["content"]
            return json.dumps(
                {
                    "sql": "SELECT product, SUM(revenue) AS rev FROM sales_data GROUP BY product ORDER BY rev ASC LIMIT 3",
                    "pandas_code": None,
                    "chart": {"type": "bar", "x": "product", "y": "rev", "title": "Bottom Products"},
                    "needs_anomaly_scan": False,
                    "initial_reasoning": "Corrected column name to product and revenue.",
                }
            )
        return json.dumps(
            {
                "answer": "ForecastLite Add-on is the lowest-revenue product.",
                "insights": ["Bottom 3 products each total under $5,000.", "ForecastLite Add-on is lowest."],
                "reasoning": "Corrected SQL column name and sorted ascending.",
            }
        )

    analyst = LLMAnalyst(api_key="test-key", completion_fn=retry_then_succeed, max_sql_retries=2)
    resp = analyst.analyze("Which products are underperforming?", con=con, catalog=catalog)
    assert len(calls) == 3
    assert resp.error is None
    assert resp.query_result is not None and resp.query_result.row_count == 3

    # Retry exhaustion surfaces structured error without crashing
    def always_bad_sql(messages: List[Dict[str, str]]) -> str:
        return json.dumps(
            {
                "sql": "SELECT still_bad FROM sales_data",
                "pandas_code": None,
                "chart": None,
                "needs_anomaly_scan": False,
                "initial_reasoning": "Broken query.",
            }
        )

    failing_analyst = LLMAnalyst(api_key="test-key", completion_fn=always_bad_sql, max_sql_retries=1)
    fail_resp = failing_analyst.analyze("Show profit", con=con, catalog=catalog)
    assert fail_resp.error is not None
    assert "could not execute a valid SQL query" in fail_resp.answer


def test_anomaly_scan_integration_and_gemini_client_path() -> None:
    con, catalog = _setup_sample_context()
    responses = [
        json.dumps(
            {
                "sql": None,
                "pandas_code": None,
                "chart": None,
                "needs_anomaly_scan": True,
                "initial_reasoning": "Run full numeric and monthly anomaly scan on sales_data.",
            }
        ),
        json.dumps(
            {
                "answer": "Detected anomalous orders including ORD-1156 ($239,400 spike) and a September 2026 surge.",
                "insights": [
                    "ORD-1156 accounts for a $239,400 revenue outlier in September 2026.",
                    "ORD-1114 carries an 85% discount far above the typical 0%-25% band.",
                ],
                "reasoning": "Used IQR outlier scan plus monthly period z-score detection on order_date.",
            }
        ),
    ]

    class FakeModels:
        def __init__(self) -> None:
            self.idx = 0
            self.calls: List[Dict[str, object]] = []

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            content = responses[self.idx]
            self.idx += 1
            return SimpleNamespace(text=content)

    fake_models = FakeModels()
    fake_client = SimpleNamespace(models=fake_models)
    analyst = LLMAnalyst(api_key="test-key", model="gemini-2.5-flash", client=fake_client)

    resp = analyst.analyze("Are there any anomalies or unusual spikes?", con=con, catalog=catalog)
    assert resp.needs_anomaly_scan is True
    assert resp.anomaly_report is not None
    assert resp.anomaly_report.summary["total_anomalies"] > 0
    assert "ORD-1156" in resp.answer
    assert fake_models.calls[0]["model"] == "gemini-2.5-flash"
    assert fake_models.calls[0]["config"].response_mime_type == "application/json"
    assert fake_models.calls[0]["config"].system_instruction

    # Missing API key raises clear ValueError when no client/completion_fn is injected
    unconfigured = LLMAnalyst(api_key="")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        unconfigured.analyze("Total revenue?", con=con, catalog=catalog)

