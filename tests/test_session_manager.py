"""Unit tests for session context, dataset lifecycle, and conversational flow."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import pytest

from app.catalog import DataCatalog
from app.llm_analyst import LLMAnalyst
from app.query_engine import clear_query_cache, execute_sql
from app.session_manager import (
    clear_chat,
    clear_datasets,
    ensure_session_state,
    format_history_as_text,
    format_history_for_llm,
    load_datasets_into_session,
    remove_dataset_from_session,
    run_conversational_turn,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def reset_cache() -> None:
    """Keep query cache clean across tests."""
    clear_query_cache()
    yield
    clear_query_cache()


def test_ensure_session_state_initializes_and_repairs_closed_connection() -> None:
    state: Dict[str, Any] = {}
    ensure_session_state(state)

    assert isinstance(state["con"], duckdb.DuckDBPyConnection)
    assert state["con"].execute("SELECT current_setting('enable_external_access')").fetchone()[0] is False
    assert state["datasets"] == []
    assert state["dfs"] == {}
    assert isinstance(state["catalog"], DataCatalog)
    assert state["messages"] == []

    # Simulate rerun with a closed DuckDB connection
    state["con"].close()
    state["messages"] = [{"role": "user", "content": "hi"}]
    ensure_session_state(state)
    assert state["con"].execute("SELECT 1").fetchone()[0] == 1
    assert state["datasets"] == []
    assert state["messages"] == [{"role": "user", "content": "hi"}]


def test_ensure_session_state_replaces_unrestricted_connection() -> None:
    unrestricted = duckdb.connect(":memory:")
    state: Dict[str, Any] = {"con": unrestricted}

    ensure_session_state(state)

    assert state["con"] is not unrestricted
    assert state["con"].execute("SELECT current_setting('enable_external_access')").fetchone()[0] is False


def test_dataset_lifecycle_and_cache_invalidation() -> None:
    state: Dict[str, Any] = {}
    batch = load_datasets_into_session(
        [
            PROJECT_ROOT / "data" / "sales_data.csv",
            PROJECT_ROOT / "data" / "regional_targets.csv",
        ],
        state=state,
    )

    assert batch.success_count == 2
    initial_version = state["_dataset_version"]
    assert len(state["datasets"]) == 2
    assert set(state["dfs"].keys()) == {"sales_data", "regional_targets"}
    assert state["catalog"].table_count == 2
    assert len(state["catalog"].join_keys) == 1

    # Prime SQL cache then replace sales_data with a smaller CSV
    res1 = execute_sql(state["con"], "SELECT COUNT(*) AS cnt FROM sales_data")
    assert res1.dataframe.iloc[0]["cnt"] == 210
    assert execute_sql(state["con"], "SELECT COUNT(*) AS cnt FROM sales_data").cached is True

    replacement = (io.BytesIO(b"order_id,revenue\nORD-1,500\n"), "sales_data.csv")
    load_datasets_into_session([replacement], state=state, replace=False)

    res2 = execute_sql(state["con"], "SELECT COUNT(*) AS cnt FROM sales_data")
    assert res2.cached is False
    assert res2.dataframe.iloc[0]["cnt"] == 1
    assert state["_dataset_version"] > initial_version

    # Remove single dataset
    assert remove_dataset_from_session("regional_targets", state=state) is True
    assert remove_dataset_from_session("nonexistent", state=state) is False
    assert [d.table_name for d in state["datasets"]] == ["sales_data"]
    assert state["catalog"].table_count == 1

    # Clear all datasets
    clear_datasets(state=state)
    assert state["datasets"] == []
    assert state["dfs"] == {}
    assert state["catalog"].table_count == 0


def test_conversational_flow_history_formatting_and_clear_chat() -> None:
    state: Dict[str, Any] = {}

    with pytest.raises(ValueError, match="No datasets are loaded"):
        run_conversational_turn("Which region won?", state=state)

    load_datasets_into_session([PROJECT_ROOT / "data" / "sales_data.csv"], state=state)

    prompts_seen: List[List[Dict[str, str]]] = []
    scripted_outputs = [
        # Turn 1 Plan
        json.dumps(
            {
                "sql": "SELECT region, ROUND(SUM(revenue), 2) AS total_revenue FROM sales_data GROUP BY region ORDER BY total_revenue DESC",
                "pandas_code": "result = dfs['sales_data'].groupby('region')['revenue'].sum()",
                "chart": {"type": "bar", "x": "region", "y": "total_revenue", "title": "Revenue by Region"},
                "needs_anomaly_scan": False,
                "initial_reasoning": "Sum revenue by region.",
            }
        ),
        # Turn 1 Synthesis
        json.dumps(
            {
                "answer": "North generated the highest revenue at $877,335.63.",
                "insights": ["North leads at $877,335.63.", "West is second at $696,677.31."],
                "reasoning": "Aggregated sales_data by region.",
            }
        ),
        # Turn 2 Plan (follow-up)
        json.dumps(
            {
                "sql": "SELECT product, ROUND(SUM(revenue), 2) AS total_revenue FROM sales_data WHERE region = 'North' GROUP BY product ORDER BY total_revenue DESC",
                "pandas_code": None,
                "chart": {"type": "bar", "x": "product", "y": "total_revenue", "title": "North Revenue by Product"},
                "needs_anomaly_scan": False,
                "initial_reasoning": "Filter previous regional query to North and break down by product.",
            }
        ),
        # Turn 2 Synthesis
        json.dumps(
            {
                "answer": "In North, PulseBI Suite leads product revenue.",
                "insights": ["PulseBI Suite drives the top share in North.", "Enterprise products lead North sales."],
                "reasoning": "Filtered to North per prior turn context and grouped by product.",
            }
        ),
    ]

    def fake_llm(messages: List[Dict[str, str]]) -> str:
        prompts_seen.append(messages)
        return scripted_outputs[len(prompts_seen) - 1]

    analyst = LLMAnalyst(api_key="test-key", completion_fn=fake_llm)

    turn1_resp = run_conversational_turn(
        "Which region generated the highest revenue?",
        analyst=analyst,
        state=state,
    )
    assert "North" in turn1_resp.answer
    assert len(state["messages"]) == 2
    assert state["messages"][1]["result_preview"]["row_count"] == 5
    assert state["messages"][1]["result_preview"]["columns"] == ["region", "total_revenue"]

    turn2_resp = run_conversational_turn(
        "Break down the top region by product",
        analyst=analyst,
        state=state,
    )
    assert "PulseBI Suite" in turn2_resp.answer
    assert len(state["messages"]) == 4

    # Follow-up Turn 2 Plan prompt received Turn 1 SQL, columns, and row count
    turn2_plan_user_prompt = prompts_seen[2][1]["content"]
    assert "GROUP BY region" in turn2_plan_user_prompt
    assert "5 rows" in turn2_plan_user_prompt
    assert "['region', 'total_revenue']" in turn2_plan_user_prompt

    # format_history_for_llm & format_history_as_text respect max_turns
    capped = format_history_for_llm(state["messages"], max_turns=2)
    assert len(capped) == 2
    assert capped[0]["role"] == "user"
    assert "Break down the top region by product" in capped[0]["content"]
    text_block = format_history_as_text(state["messages"], max_turns=2)
    assert "USER:" in text_block and "ASSISTANT:" in text_block

    # Clear Chat preserves datasets while wiping messages
    clear_chat(state=state)
    assert state["messages"] == []
    assert len(state["datasets"]) == 1
    assert "sales_data" in state["dfs"]


def test_dataset_reload_in_one_session_preserves_other_session_cache() -> None:
    state_a: Dict[str, Any] = {}
    state_b: Dict[str, Any] = {}
    load_datasets_into_session([PROJECT_ROOT / "data" / "sales_data.csv"], state=state_a)
    load_datasets_into_session([PROJECT_ROOT / "data" / "sales_data.csv"], state=state_b)

    res_b1 = execute_sql(state_b["con"], "SELECT COUNT(*) AS cnt FROM sales_data")
    assert res_b1.cached is False

    # Mutating state_a must not wipe state_b's connection-scoped SQL cache
    load_datasets_into_session(
        [(io.BytesIO(b"order_id,revenue\nORD-1,100\n"), "sales_data.csv")],
        state=state_a,
    )
    res_b2 = execute_sql(state_b["con"], "SELECT COUNT(*) AS cnt FROM sales_data")
    assert res_b2.cached is True
    assert res_b2.dataframe.iloc[0]["cnt"] == 210

