"""Session state, dataset lifecycle, and conversational history management."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, MutableMapping, Optional, Sequence, cast

import duckdb

from app.anomalies import AnomalyReport
from app.catalog import DataCatalog, build_data_catalog
from app.ingestion import (
    BatchIngestionResult,
    DatasetMeta,
    load_multiple_csvs,
    sanitize_identifier,
)
from app.llm_analyst import AnalystResponse, LLMAnalyst
from app.query_engine import QueryResult, create_safe_connection
from app.utils import df_to_clean_records, quote_ident

MAX_PREVIEW_ROWS = 5
MAX_ANOMALY_RECORDS = 100
DEFAULT_MAX_HISTORY_TURNS = 6


@dataclass
class ConversationTurn:
    """Normalized representation of a single user or assistant message turn."""

    role: str
    content: str
    insights: List[str] = field(default_factory=list)
    sql: Optional[str] = None
    pandas_code: Optional[str] = None
    chart: Optional[Dict[str, Any]] = None
    reasoning: Optional[str] = None
    result_preview: Optional[Dict[str, Any]] = None
    anomalies: Optional[Dict[str, Any]] = None
    dataset_version: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the turn into a plain dictionary suitable for session state."""
        return asdict(self)


def _get_default_state() -> MutableMapping[str, Any]:
    """Lazily resolve Streamlit's `st.session_state` when no explicit state dict is passed."""
    import streamlit as st

    return cast(MutableMapping[str, Any], st.session_state)


def _is_duckdb_connection_valid(con: Any) -> bool:
    """Verify a DuckDB connection is open and has external access disabled."""
    if con is None or not hasattr(con, "execute"):
        return False
    try:
        setting = con.execute(
            "SELECT current_setting('enable_external_access')"
        ).fetchone()
        return setting is not None and setting[0] is False
    except duckdb.Error:
        return False


def ensure_session_state(
    state: Optional[MutableMapping[str, Any]] = None,
) -> MutableMapping[str, Any]:
    """Initialize or repair required session keys safely across Streamlit reruns."""
    target = _get_default_state() if state is None else state

    current_version = target.get("_dataset_version", 0)
    if not isinstance(current_version, int):
        current_version = 0

    con = target.get("con")
    if not _is_duckdb_connection_valid(con):
        con = create_safe_connection()
        target["con"] = con
        target["datasets"] = []
        target["dfs"] = {}
        target["catalog"] = build_data_catalog(con, [])
        target["_dataset_version"] = current_version + 1
    else:
        con = cast(duckdb.DuckDBPyConnection, con)
        target["_dataset_version"] = current_version
        if not isinstance(target.get("datasets"), list):
            target["datasets"] = []
        if not isinstance(target.get("dfs"), dict):
            target["dfs"] = {}
        if not isinstance(target.get("catalog"), DataCatalog):
            target["catalog"] = build_data_catalog(con, target["datasets"])

    if not isinstance(target.get("messages"), list):
        target["messages"] = []

    return target


def _serialize_result_preview(
    query_result: Optional[QueryResult],
    max_rows: int = MAX_PREVIEW_ROWS,
) -> Optional[Dict[str, Any]]:
    """Build a compact JSON-safe summary of an executed query result."""
    if query_result is None:
        return None

    df = query_result.dataframe
    return {
        "columns": [str(c) for c in df.columns],
        "row_count": query_result.row_count,
        "truncated": query_result.truncated,
        "sample_rows": df_to_clean_records(df, max_rows=max_rows),
    }


def _serialize_anomalies(
    report: Optional[AnomalyReport],
    max_records: int = MAX_ANOMALY_RECORDS,
) -> Optional[Dict[str, Any]]:
    """Build a compact JSON-safe summary of anomaly detection results."""
    if report is None:
        return None

    records_df = report.anomalies_df.head(max(0, max_records))
    return {
        "summary": dict(report.summary),
        "explanations": list(report.explanations[:max_records]),
        "records": records_df.to_dict(orient="records"),
    }


def append_user_turn(
    question: str,
    state: Optional[MutableMapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Append a normalized user turn to session conversation history."""
    cleaned = question.strip() if isinstance(question, str) else ""
    if not cleaned:
        raise ValueError("Question cannot be empty.")

    target = ensure_session_state(state)
    turn = ConversationTurn(role="user", content=cleaned).to_dict()
    target["messages"].append(turn)
    return turn


def append_assistant_turn(
    response: AnalystResponse,
    state: Optional[MutableMapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Append a normalized assistant turn from an `AnalystResponse`."""
    target = ensure_session_state(state)
    turn = ConversationTurn(
        role="assistant",
        content=response.answer,
        insights=list(response.insights),
        sql=response.sql,
        pandas_code=response.pandas_code,
        chart=dict(response.chart) if response.chart is not None else None,
        reasoning=response.reasoning or None,
        result_preview=_serialize_result_preview(response.query_result),
        anomalies=_serialize_anomalies(response.anomaly_report),
        dataset_version=target["_dataset_version"],
    ).to_dict()
    target["messages"].append(turn)
    return turn


def _summarize_turn_content(turn: Dict[str, Any]) -> str:
    """Format a single turn's details concisely for LLM follow-up context."""
    role = str(turn.get("role", "user")).strip().lower()
    content = str(turn.get("content", "")).strip()
    if role == "user":
        return content

    parts: List[str] = [f"Answer: {content}"] if content else []

    insights = turn.get("insights") or []
    if insights:
        bullet_str = "; ".join(str(item).strip() for item in insights[:3] if str(item).strip())
        if bullet_str:
            parts.append(f"Key insights: {bullet_str}")

    sql = turn.get("sql")
    if sql:
        parts.append(f"SQL used: {sql}")

    preview = turn.get("result_preview")
    if isinstance(preview, dict):
        cols = preview.get("columns") or []
        row_count = preview.get("row_count")
        parts.append(f"Result shape: {row_count} rows, columns={cols}")
        sample_rows = preview.get("sample_rows") or []
        if sample_rows:
            parts.append(f"Sample row(s): {sample_rows[:2]}")

    anomalies = turn.get("anomalies")
    if isinstance(anomalies, dict) and anomalies.get("summary"):
        summary = anomalies["summary"]
        parts.append(
            f"Anomaly scan: {summary.get('total_anomalies', 0)} findings "
            f"(numeric={summary.get('numeric_anomalies', 0)}, "
            f"timeseries={summary.get('timeseries_anomalies', 0)})"
        )

    return "\n".join(parts)


def format_history_for_llm(
    messages: Sequence[Dict[str, Any]],
    max_turns: int = DEFAULT_MAX_HISTORY_TURNS,
) -> List[Dict[str, str]]:
    """Summarize recent conversation turns into role/content pairs for LLM follow-ups."""
    if max_turns < 1 or not messages:
        return []

    recent_turns = list(messages[-max_turns:])
    formatted: List[Dict[str, str]] = []
    for turn in recent_turns:
        role = str(turn.get("role", "user")).strip().lower()
        if role not in ("user", "assistant"):
            role = "user"
        summary_text = _summarize_turn_content(turn)
        if summary_text:
            formatted.append({"role": role, "content": summary_text})

    return formatted


def format_history_as_text(
    messages: Sequence[Dict[str, Any]],
    max_turns: int = DEFAULT_MAX_HISTORY_TURNS,
) -> str:
    """Render recent formatted history turns as a single readable text block."""
    turns = format_history_for_llm(messages, max_turns=max_turns)
    if not turns:
        return "No prior conversation history."
    return "\n\n".join(f"{t['role'].upper()}:\n{t['content']}" for t in turns)


def _drop_all_duckdb_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Drop all user tables in the active DuckDB connection."""
    tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    for table_name in tables:
        safe_name = sanitize_identifier(table_name, fallback="dataset", digit_prefix="tbl")
        con.execute(f"DROP TABLE IF EXISTS {quote_ident(safe_name)}")


def _bump_dataset_version(state: MutableMapping[str, Any]) -> None:
    """Mark saved analysis results as stale after the active datasets change."""
    state["_dataset_version"] = int(state.get("_dataset_version", 0)) + 1


def load_datasets_into_session(
    files: Sequence[Any],
    state: Optional[MutableMapping[str, Any]] = None,
    replace: bool = False,
) -> BatchIngestionResult:
    """Load or replace CSV datasets in session state and refresh catalog + query cache."""
    target = ensure_session_state(state)
    con: duckdb.DuckDBPyConnection = target["con"]

    if replace:
        _drop_all_duckdb_tables(con)
        _bump_dataset_version(target)
        target["datasets"] = []
        target["dfs"] = {}
        target["catalog"] = build_data_catalog(con, [])

    batch = load_multiple_csvs(con, files)
    if batch.datasets:
        existing_by_table: Dict[str, DatasetMeta] = {
            meta.table_name: meta for meta in target["datasets"]
        }
        for meta in batch.datasets:
            existing_by_table[meta.table_name] = meta
            target["dfs"][meta.table_name] = con.execute(
                f"SELECT * FROM {quote_ident(meta.table_name)}"
            ).df()

        target["datasets"] = list(existing_by_table.values())
        target["catalog"] = build_data_catalog(con, target["datasets"])
        _bump_dataset_version(target)

    return batch


def remove_dataset_from_session(
    table_name: str,
    state: Optional[MutableMapping[str, Any]] = None,
) -> bool:
    """Remove a single dataset table from DuckDB and refresh catalog."""
    target = ensure_session_state(state)
    con: duckdb.DuckDBPyConnection = target["con"]

    datasets: List[DatasetMeta] = target["datasets"]
    remaining = [meta for meta in datasets if meta.table_name != table_name]
    if len(remaining) == len(datasets):
        return False

    safe_name = sanitize_identifier(table_name, fallback="dataset", digit_prefix="tbl")
    con.execute(f"DROP TABLE IF EXISTS {quote_ident(safe_name)}")
    target["dfs"].pop(table_name, None)
    target["datasets"] = remaining
    target["catalog"] = build_data_catalog(con, remaining)
    _bump_dataset_version(target)
    return True


def clear_datasets(state: Optional[MutableMapping[str, Any]] = None) -> None:
    """Remove all loaded datasets while preserving or resetting the active session."""
    target = ensure_session_state(state)
    con: duckdb.DuckDBPyConnection = target["con"]
    _drop_all_duckdb_tables(con)
    target["datasets"] = []
    target["dfs"] = {}
    target["catalog"] = build_data_catalog(con, [])
    _bump_dataset_version(target)


def clear_chat(state: Optional[MutableMapping[str, Any]] = None) -> None:
    """Reset conversation history while keeping all loaded CSV datasets active."""
    target = ensure_session_state(state)
    target["messages"] = []


def run_conversational_turn(
    question: str,
    analyst: Optional[LLMAnalyst] = None,
    state: Optional[MutableMapping[str, Any]] = None,
    max_rows: Optional[int] = None,
    max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
    target_table: Optional[str] = None,
) -> AnalystResponse:
    """Execute one full conversational turn using session datasets and history."""
    target = ensure_session_state(state)
    if not target["datasets"]:
        raise ValueError("No datasets are loaded. Please upload at least one CSV file first.")

    active_catalog = target["catalog"]
    active_dfs = target["dfs"]
    if target_table:
        selected_meta = next(
            (meta for meta in target["datasets"] if meta.table_name == target_table),
            None,
        )
        if selected_meta is None:
            raise ValueError(f"Selected table '{target_table}' is not loaded.")
        active_catalog = build_data_catalog(target["con"], [selected_meta])
        active_dfs = {
            target_table: target["dfs"][target_table]
        } if target_table in target["dfs"] else {}

    prior_history = format_history_for_llm(
        target["messages"], max_turns=max_history_turns
    )
    append_user_turn(question, state=target)

    active_analyst = analyst or LLMAnalyst()
    response = active_analyst.analyze(
        question=question,
        con=target["con"],
        catalog=active_catalog,
        chat_history=prior_history,
        dfs=active_dfs,
        max_rows=max_rows,
    )
    append_assistant_turn(response, state=target)
    return response

