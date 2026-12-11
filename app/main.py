"""Streamlit UI entrypoint for DataLens AI."""

from __future__ import annotations

import html
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, MutableMapping, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.anomalies import run_anomaly_scan  # noqa: E402
from app.catalog import (  # noqa: E402
    DataCatalog,
    TableCatalogEntry,
    pick_primary_date_column,
    select_primary_table,
)
from app.charts import build_chart_safe  # noqa: E402
from app.config import Settings, load_settings, settings  # noqa: E402
from app.llm_analyst import AnalystResponse, LLMAnalyst  # noqa: E402
from app.query_engine import execute_sql  # noqa: E402
from app.session_manager import (  # noqa: E402
    append_assistant_turn,
    append_user_turn,
    clear_chat,
    clear_datasets,
    ensure_session_state,
    load_datasets_into_session,
    run_conversational_turn,
)
from app.utils import dataframe_to_safe_csv_bytes  # noqa: E402

logger = logging.getLogger(__name__)

EXAMPLE_PROMPTS: Sequence[Tuple[str, str]] = (
    ("Revenue Leader", "Which region generated the highest revenue?"),
    ("Monthly Trends", "Show monthly sales trends"),
    ("Product Health", "Which products are underperforming?"),
    ("Top Customers", "What are the top five customers?"),
    ("Anomaly Scan", "Detect anomalies in the dataset"),
)


def _inject_custom_css() -> None:
    """Apply clean, modern styling and spacing across the Streamlit workspace."""
    st.markdown(
        """
        <style>
        #MainMenu, footer { visibility: hidden; }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 500;
            transition: all 0.15s ease;
        }
        div[data-testid="stMetric"] {
            background: rgba(17, 24, 39, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            padding: 0.75rem 1rem;
        }
        div[data-testid="stChatMessage"] {
            background: rgba(17, 24, 39, 0.52);
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 14px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
        .dl-hero {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.14), rgba(34, 211, 238, 0.08));
            border: 1px solid rgba(99, 102, 241, 0.28);
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin: 0.75rem 0 1.25rem 0;
        }
        .dl-hero h3 {
            margin: 0 0 0.35rem 0;
            font-size: 1.25rem;
            color: #F8FAFC;
        }
        .dl-hero p {
            margin: 0;
            color: #CBD5E1;
            font-size: 0.95rem;
        }
        .dl-table-card {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.65rem 0.8rem;
            margin-bottom: 0.5rem;
        }
        .dl-table-name {
            font-weight: 600;
            font-size: 0.9rem;
            color: #F8FAFC;
            margin-bottom: 0.2rem;
            word-break: break-word;
        }
        .dl-table-meta {
            font-size: 0.78rem;
            color: #94A3B8;
        }
        .dl-pill {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }
        .dl-pill-ok {
            background: rgba(16, 185, 129, 0.15);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .dl-pill-warn {
            background: rgba(245, 158, 11, 0.15);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
        .dl-pill-accent {
            background: rgba(99, 102, 241, 0.16);
            color: #A5B4FC;
            border: 1px solid rgba(99, 102, 241, 0.35);
        }
        .dl-insight-box {
            background: rgba(99, 102, 241, 0.08);
            border-left: 3px solid #6366F1;
            border-radius: 0 10px 10px 0;
            padding: 0.65rem 0.9rem;
            margin: 0.6rem 0 0.85rem 0;
        }
        .dl-prompt-tag {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #818CF8;
            margin-bottom: 0.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_sample_data_paths(data_dir: Optional[Path] = None) -> List[Path]:
    """Return existing Phase 2 sample CSV paths from the configured data directory."""
    base = data_dir or settings.data_dir
    candidates = [base / "sales_data.csv", base / "regional_targets.csv"]
    return [path for path in candidates if path.exists() and path.is_file()]


def build_session_markdown_report(
    messages: Sequence[Dict[str, Any]],
    catalog: Optional[DataCatalog],
    app_name: str = settings.app_name,
) -> str:
    """Export loaded dataset metadata, Q&As, insights, SQL, and anomalies to Markdown."""
    lines: List[str] = [
        f"# {app_name} — Session Summary Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Loaded Datasets",
        "",
    ]

    if catalog is None or not catalog.tables:
        lines.append("_No datasets loaded._")
    else:
        for entry in catalog.tables:
            total_missing = sum(c.missing_count for c in entry.quality.columns.values())
            lines.append(
                f"- **`{entry.table_name}`** (`{entry.filename}`): "
                f"{entry.row_count} rows, {entry.column_count} columns, "
                f"{total_missing} missing cells, {entry.quality.duplicate_row_count} duplicate rows"
            )
        if catalog.join_keys:
            join_names = ", ".join(f"`{jk.column_name}`" for jk in catalog.join_keys)
            lines.append(f"- **Detected Join Keys:** {join_names}")

    lines.extend(["", "## Conversation & Analysis", ""])
    if not messages:
        lines.append("_No conversation turns recorded._")
        return "\n".join(lines)

    turn_num = 0
    for turn in messages:
        role = str(turn.get("role", "user")).lower()
        content = str(turn.get("content", "")).strip()
        if role == "user":
            turn_num += 1
            lines.append(f"### Q{turn_num}: {content}")
            lines.append("")
            continue

        lines.append(f"**Answer:** {content}")
        lines.append("")

        insights = turn.get("insights") or []
        if insights:
            lines.append("**Key Insights:**")
            for item in insights:
                lines.append(f"- {item}")
            lines.append("")

        if turn.get("sql"):
            lines.extend(["**SQL Query:**", "```sql", str(turn["sql"]), "```", ""])

        if turn.get("pandas_code"):
            lines.extend(["**Pandas Snippet:**", "```python", str(turn["pandas_code"]), "```", ""])

        if turn.get("reasoning"):
            lines.extend([f"**Reasoning & Assumptions:** {turn['reasoning']}", ""])

        anomalies = turn.get("anomalies")
        if isinstance(anomalies, dict):
            summary = anomalies.get("summary") or {}
            lines.append(
                f"**Anomaly Scan:** {summary.get('total_anomalies', 0)} finding(s) "
                f"(high severity: {summary.get('high_severity_count', 0)})"
            )
            for reason in anomalies.get("explanations") or []:
                lines.append(f"- {reason}")
            lines.append("")

    return "\n".join(lines)


def run_manual_anomaly_scan_turn(
    state: MutableMapping[str, Any],
    table_name: Optional[str] = None,
    method: str = "iqr",
) -> AnalystResponse:
    """Run deterministic anomaly detection directly and record an assistant turn."""
    catalog: DataCatalog = state["catalog"]
    target_entry = select_primary_table(catalog, table_name=table_name)
    if target_entry is None:
        raise ValueError(
            f"Dataset '{table_name}' is not loaded." if table_name else "No datasets are loaded."
        )

    df = state["dfs"][target_entry.table_name]
    date_col = pick_primary_date_column(target_entry)
    report = run_anomaly_scan(df, date_col=date_col, method=method)

    total = report.summary["total_anomalies"]
    answer = (
        f"Completed anomaly scan on `{target_entry.table_name}` ({method.upper()}): "
        f"found **{total}** potential anomaly finding(s) "
        f"({report.summary['numeric_anomalies']} numeric, "
        f"{report.summary['timeseries_anomalies']} time-series)."
    )
    insights = (
        report.explanations[:3]
        if report.explanations
        else [f"No statistical outliers exceeded the {method.upper()} threshold in `{target_entry.table_name}`."]
    )
    reasoning = (
        f"Scanned numeric metric columns {report.summary['columns_scanned']} using `{method}`"
        + (f" and aggregated `{report.summary['value_col']}` over `{date_col}` by month." if date_col else ".")
    )

    response = AnalystResponse(
        answer=answer,
        insights=insights,
        reasoning=reasoning,
        needs_anomaly_scan=True,
        anomaly_report=report,
    )
    append_user_turn(f"Run anomaly scan on `{target_entry.table_name}`", state=state)
    append_assistant_turn(response, state=state)
    return response


def _build_schema_quality_df(entry: TableCatalogEntry) -> pd.DataFrame:
    """Convert a TableCatalogEntry's quality report into a display-ready DataFrame."""
    rows = []
    for col_name, col_q in entry.quality.columns.items():
        if col_q.numeric_stats is not None:
            ns = col_q.numeric_stats
            range_info = f"[{ns.min:,.2f} .. {ns.max:,.2f}] (mean {ns.mean:,.2f})"
        elif col_q.date_range is not None:
            dr = col_q.date_range
            range_info = f"{dr.min} .. {dr.max}"
        else:
            range_info = "—"

        rows.append(
            {
                "Column": col_name,
                "Type": col_q.dtype,
                "Missing": f"{col_q.missing_count} ({col_q.missing_pct}%)",
                "Distinct": col_q.distinct_count,
                "Range / Stats": range_info,
            }
        )
    return pd.DataFrame(rows)


def _fetch_full_result_df(turn: Dict[str, Any], state: MutableMapping[str, Any]) -> Optional[pd.DataFrame]:
    """Retrieve current query output, or the saved preview for an older dataset version."""
    data_is_current = turn.get("dataset_version", state.get("_dataset_version")) == state.get(
        "_dataset_version"
    )
    sql = turn.get("sql")
    if sql and data_is_current:
        try:
            res = execute_sql(state["con"], sql, use_cache=True)
            return res.dataframe
        except (ValueError, RuntimeError):
            pass

    preview = turn.get("result_preview")
    if isinstance(preview, dict) and preview.get("sample_rows"):
        return pd.DataFrame(preview["sample_rows"])
    return None


def _render_api_key_controls(active_settings: Settings) -> Optional[str]:
    """Render Gemini API key status pill and optional key override input."""
    status_slot = st.empty()
    api_key_override = ""

    if active_settings.has_gemini_api_key:
        status_slot.markdown(
            '<span class="dl-pill dl-pill-ok">● Gemini Connected</span>',
            unsafe_allow_html=True,
        )
        with st.expander("API Key Settings", expanded=False):
            api_key_override = st.text_input(
                "Override Gemini API Key",
                type="password",
                placeholder="Using GEMINI_API_KEY from .env",
            ).strip()
        return api_key_override or None

    api_key_override = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="Paste key or set GEMINI_API_KEY in .env",
        help="Data Explorer, SQL Workbench, and Anomaly Scans work without an API key.",
    ).strip()
    if api_key_override:
        status_slot.markdown(
            '<span class="dl-pill dl-pill-ok">● Gemini Key Entered</span>',
            unsafe_allow_html=True,
        )
    else:
        status_slot.markdown(
            '<span class="dl-pill dl-pill-warn">● API Key Needed</span>',
            unsafe_allow_html=True,
        )
    return api_key_override or None


def _render_dataset_controls(state: MutableMapping[str, Any], active_settings: Settings) -> None:
    """Render CSV upload, sample data loader, and loaded table cards."""
    st.markdown("**Data Sources**")
    uploaded_files = st.file_uploader(
        "Upload CSV files",
        type=["csv"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help=f"Upload one or more CSV files (up to {active_settings.max_upload_mb} MB each).",
    )

    if uploaded_files:
        upload_sig = tuple((f.name, getattr(f, "size", None)) for f in uploaded_files)
        if state.get("_last_upload_sig") != upload_sig:
            batch = load_datasets_into_session(uploaded_files, state=state)
            state["_last_upload_sig"] = upload_sig
            state["_last_batch_errors"] = batch.errors
            state["_last_batch_warnings"] = batch.warnings
    else:
        state.pop("_last_upload_sig", None)

    sample_paths = get_sample_data_paths(active_settings.data_dir)
    if sample_paths:
        if st.button(
            "Load Sample Data",
            width="stretch",
            type="secondary" if state["catalog"].tables else "primary",
            help="Load sales_data.csv & regional_targets.csv",
        ):
            batch = load_datasets_into_session(sample_paths, state=state)
            state["_last_batch_errors"] = batch.errors
            state["_last_batch_warnings"] = batch.warnings
            st.rerun()

    for fname, err_msg in (state.get("_last_batch_errors") or {}).items():
        st.error(f"**{fname}**: {err_msg}")
    for warn_msg in state.get("_last_batch_warnings") or []:
        st.warning(warn_msg)

    catalog: DataCatalog = state["catalog"]
    if not catalog.tables:
        st.caption("No CSV datasets loaded yet.")
        return

    st.markdown(f"**Loaded Tables ({catalog.table_count})**")
    for entry in catalog.tables:
        total_missing = sum(c.missing_count for c in entry.quality.columns.values())
        dups = entry.quality.duplicate_row_count
        health_pill = (
            '<span class="dl-pill dl-pill-ok">Clean</span>'
            if total_missing == 0 and dups == 0
            else f'<span class="dl-pill dl-pill-warn">{total_missing} null · {dups} dup</span>'
        )
        st.markdown(
            f"""
            <div class="dl-table-card">
                <div class="dl-table-name">{html.escape(entry.table_name)} {health_pill}</div>
                <div class="dl-table-meta">{html.escape(entry.filename)} · {entry.row_count:,} rows · {entry.column_count} cols</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if catalog.join_keys:
        join_labels = ", ".join(html.escape(jk.column_name) for jk in catalog.join_keys)
        st.markdown(
            f'<span class="dl-pill dl-pill-accent">Join key: {join_labels}</span>',
            unsafe_allow_html=True,
        )


def _render_sidebar_actions(state: MutableMapping[str, Any], active_settings: Settings) -> None:
    """Render anomaly scan, reset, and Markdown report export controls."""
    catalog: DataCatalog = state["catalog"]
    if catalog.tables:
        st.markdown("---")
        if st.button("Run Anomaly Scan", width="stretch"):
            run_manual_anomaly_scan_turn(state=state)
            st.rerun()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat", width="stretch", disabled=not state["messages"]):
            clear_chat(state=state)
            st.rerun()
    with col2:
        if st.button("Clear Data", width="stretch", disabled=not catalog.tables):
            clear_datasets(state=state)
            state.pop("_last_batch_errors", None)
            state.pop("_last_batch_warnings", None)
            st.rerun()

    if state["messages"]:
        report_md = build_session_markdown_report(
            state["messages"], catalog, app_name=active_settings.app_name
        )
        st.download_button(
            "Download Session Summary (.md)",
            data=report_md,
            file_name="datalens_session_summary.md",
            mime="text/markdown",
            width="stretch",
        )


def _render_sidebar(
    state: MutableMapping[str, Any], active_settings: Settings
) -> Optional[str]:
    """Render clean dataset controls, quality cards, and export actions in the sidebar."""
    with st.sidebar:
        st.markdown(f"### 📊 {html.escape(active_settings.app_name)}")
        st.caption(
            f"Model `{active_settings.llm_model}` · Limit {active_settings.max_upload_mb} MB"
        )
        api_key_override = _render_api_key_controls(active_settings)
        if active_settings.has_gemini_api_key or api_key_override:
            st.caption(
                "Gemini analysis sends dataset samples, chat context, and selected query-result "
                "rows to Google. Avoid confidential data."
            )
        st.markdown("---")
        _render_dataset_controls(state, active_settings)
        _render_sidebar_actions(state, active_settings)
    return api_key_override


def _render_kpi_strip(catalog: DataCatalog) -> None:
    """Render a compact 4-card dataset health summary bar."""
    total_rows = sum(t.row_count for t in catalog.tables)
    total_cells = sum(t.row_count * t.column_count for t in catalog.tables)
    total_missing = sum(
        sum(c.missing_count for c in t.quality.columns.values()) for t in catalog.tables
    )
    completeness = ((total_cells - total_missing) / total_cells * 100.0) if total_cells > 0 else 100.0
    join_text = ", ".join(jk.column_name for jk in catalog.join_keys) if catalog.join_keys else "Single / None"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tables Loaded", catalog.table_count)
    c2.metric("Total Rows", f"{total_rows:,}")
    c3.metric("Data Completeness", f"{completeness:.1f}%")
    c4.metric("Join Keys", join_text)


def _render_example_prompt_grid(state: MutableMapping[str, Any]) -> None:
    """Render a balanced, uniform grid of starter questions."""
    st.markdown("**Suggested Questions**")
    row1 = st.columns(3)
    row2 = st.columns(2)
    slots = list(row1) + list(row2)

    for idx, (col, (label, prompt_text)) in enumerate(zip(slots, EXAMPLE_PROMPTS)):
        with col:
            st.markdown(f'<div class="dl-prompt-tag">{html.escape(label)}</div>', unsafe_allow_html=True)
            if st.button(prompt_text, key=f"example_prompt_{idx}", width="stretch"):
                state["_pending_prompt"] = prompt_text


def _render_assistant_turn(
    turn: Dict[str, Any],
    turn_idx: int,
    state: MutableMapping[str, Any],
) -> None:
    """Render a structured assistant response with chart, insights, code, and export tabs."""
    st.markdown(turn["content"])

    insights = turn.get("insights") or []
    if insights:
        bullets = "\n".join(f"- {item}" for item in insights)
        st.markdown(
            f'<div class="dl-insight-box"><strong>Key Insights</strong></div>',
            unsafe_allow_html=True,
        )
        st.markdown(bullets)

    result_df = _fetch_full_result_df(turn, state)
    if turn.get("dataset_version", state.get("_dataset_version")) != state.get(
        "_dataset_version"
    ):
        st.info("The active datasets changed after this answer; showing its saved result preview.")
    fig = build_chart_safe(result_df, turn.get("chart"))
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, key=f"chart_{turn_idx}")

    anomalies = turn.get("anomalies")
    if isinstance(anomalies, dict):
        summary = anomalies.get("summary") or {}
        st.markdown(
            f"**Anomaly Findings:** {summary.get('total_anomalies', 0)} total "
            f"(high severity: {summary.get('high_severity_count', 0)})"
        )
        for reason in anomalies.get("explanations") or []:
            st.markdown(f"- {reason}")

    has_sql = bool(turn.get("sql"))
    has_pandas = bool(turn.get("pandas_code"))
    has_reasoning = bool(turn.get("reasoning"))
    has_anom_records = isinstance(anomalies, dict) and bool(anomalies.get("records"))

    tab_specs: List[Tuple[str, str]] = []
    if result_df is not None and not result_df.empty:
        tab_specs.append(("table", f"Data ({len(result_df):,} rows)"))
    if has_anom_records:
        tab_specs.append(("anomalies", "Anomaly Records"))
    if has_sql:
        tab_specs.append(("sql", "SQL"))
    if has_pandas:
        tab_specs.append(("pandas", "Pandas"))
    if has_reasoning:
        tab_specs.append(("reasoning", "Reasoning"))

    if tab_specs:
        tabs = st.tabs([label for _, label in tab_specs])
        for tab, (kind, _) in zip(tabs, tab_specs):
            with tab:
                if kind == "table" and result_df is not None:
                    st.dataframe(result_df, width="stretch", hide_index=True)
                    st.download_button(
                        "Download Result CSV",
                        data=dataframe_to_safe_csv_bytes(result_df),
                        file_name=f"datalens_result_{turn_idx}.csv",
                        mime="text/csv",
                        key=f"download_csv_{turn_idx}",
                    )
                elif kind == "anomalies" and isinstance(anomalies, dict):
                    anom_df = pd.DataFrame(anomalies["records"])
                    st.dataframe(anom_df, width="stretch", hide_index=True)
                    st.download_button(
                        "Download Anomalies CSV",
                        data=dataframe_to_safe_csv_bytes(anom_df),
                        file_name=f"datalens_anomalies_{turn_idx}.csv",
                        mime="text/csv",
                        key=f"download_anom_{turn_idx}",
                    )
                elif kind == "sql":
                    st.code(str(turn["sql"]), language="sql")
                elif kind == "pandas":
                    st.code(str(turn["pandas_code"]), language="python")
                elif kind == "reasoning":
                    st.markdown(str(turn["reasoning"]))


def _render_data_explorer_tab(state: MutableMapping[str, Any]) -> None:
    """Render detailed schema, quality metrics, and sample rows for each loaded table."""
    catalog: DataCatalog = state["catalog"]
    tabs = st.tabs([f"{entry.table_name} ({entry.row_count:,} rows)" for entry in catalog.tables])
    for tab, entry in zip(tabs, catalog.tables):
        with tab:
            total_missing = sum(c.missing_count for c in entry.quality.columns.values())
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows", f"{entry.row_count:,}")
            c2.metric("Columns", entry.column_count)
            c3.metric("Missing Cells", total_missing)
            c4.metric("Duplicates", entry.quality.duplicate_row_count)

            st.markdown("**Column Schema & Quality Profile**")
            st.dataframe(_build_schema_quality_df(entry), width="stretch", hide_index=True)

            st.markdown("**Data Preview (First 25 Rows)**")
            df = state["dfs"].get(entry.table_name)
            if df is not None:
                st.dataframe(df.head(25), width="stretch", hide_index=True)


def _render_sql_workbench_tab(state: MutableMapping[str, Any]) -> None:
    """Render an interactive read-only DuckDB SQL scratchpad (no API key required)."""
    catalog: DataCatalog = state["catalog"]
    first_table = catalog.tables[0].table_name
    default_sql = f"SELECT *\nFROM {first_table}\nLIMIT 25"

    sql_input = st.text_area(
        "Read-only DuckDB SQL (`SELECT` or `WITH` only)",
        value=state.get("_workbench_sql", default_sql),
        height=130,
        key="workbench_sql_input",
    )
    if not isinstance(sql_input, str):
        sql_input = ""
    state["_workbench_sql"] = sql_input

    if st.button("Execute SQL", type="primary", key="run_workbench_sql"):
        try:
            res = execute_sql(state["con"], sql_input)
            state["_workbench_result"] = res
            state.pop("_workbench_error", None)
        except (ValueError, RuntimeError) as exc:
            state["_workbench_error"] = str(exc)
            state.pop("_workbench_result", None)

    if state.get("_workbench_error"):
        st.error(state["_workbench_error"])

    res = state.get("_workbench_result")
    if res is not None:
        cache_label = "cached" if res.cached else f"{res.execution_ms:.1f} ms"
        st.caption(f"Returned {res.row_count:,} row(s) · {cache_label}")
        st.dataframe(res.dataframe, width="stretch", hide_index=True)
        if not res.dataframe.empty:
            st.download_button(
                "Download SQL Result CSV",
                data=dataframe_to_safe_csv_bytes(res.dataframe),
                file_name="datalens_sql_result.csv",
                mime="text/csv",
                key="download_workbench_csv",
            )


def _render_empty_onboarding() -> None:
    """Render a clean onboarding card when no CSV datasets are loaded yet."""
    st.markdown(
        """
        <div class="dl-hero">
            <h3>Turn raw CSV files into verified insights, SQL, and interactive charts</h3>
            <p>Upload one or more CSVs from the sidebar—or load the included sample sales & regional targets datasets to start immediately.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**1. Multi-File DuckDB**")
        st.caption("Automatic schema profiling, join-key discovery, and safe read-only SQL.")
    with c2:
        st.markdown("**2. Grounded Gemini AI**")
        st.caption("Two-step query planning and synthesis backed by real query results.")
    with c3:
        st.markdown("**3. Anomalies & Exports**")
        st.caption("IQR / z-score outlier explanations, interactive Plotly charts, and Markdown reports.")


def main() -> None:
    """Render the DataLens AI Streamlit application."""
    active_settings = load_settings()
    st.set_page_config(
        page_title=active_settings.app_name,
        page_icon="📊",
        layout="wide",
    )
    _inject_custom_css()

    state = ensure_session_state()
    api_key_override = _render_sidebar(state, active_settings)

    st.markdown(f"# 📊 {html.escape(active_settings.app_name)}")
    st.caption("Conversational DuckDB & Gemini Analytics · Verified SQL · Interactive Plotly Charts · Anomaly Detection")

    catalog: DataCatalog = state["catalog"]
    if not catalog.tables:
        _render_empty_onboarding()
        return

    _render_kpi_strip(catalog)

    analyst_tab, explorer_tab, sql_tab = st.tabs(
        ["💬 AI Analyst", "🗂 Data Explorer", "⚡ SQL Workbench"]
    )

    with explorer_tab:
        _render_data_explorer_tab(state)

    with sql_tab:
        _render_sql_workbench_tab(state)

    with analyst_tab:
        if not state["messages"]:
            _render_example_prompt_grid(state)
        else:
            with st.expander("Suggested Follow-Ups & Starter Prompts", expanded=False):
                _render_example_prompt_grid(state)

        for idx, turn in enumerate(state["messages"]):
            role = str(turn.get("role", "user"))
            with st.chat_message(role):
                if role == "user":
                    st.markdown(turn["content"])
                else:
                    _render_assistant_turn(turn, idx, state)

    user_prompt = st.chat_input("Ask a question about your data...")
    active_prompt = user_prompt or state.pop("_pending_prompt", None)

    if active_prompt:
        with analyst_tab:
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                with st.status("Planning & verifying query with Gemini + DuckDB...", expanded=True) as status:
                    try:
                        analyst = LLMAnalyst(
                            api_key=api_key_override or active_settings.gemini_api_key,
                            model=active_settings.llm_model,
                        )
                        run_conversational_turn(active_prompt, analyst=analyst, state=state)
                        status.update(label="Analysis complete", state="complete", expanded=False)
                    except ValueError as exc:
                        status.update(label="Configuration required", state="error", expanded=False)
                        st.error(str(exc))
                        return
                    except Exception:
                        logger.exception("Analysis request failed")
                        status.update(label="Analysis failed", state="error", expanded=False)
                        st.error("Analysis failed. Check the app logs or try rephrasing your question.")
                        return

        st.rerun()


if __name__ == "__main__":
    main()
