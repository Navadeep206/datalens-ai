"""Streamlit UI entrypoint for DataLens AI."""

from __future__ import annotations

import html
import inspect
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, MutableMapping, Optional, Sequence, Tuple, cast

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.catalog import DataCatalog  # noqa: E402
from app.charts import build_chart_safe  # noqa: E402
from app.config import Settings, configure_logging, load_settings, settings  # noqa: E402
from app.llm_analyst import LLMAnalyst  # noqa: E402
from app.query_engine import execute_sql  # noqa: E402
from app.reporting import (  # noqa: E402
    build_schema_quality_df,
    build_session_markdown_report,
    run_manual_anomaly_scan_turn,
)
from app.session_manager import (  # noqa: E402
    clear_chat,
    clear_datasets,
    ensure_session_state,
    load_datasets_into_session,
    remove_dataset_from_session,
    run_conversational_turn,
)
from app.ui_theme import inject_custom_css  # noqa: E402
from app.utils import dataframe_to_safe_csv_bytes, format_sql_for_display  # noqa: E402

logger = logging.getLogger(__name__)
ALL_TABLES_OPTION = "All Tables (Multi-File)"

EXAMPLE_PROMPTS: Sequence[Tuple[str, str]] = (
    ("Revenue Leader", "Which region generated the highest revenue?"),
    ("Monthly Trends", "Show monthly sales trends"),
    ("Product Health", "Which products are underperforming?"),
    ("Top Customers", "What are the top five customers?"),
    ("Anomaly Scan", "Detect anomalies in the dataset"),
)

__all__ = [
    "EXAMPLE_PROMPTS",
    "build_session_markdown_report",
    "get_sample_data_paths",
    "main",
    "run_manual_anomaly_scan_turn",
]


def get_sample_data_paths(data_dir: Optional[Path] = None) -> List[Path]:
    """Return existing Phase 2 sample CSV paths from the configured data directory."""
    base = data_dir or settings.data_dir
    candidates = [base / "sales_data.csv", base / "regional_targets.csv"]
    return [path for path in candidates if path.exists() and path.is_file()]


def _fetch_full_result_df(
    turn: Dict[str, Any], state: MutableMapping[str, Any]
) -> Optional[pd.DataFrame]:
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
        return cast(pd.DataFrame, pd.DataFrame(preview["sample_rows"]))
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


def _render_loaded_tables_summary(
    catalog: DataCatalog, state: MutableMapping[str, Any]
) -> None:
    """Render loaded table health cards, join keys, and target table scope selector."""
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

    table_names = [entry.table_name for entry in catalog.tables]
    if len(table_names) > 1:
        options = [ALL_TABLES_OPTION] + table_names
        current = state.get("_selected_table")
        default_idx = options.index(current) if current in options else 0
        choice = st.selectbox(
            "Target Table (AI & Anomaly Scope)",
            options=options,
            index=default_idx,
            key="sidebar_target_table_select",
            help="Choose a specific table to focus Q&A and anomaly scans, or analyze all loaded tables together.",
        )
        selected_table: Optional[str] = None if choice == ALL_TABLES_OPTION else str(choice)
        state["_selected_table"] = choice
    else:
        selected_table = table_names[0]
        state["_selected_table"] = selected_table

    if selected_table is not None and st.button(
        f"Remove `{selected_table}`", width="stretch", key="remove_selected_table_btn"
    ):
        remove_dataset_from_session(selected_table, state=state)
        state.pop("_selected_table", None)
        st.rerun()


def _render_dataset_controls(
    state: MutableMapping[str, Any], active_settings: Settings
) -> None:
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
    if sample_paths and st.button(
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
    _render_loaded_tables_summary(catalog, state)


def _get_selected_table(state: MutableMapping[str, Any]) -> Optional[str]:
    """Return the explicitly selected table name, or None for multi-table scope."""
    catalog: DataCatalog = state["catalog"]
    table_names = [entry.table_name for entry in catalog.tables]
    selected = state.get("_selected_table")
    if isinstance(selected, str) and selected in table_names:
        return selected
    return table_names[0] if len(table_names) == 1 else None


def _render_sidebar_actions(
    state: MutableMapping[str, Any], active_settings: Settings
) -> None:
    """Render anomaly scan, reset, and Markdown report export controls."""
    catalog: DataCatalog = state["catalog"]
    selected_table = _get_selected_table(state)
    if catalog.tables:
        st.markdown("---")
        scan_target = selected_table or max(catalog.tables, key=lambda t: t.row_count).table_name
        if st.button(
            "Run Anomaly Scan",
            width="stretch",
            help=f"Run IQR & time-series anomaly scan on `{scan_target}`.",
        ):
            run_manual_anomaly_scan_turn(state=state, table_name=selected_table)
            st.rerun()
        st.caption(f"Scan target: `{scan_target}`")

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
            st.markdown(
                f'<div class="dl-prompt-tag">{html.escape(label)}</div>',
                unsafe_allow_html=True,
            )
            if st.button(prompt_text, key=f"example_prompt_{idx}", width="stretch"):
                state["_pending_prompt"] = prompt_text


def _render_plotly_chart(fig: Any, *, key: str) -> None:
    """Render a Plotly figure full-width across Streamlit 1.50 and newer 1.5x versions."""
    if "width" in inspect.signature(st.plotly_chart).parameters:
        st.plotly_chart(fig, width="stretch", key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key)


def _render_anomaly_section(anomalies: Dict[str, Any], turn_idx: int) -> None:
    """Render anomaly metrics, chart, records table, and plain-English reasons inline."""
    summary = anomalies.get("summary") or {}
    st.markdown(
        f"**Anomaly Findings:** {summary.get('total_anomalies', 0)} total "
        f"(high severity: {summary.get('high_severity_count', 0)})"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Findings", summary.get("total_anomalies", 0))
    c2.metric("Numeric Outliers", summary.get("numeric_anomalies", 0))
    c3.metric("Time-Series", summary.get("timeseries_anomalies", 0))
    c4.metric("High Severity", summary.get("high_severity_count", 0))

    records = anomalies.get("records") or []
    if records:
        anom_df = pd.DataFrame(records)
        anom_fig = build_chart_safe(
            anom_df,
            {
                "type": "bar",
                "x": "record_or_period",
                "y": "score",
                "color": "target",
                "title": "Flagged Anomalies by Deviation Score",
            },
        )
        if anom_fig is not None:
            _render_plotly_chart(anom_fig, key=f"anom_chart_{turn_idx}")
        st.dataframe(anom_df, width="stretch", hide_index=True)

    explanations = anomalies.get("explanations") or []
    if explanations:
        with st.expander(f"Why these were flagged ({len(explanations)})", expanded=True):
            for reason in explanations:
                st.markdown(f"- {reason}")


def _render_single_detail_tab(
    kind: str, turn: Dict[str, Any], turn_idx: int, result_df: Optional[pd.DataFrame]
) -> None:
    """Render the contents of one assistant detail tab."""
    if kind == "table" and result_df is not None:
        st.dataframe(result_df, width="stretch", hide_index=True)
        st.download_button(
            "Download Result CSV",
            data=dataframe_to_safe_csv_bytes(result_df),
            file_name=f"datalens_result_{turn_idx}.csv",
            mime="text/csv",
            key=f"download_csv_{turn_idx}",
        )
    elif kind == "sql":
        st.code(format_sql_for_display(str(turn["sql"])), language="sql", wrap_lines=True)
    elif kind == "pandas_code":
        st.code(str(turn["pandas_code"]), language="python", wrap_lines=True)
    elif kind == "reasoning":
        st.markdown(str(turn["reasoning"]))


def _render_turn_detail_tabs(
    turn: Dict[str, Any], turn_idx: int, result_df: Optional[pd.DataFrame]
) -> None:
    """Render tabbed Data/SQL/Pandas/Reasoning views for one assistant turn."""
    tab_specs: List[Tuple[str, str]] = []
    if result_df is not None and not result_df.empty:
        tab_specs.append(("table", f"Data ({len(result_df):,} rows)"))
    for key, label in (("sql", "SQL"), ("pandas_code", "Pandas"), ("reasoning", "Reasoning")):
        if turn.get(key):
            tab_specs.append((key, label))
    if not tab_specs:
        return

    tabs = st.tabs([label for _, label in tab_specs])
    for tab, (kind, _) in zip(tabs, tab_specs):
        with tab:
            _render_single_detail_tab(kind, turn, turn_idx, result_df)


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
            '<div class="dl-insight-box"><strong>Key Insights</strong></div>',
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
        _render_plotly_chart(fig, key=f"chart_{turn_idx}")

    anomalies = turn.get("anomalies")
    if isinstance(anomalies, dict):
        _render_anomaly_section(anomalies, turn_idx)

    _render_turn_detail_tabs(turn, turn_idx, result_df)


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
            st.dataframe(build_schema_quality_df(entry), width="stretch", hide_index=True)

            st.markdown("**Data Preview (First 25 Rows)**")
            df = state["dfs"].get(entry.table_name)
            if df is not None:
                st.dataframe(df.head(25), width="stretch", hide_index=True)


def _render_sql_workbench_tab(state: MutableMapping[str, Any]) -> None:
    """Render an interactive read-only DuckDB SQL scratchpad (no API key required)."""
    catalog: DataCatalog = state["catalog"]
    selected_table = _get_selected_table(state)
    first_table = selected_table or catalog.tables[0].table_name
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

    wb_res = state.get("_workbench_result")
    if wb_res is not None:
        cache_label = "cached" if wb_res.cached else f"{wb_res.execution_ms:.1f} ms"
        st.caption(f"Returned {wb_res.row_count:,} row(s) · {cache_label}")
        st.dataframe(wb_res.dataframe, width="stretch", hide_index=True)
        if not wb_res.dataframe.empty:
            st.download_button(
                "Download SQL Result CSV",
                data=dataframe_to_safe_csv_bytes(wb_res.dataframe),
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
    configure_logging(active_settings.log_level)
    st.set_page_config(
        page_title=active_settings.app_name,
        page_icon="📊",
        layout="wide",
    )
    inject_custom_css()

    state = ensure_session_state()
    api_key_override = _render_sidebar(state, active_settings)

    st.markdown(f"# 📊 {html.escape(active_settings.app_name)}")
    st.caption(
        "Conversational DuckDB & Gemini Analytics · Verified SQL · Interactive Plotly Charts · Anomaly Detection"
    )

    catalog: DataCatalog = state["catalog"]
    if not catalog.tables:
        _render_empty_onboarding()
        return

    _render_kpi_strip(catalog)
    selected_table = _get_selected_table(state)
    if len(catalog.tables) > 1:
        scope_label = (
            f"Focused on table `{selected_table}`"
            if selected_table
            else f"Multi-table mode ({catalog.table_count} tables active)"
        )
        st.caption(f"Active scope: {scope_label} — change in sidebar under **Target Table**.")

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

            with st.chat_message("assistant"), st.status(
                "Planning & verifying query with Gemini + DuckDB...", expanded=True
            ) as status:
                try:
                    analyst = LLMAnalyst(
                        api_key=api_key_override or active_settings.gemini_api_key,
                        model=active_settings.llm_model,
                    )
                    run_conversational_turn(
                        active_prompt,
                        analyst=analyst,
                        state=state,
                        target_table=selected_table,
                    )
                    status.update(label="Analysis complete", state="complete", expanded=False)
                except (ValueError, RuntimeError) as exc:
                    status.update(
                        label="Analysis paused — action or retry needed",
                        state="error",
                        expanded=False,
                    )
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
