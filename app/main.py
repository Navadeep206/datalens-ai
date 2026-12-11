"""Streamlit UI entrypoint for DataLens AI."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, MutableMapping, Optional, Sequence

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.anomalies import run_anomaly_scan  # noqa: E402
from app.catalog import YEAR_MONTH_RE, DataCatalog, TableCatalogEntry  # noqa: E402
from app.charts import build_chart_safe  # noqa: E402
from app.config import settings  # noqa: E402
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

EXAMPLE_PROMPTS: Sequence[str] = (
    "Which region generated the highest revenue?",
    "Show monthly sales trends",
    "Which products are underperforming?",
    "What are the top five customers?",
    "Detect anomalies in the dataset",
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


def _pick_primary_date_column(entry: TableCatalogEntry) -> Optional[str]:
    """Find a date-like column suitable for time-series anomaly scanning."""
    for col_name, col_q in entry.quality.columns.items():
        if col_q.date_range is not None and not YEAR_MONTH_RE.match(col_q.date_range.min):
            return col_name
    return None


def run_manual_anomaly_scan_turn(
    state: MutableMapping[str, Any],
    table_name: Optional[str] = None,
    method: str = "iqr",
) -> AnalystResponse:
    """Run deterministic anomaly detection directly and record an assistant turn."""
    catalog: DataCatalog = state["catalog"]
    if not catalog.tables:
        raise ValueError("No datasets are loaded.")

    target_entry = (
        next((t for t in catalog.tables if t.table_name == table_name), catalog.tables[0])
        if table_name
        else max(catalog.tables, key=lambda t: t.row_count)
    )
    df = state["dfs"][target_entry.table_name]
    date_col = _pick_primary_date_column(target_entry)
    report = run_anomaly_scan(df, date_col=date_col, method=method)

    total = report.summary["total_anomalies"]
    answer = (
        f"Completed anomaly scan on `{target_entry.table_name}` ({method.upper()}): "
        f"found **{total}** potential anomaly finding(s) "
        f"({report.summary['numeric_anomalies']} numeric, "
        f"{report.summary['timeseries_anomalies']} time-series)."
    )
    insights = report.explanations[:3] if report.explanations else [
        f"No statistical outliers exceeded the {method.upper()} threshold in `{target_entry.table_name}`."
    ]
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
    """Retrieve the full DataFrame for a turn via cached DuckDB SQL or preview fallback."""
    sql = turn.get("sql")
    if sql:
        try:
            res = execute_sql(state["con"], sql, use_cache=True)
            return res.dataframe
        except (ValueError, RuntimeError):
            pass

    preview = turn.get("result_preview")
    if isinstance(preview, dict) and preview.get("sample_rows"):
        return pd.DataFrame(preview["sample_rows"])
    return None


def _render_sidebar(state: MutableMapping[str, Any]) -> Optional[str]:
    """Render dataset upload, quality summary, and session controls in the sidebar."""
    with st.sidebar:
        st.title(f"📊 {settings.app_name}")
        st.caption(f"Model: `{settings.llm_model}` · Max upload: {settings.max_upload_mb} MB")

        api_key_override = st.text_input(
            "OpenAI API Key (optional)",
            type="password",
            placeholder="Uses OPENAI_API_KEY from .env if blank",
            help="Leave blank to use OPENAI_API_KEY configured in your .env file.",
        ).strip()

        if not settings.has_openai_api_key and not api_key_override:
            st.warning(
                "`OPENAI_API_KEY` is not set. Add it in `.env` or paste a key above to ask AI questions. "
                "Data preview and anomaly scans still work."
            )

        st.divider()
        st.subheader("Datasets")

        uploaded_files = st.file_uploader(
            "Upload CSV files",
            type=["csv"],
            accept_multiple_files=True,
            help=f"Upload one or more CSV files (up to {settings.max_upload_mb} MB each).",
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

        sample_paths = get_sample_data_paths()
        if sample_paths:
            if st.button("Load Sample Data", width="stretch", help="Load sales_data.csv & regional_targets.csv"):
                batch = load_datasets_into_session(sample_paths, state=state)
                state["_last_batch_errors"] = batch.errors
                state["_last_batch_warnings"] = batch.warnings
                st.rerun()

        for fname, err_msg in (state.get("_last_batch_errors") or {}).items():
            st.error(f"**{fname}**: {err_msg}")
        for warn_msg in state.get("_last_batch_warnings") or []:
            st.warning(warn_msg)

        catalog: DataCatalog = state["catalog"]
        if catalog.tables:
            st.markdown(f"**Loaded Tables ({catalog.table_count})**")
            for entry in catalog.tables:
                total_missing = sum(c.missing_count for c in entry.quality.columns.values())
                dups = entry.quality.duplicate_row_count
                st.markdown(
                    f"- **`{entry.table_name}`** (`{entry.filename}`)  \n"
                    f"  {entry.row_count:,} rows · {entry.column_count} cols · "
                    f"{total_missing} missing · {dups} dup(s)"
                )

            if catalog.join_keys:
                join_labels = ", ".join(f"`{jk.column_name}`" for jk in catalog.join_keys)
                st.info(f"Detected join key(s): {join_labels}")

            st.divider()
            if st.button("Run Anomaly Scan", width="stretch"):
                run_manual_anomaly_scan_turn(state=state)
                st.rerun()
        else:
            st.info("No CSV datasets loaded yet.")

        st.divider()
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
            report_md = build_session_markdown_report(state["messages"], catalog)
            st.download_button(
                "Download Session Summary (.md)",
                data=report_md,
                file_name="datalens_session_summary.md",
                mime="text/markdown",
                width="stretch",
            )

    return api_key_override or None


def _render_data_preview_expander(state: MutableMapping[str, Any]) -> None:
    """Render a collapsible preview of loaded tables, schemas, and quality stats."""
    catalog: DataCatalog = state["catalog"]
    if not catalog.tables:
        return

    with st.expander("Data Preview & Schema", expanded=False):
        tabs = st.tabs([f"{entry.table_name} ({entry.row_count:,} rows)" for entry in catalog.tables])
        for tab, entry in zip(tabs, catalog.tables):
            with tab:
                total_missing = sum(c.missing_count for c in entry.quality.columns.values())
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Rows", f"{entry.row_count:,}")
                c2.metric("Columns", entry.column_count)
                c3.metric("Missing Cells", total_missing)
                c4.metric("Duplicate Rows", entry.quality.duplicate_row_count)

                st.markdown("**Schema & Quality**")
                st.dataframe(_build_schema_quality_df(entry), width="stretch", hide_index=True)

                st.markdown("**Sample Rows**")
                df = state["dfs"].get(entry.table_name)
                if df is not None:
                    st.dataframe(df.head(10), width="stretch")


def _render_assistant_turn(
    turn: Dict[str, Any],
    turn_idx: int,
    state: MutableMapping[str, Any],
) -> None:
    """Render a structured assistant response including charts, SQL, CSV export, and anomalies."""
    st.markdown(turn["content"])

    insights = turn.get("insights") or []
    if insights:
        st.markdown("**Key Insights**")
        for item in insights:
            st.markdown(f"- {item}")

    result_df = _fetch_full_result_df(turn, state)

    fig = build_chart_safe(result_df, turn.get("chart"))
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, key=f"chart_{turn_idx}")

    has_sql = bool(turn.get("sql"))
    has_pandas = bool(turn.get("pandas_code"))
    has_table = result_df is not None and not result_df.empty

    if has_sql or has_pandas or has_table:
        tab_labels: List[str] = []
        if has_table:
            tab_labels.append(f"Result Table ({len(result_df):,} rows)")
        if has_sql:
            tab_labels.append("SQL Query")
        if has_pandas:
            tab_labels.append("Pandas Code")

        tabs = st.tabs(tab_labels)
        tab_ptr = 0

        if has_table and result_df is not None:
            with tabs[tab_ptr]:
                st.dataframe(result_df, width="stretch")
                csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Result CSV",
                    data=csv_bytes,
                    file_name=f"datalens_result_{turn_idx}.csv",
                    mime="text/csv",
                    key=f"download_csv_{turn_idx}",
                )
            tab_ptr += 1

        if has_sql:
            with tabs[tab_ptr]:
                st.code(str(turn["sql"]), language="sql")
            tab_ptr += 1

        if has_pandas:
            with tabs[tab_ptr]:
                st.code(str(turn["pandas_code"]), language="python")

    anomalies = turn.get("anomalies")
    if isinstance(anomalies, dict):
        summary = anomalies.get("summary") or {}
        st.markdown(
            f"**Anomaly Findings:** {summary.get('total_anomalies', 0)} total "
            f"(high severity: {summary.get('high_severity_count', 0)})"
        )
        for reason in anomalies.get("explanations") or []:
            st.markdown(f"- {reason}")
        records = anomalies.get("records") or []
        if records:
            anomalies_df = pd.DataFrame(records)
            st.dataframe(anomalies_df, width="stretch", hide_index=True)

    if turn.get("reasoning"):
        with st.expander("Reasoning & Assumptions"):
            st.markdown(str(turn["reasoning"]))


def main() -> None:
    """Render the DataLens AI Streamlit application."""
    st.set_page_config(
        page_title=settings.app_name,
        page_icon="📊",
        layout="wide",
    )

    state = ensure_session_state()
    api_key_override = _render_sidebar(state)

    st.title(f"📊 {settings.app_name}")
    st.caption("Ask natural-language questions over your CSV datasets with DuckDB, Plotly, and grounded AI analysis.")

    catalog: DataCatalog = state["catalog"]
    if not catalog.tables:
        st.info(
            "Upload one or more CSV files in the sidebar (or click **Load Sample Data**) to start analyzing."
        )
        return

    _render_data_preview_expander(state)

    st.markdown("**Try an example question:**")
    chip_cols = st.columns(len(EXAMPLE_PROMPTS))
    for idx, (col, prompt_text) in enumerate(zip(chip_cols, EXAMPLE_PROMPTS)):
        with col:
            if st.button(prompt_text, key=f"example_prompt_{idx}", width="stretch"):
                state["_pending_prompt"] = prompt_text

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
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing data and verifying results..."):
                try:
                    analyst = LLMAnalyst(api_key=api_key_override)
                    run_conversational_turn(active_prompt, analyst=analyst, state=state)
                except ValueError as exc:
                    st.error(str(exc))
                    return
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")
                    return

        st.rerun()


if __name__ == "__main__":
    main()
