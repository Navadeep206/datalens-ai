"""Session report export, schema profiling tables, and manual anomaly scan helpers."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, MutableMapping, Optional, Sequence, cast

import pandas as pd

from app.anomalies import run_anomaly_scan
from app.catalog import (
    DataCatalog,
    TableCatalogEntry,
    pick_primary_date_column,
    select_primary_table,
)
from app.config import settings
from app.llm_analyst import AnalystResponse
from app.session_manager import append_assistant_turn, append_user_turn
from app.utils import format_sql_for_display


def _append_dataset_section_markdown(
    lines: List[str], catalog: Optional[DataCatalog]
) -> None:
    """Append loaded dataset inventory and join-key summary lines."""
    if catalog is None or not catalog.tables:
        lines.append("_No datasets loaded._")
        return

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


def _append_assistant_turn_markdown(lines: List[str], turn: Dict[str, Any]) -> None:
    """Append one assistant turn's answer, insights, code, reasoning, and anomalies."""
    content = str(turn.get("content", "")).strip()
    lines.extend([f"**Answer:** {content}", ""])

    insights = turn.get("insights") or []
    if insights:
        lines.append("**Key Insights:**")
        lines.extend(f"- {item}" for item in insights)
        lines.append("")

    if turn.get("sql"):
        lines.extend(
            ["**SQL Query:**", "```sql", format_sql_for_display(str(turn["sql"])), "```", ""]
        )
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
        lines.extend(f"- {reason}" for reason in anomalies.get("explanations") or [])
        lines.append("")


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
    _append_dataset_section_markdown(lines, catalog)

    lines.extend(["", "## Conversation & Analysis", ""])
    if not messages:
        lines.append("_No conversation turns recorded._")
        return "\n".join(lines)

    turn_num = 0
    for turn in messages:
        role = str(turn.get("role", "user")).lower()
        if role == "user":
            turn_num += 1
            lines.extend([f"### Q{turn_num}: {str(turn.get('content', '')).strip()}", ""])
        else:
            _append_assistant_turn_markdown(lines, turn)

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


def build_schema_quality_df(entry: TableCatalogEntry) -> pd.DataFrame:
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
    return cast(pd.DataFrame, pd.DataFrame(rows))

