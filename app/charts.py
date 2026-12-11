"""Plotly visualization builder constrained to configured allowed chart types."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.config import settings

SUPPORTED_PLOTLY_TYPES = frozenset(
    {"bar", "line", "scatter", "histogram", "box", "pie", "area"}
)
DEFAULT_TEMPLATE = "plotly_dark"
COLOR_PALETTE = ["#6366F1", "#22D3EE", "#10B981", "#F59E0B", "#EC4899", "#A855F7"]


def _resolve_column(df: pd.DataFrame, col_name: Any, required: bool = True) -> Optional[str]:
    """Resolve a column name case-insensitively against a DataFrame."""
    if col_name is None:
        if required:
            raise ValueError("Required chart column cannot be None.")
        return None

    raw = str(col_name).strip()
    if not raw or raw.lower() == "null":
        if required:
            raise ValueError("Required chart column cannot be empty.")
        return None

    lookup = {str(col).lower(): str(col) for col in df.columns}
    resolved = lookup.get(raw.lower())
    if resolved is None:
        if required:
            raise ValueError(
                f"Chart column '{raw}' not found in query results. "
                f"Available columns: {list(df.columns)}."
            )
        return None
    return resolved


def _apply_standard_layout(fig: go.Figure, title: Optional[str]) -> go.Figure:
    """Apply clean, responsive DataLens styling to a Plotly figure."""
    fig.update_layout(
        template=DEFAULT_TEMPLATE,
        title=dict(
            text=title or "",
            font=dict(size=16, color="#F8FAFC"),
            x=0.0,
            xanchor="left",
        )
        if title
        else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1", size=12),
        colorway=COLOR_PALETTE,
        margin=dict(l=36, r=20, t=54 if title else 24, b=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="closest",
        autosize=True,
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(148,163,184,0.2)", tickfont=dict(color="#94A3B8"))
    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.12)",
        zerolinecolor="rgba(148,163,184,0.2)",
        tickfont=dict(color="#94A3B8"),
    )
    return fig


def build_chart(
    df: pd.DataFrame,
    chart_spec: Dict[str, Any],
    allowed_types: Optional[Sequence[str]] = None,
) -> go.Figure:
    """Build an interactive Plotly figure from a validated DataFrame and chart specification.

    Args:
        df: Query result DataFrame to visualize.
        chart_spec: Dictionary containing `type`, `x`, optional `y`, `color`, and `title`.
        allowed_types: Optional override of allowed chart type strings.

    Returns:
        Configured `plotly.graph_objects.Figure`.

    Raises:
        ValueError: If `df` is empty, `chart_spec` is invalid, or columns are missing.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Cannot build chart from an empty DataFrame.")
    if not isinstance(chart_spec, dict):
        raise ValueError("chart_spec must be a dictionary.")

    configured = {
        str(t).strip().lower() for t in (allowed_types or settings.allowed_chart_types)
    }
    effective_allowed = SUPPORTED_PLOTLY_TYPES.intersection(configured)
    if not effective_allowed:
        effective_allowed = set(SUPPORTED_PLOTLY_TYPES)

    chart_type = str(chart_spec.get("type", "")).strip().lower()
    if chart_type not in effective_allowed:
        raise ValueError(
            f"Unsupported chart type '{chart_type}'. Allowed types: {sorted(effective_allowed)}."
        )

    x_col = _resolve_column(df, chart_spec.get("x"), required=True)
    y_required = chart_type != "histogram"
    y_col = _resolve_column(df, chart_spec.get("y"), required=y_required)
    color_col = _resolve_column(df, chart_spec.get("color"), required=False)

    raw_title = chart_spec.get("title")
    title = str(raw_title).strip() if isinstance(raw_title, str) and raw_title.strip() else None

    if chart_type == "bar":
        fig = px.bar(
            df, x=x_col, y=y_col, color=color_col, title=title, color_discrete_sequence=COLOR_PALETTE
        )
    elif chart_type == "line":
        fig = px.line(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            markers=True,
            title=title,
            color_discrete_sequence=COLOR_PALETTE,
        )
    elif chart_type == "scatter":
        fig = px.scatter(
            df, x=x_col, y=y_col, color=color_col, title=title, color_discrete_sequence=COLOR_PALETTE
        )
    elif chart_type == "area":
        fig = px.area(
            df, x=x_col, y=y_col, color=color_col, title=title, color_discrete_sequence=COLOR_PALETTE
        )
    elif chart_type == "box":
        fig = px.box(
            df, x=x_col, y=y_col, color=color_col, title=title, color_discrete_sequence=COLOR_PALETTE
        )
    elif chart_type == "histogram":
        fig = px.histogram(
            df, x=x_col, y=y_col, color=color_col, title=title, color_discrete_sequence=COLOR_PALETTE
        )
    elif chart_type == "pie":
        fig = px.pie(
            df,
            names=x_col,
            values=y_col,
            color=color_col,
            title=title,
            hole=0.38,
            color_discrete_sequence=COLOR_PALETTE,
        )
    else:
        raise ValueError(f"Unsupported chart type '{chart_type}'.")

    return _apply_standard_layout(fig, title)


def build_chart_safe(
    df: Optional[pd.DataFrame],
    chart_spec: Optional[Dict[str, Any]],
    allowed_types: Optional[Sequence[str]] = None,
) -> Optional[go.Figure]:
    """Build a Plotly figure, returning None instead of raising on invalid/empty inputs."""
    if df is None or not isinstance(chart_spec, dict):
        return None
    try:
        return build_chart(df=df, chart_spec=chart_spec, allowed_types=allowed_types)
    except ValueError:
        return None
