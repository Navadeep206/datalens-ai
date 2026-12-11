"""Plotly visualization builder constrained to configured allowed chart types."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.config import settings

SUPPORTED_PLOTLY_TYPES = frozenset(
    {"bar", "line", "scatter", "histogram", "box", "pie", "area"}
)
DEFAULT_TEMPLATE = "plotly_dark"
COLOR_PALETTE = ["#6366F1", "#22D3EE", "#10B981", "#F59E0B", "#EC4899", "#A855F7"]

_XY_CHART_BUILDERS: Dict[str, Tuple[Callable[..., go.Figure], Dict[str, Any]]] = {
    "bar": (px.bar, {}),
    "line": (px.line, {"markers": True}),
    "scatter": (px.scatter, {}),
    "area": (px.area, {}),
    "box": (px.box, {}),
    "histogram": (px.histogram, {}),
}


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


def normalize_chart_spec(
    chart_spec: Any,
    df: Optional[pd.DataFrame],
    allowed_types: Optional[Sequence[str]] = None,
    require_y: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate and normalize a chart spec against allowed types and DataFrame columns."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Cannot build chart from an empty DataFrame.")
    if not isinstance(chart_spec, dict):
        raise ValueError("chart_spec must be a dictionary.")

    configured = {
        str(t).strip().lower() for t in (allowed_types or settings.allowed_chart_types)
    }
    effective_allowed = set(SUPPORTED_PLOTLY_TYPES.intersection(configured))
    if not effective_allowed:
        effective_allowed = set(SUPPORTED_PLOTLY_TYPES)

    chart_type = str(chart_spec.get("type", "")).strip().lower()
    if chart_type not in effective_allowed:
        raise ValueError(
            f"Unsupported chart type '{chart_type}'. Allowed types: {sorted(effective_allowed)}."
        )

    x_col = _resolve_column(df, chart_spec.get("x"), required=True)
    y_needed = (chart_type != "histogram") if require_y is None else require_y
    y_col = _resolve_column(df, chart_spec.get("y"), required=y_needed)
    color_col = _resolve_column(df, chart_spec.get("color"), required=False)

    normalized: Dict[str, Any] = {"type": chart_type, "x": x_col}
    if y_col is not None:
        normalized["y"] = y_col
    if color_col is not None:
        normalized["color"] = color_col

    raw_title = chart_spec.get("title")
    if isinstance(raw_title, str) and raw_title.strip():
        normalized["title"] = raw_title.strip()

    return normalized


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
    fig.update_xaxes(
        showgrid=False,
        linecolor="rgba(148,163,184,0.2)",
        tickfont=dict(color="#94A3B8"),
    )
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
    """Build an interactive Plotly figure from a validated DataFrame and chart specification."""
    spec = normalize_chart_spec(chart_spec, df, allowed_types=allowed_types)
    chart_type = spec["type"]
    x_col = spec["x"]
    y_col = spec.get("y")
    color_col = spec.get("color")
    title = spec.get("title")

    if chart_type == "pie":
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
        builder_fn, extra_kwargs = _XY_CHART_BUILDERS[chart_type]
        fig = builder_fn(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            title=title,
            color_discrete_sequence=COLOR_PALETTE,
            **extra_kwargs,
        )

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
