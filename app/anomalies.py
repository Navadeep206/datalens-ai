"""Numeric and time-series anomaly detection with plain-English explanations."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

from app.utils import is_numeric_metric_series, to_native_scalar

SUPPORTED_NUMERIC_METHODS = frozenset({"iqr", "zscore"})
SUPPORTED_FREQS = frozenset({"D", "W", "M"})
CONTEXT_COLUMN_CANDIDATES: Tuple[str, ...] = (
    "order_id",
    "order_date",
    "date",
    "region",
    "category",
    "product",
    "customer_id",
    "name",
)


@dataclass(frozen=True)
class NumericAnomaly:
    """Single row-level numeric outlier finding."""

    row_index: Union[int, str]
    column: str
    value: float
    method: str
    score: float
    severity: str
    reference_value: float
    lower_bound: float
    upper_bound: float
    context: Dict[str, Any]
    reason: str


@dataclass(frozen=True)
class TimeSeriesAnomaly:
    """Single period-level spike or drop finding."""

    period: str
    date_col: str
    value_col: str
    freq: str
    actual_value: float
    expected_baseline: float
    z_score: float
    pct_deviation: Optional[float]
    direction: str
    severity: str
    record_count: int
    reason: str


@dataclass(frozen=True)
class AnomalyReport:
    """Unified output from `run_anomaly_scan`."""

    summary: Dict[str, Any]
    anomalies_df: pd.DataFrame
    explanations: List[str] = field(default_factory=list)
    numeric_findings: List[NumericAnomaly] = field(default_factory=list)
    timeseries_findings: List[TimeSeriesAnomaly] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly dictionary representation."""
        return {
            "summary": dict(self.summary),
            "explanations": list(self.explanations),
            "anomalies": self.anomalies_df.to_dict(orient="records"),
        }


def _is_id_like_column(col_name: str) -> bool:
    """Return True if a column name looks like an identifier rather than a metric."""
    lower = col_name.strip().lower()
    return lower == "id" or lower.endswith("_id") or lower.startswith("id_")


def _select_numeric_columns(df: pd.DataFrame, columns: Optional[Sequence[str]]) -> List[str]:
    """Validate explicit numeric columns or auto-select metric numeric columns."""
    if columns is None:
        return [
            str(col)
            for col in df.columns
            if is_numeric_metric_series(df[col]) and not _is_id_like_column(str(col))
        ]

    selected: List[str] = []
    for col in columns:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in DataFrame.")
        if not is_numeric_metric_series(df[col]):
            raise ValueError(f"Column '{col}' is not numeric and cannot be scanned for outliers.")
        selected.append(str(col))
    return selected


def _extract_row_context(row: pd.Series, target_col: str) -> Dict[str, Any]:
    """Extract informative contextual fields from a flagged row."""
    context: Dict[str, Any] = {}
    for cand in CONTEXT_COLUMN_CANDIDATES:
        if cand != target_col and cand in row.index:
            val = to_native_scalar(row[cand])
            if val is not None:
                context[cand] = val
    return context


def _format_magnitude_phrase(value: float, reference: float) -> str:
    """Describe relative magnitude between a flagged value and a baseline reference."""
    if reference == 0:
        return f"differs from baseline 0.00 by {value:+,.2f}"
    if (value > 0 and reference > 0) or (value < 0 and reference < 0):
        ratio = abs(value) / abs(reference)
        if abs(value) > abs(reference):
            return f"is {ratio:.1f}x higher in magnitude than typical ({reference:,.2f})"
        if abs(value) < abs(reference) and ratio > 0:
            inv_ratio = abs(reference) / abs(value)
            return f"is {inv_ratio:.1f}x lower in magnitude than typical ({reference:,.2f})"
    diff = value - reference
    direction = "above" if diff > 0 else "below"
    return f"is {abs(diff):,.2f} {direction} typical ({reference:,.2f})"


def _extract_clean_numeric_series(
    df: pd.DataFrame, col: str
) -> Optional[Tuple[pd.Series, pd.Series, pd.Series]]:
    """Coerce `col` to numeric and return `(series, finite_mask, clean)` if `>= 4` valid rows."""
    series = pd.to_numeric(df[col], errors="coerce")
    finite_mask = np.isfinite(series)
    clean = series[finite_mask]
    if len(clean) < 4:
        return None
    return series, finite_mask, clean


def _build_numeric_anomaly(
    *,
    row: pd.Series,
    idx: Any,
    col: str,
    val: float,
    method: str,
    score: float,
    severity: str,
    reference_value: float,
    lower_bound: float,
    upper_bound: float,
    reason: str,
) -> NumericAnomaly:
    """Construct a normalized `NumericAnomaly` instance with row context."""
    return NumericAnomaly(
        row_index=int(idx) if isinstance(idx, (int, np.integer)) else str(idx),
        column=col,
        value=round(val, 4),
        method=method,
        score=round(score, 4),
        severity=severity,
        reference_value=round(reference_value, 4),
        lower_bound=round(lower_bound, 4),
        upper_bound=round(upper_bound, 4),
        context=_extract_row_context(row, col),
        reason=reason,
    )


def _detect_column_iqr_outliers(
    df: pd.DataFrame,
    col: str,
    iqr_multiplier: float,
) -> List[NumericAnomaly]:
    """Detect IQR fence outliers for a single numeric column."""
    extracted = _extract_clean_numeric_series(df, col)
    if extracted is None:
        return []
    series, finite_mask, clean = extracted

    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0 or np.isnan(iqr):
        return []

    median = float(clean.median())
    lower_fence = q1 - iqr_multiplier * iqr
    upper_fence = q3 + iqr_multiplier * iqr

    findings: List[NumericAnomaly] = []
    outlier_mask = finite_mask & ((series < lower_fence) | (series > upper_fence))
    for idx in df.index[outlier_mask]:
        val = float(series.loc[idx])
        if val > upper_fence:
            distance_iqr = (val - q3) / iqr
            fence_msg = f"exceeds upper IQR fence ({upper_fence:,.2f})"
        else:
            distance_iqr = (q1 - val) / iqr
            fence_msg = f"falls below lower IQR fence ({lower_fence:,.2f})"

        severity = "high" if distance_iqr >= 3.0 else "medium"
        magnitude_msg = _format_magnitude_phrase(val, median)
        reason = (
            f"Value {val:,.2f} in '{col}' {fence_msg} and {magnitude_msg} "
            f"(median {median:,.2f}, IQR {iqr:,.2f})."
        )
        findings.append(
            _build_numeric_anomaly(
                row=df.loc[idx],
                idx=idx,
                col=col,
                val=val,
                method="iqr",
                score=float(distance_iqr),
                severity=severity,
                reference_value=median,
                lower_bound=lower_fence,
                upper_bound=upper_fence,
                reason=reason,
            )
        )
    return findings


def _detect_column_zscore_outliers(
    df: pd.DataFrame,
    col: str,
    z_threshold: float,
) -> List[NumericAnomaly]:
    """Detect z-score outliers for a single numeric column."""
    extracted = _extract_clean_numeric_series(df, col)
    if extracted is None:
        return []
    series, finite_mask, clean = extracted

    mean = float(clean.mean())
    std = float(clean.std(ddof=0))
    if std <= 0 or np.isnan(std):
        return []

    median = float(clean.median())
    lower_bound = mean - z_threshold * std
    upper_bound = mean + z_threshold * std

    z_scores = (series - mean) / std
    outlier_mask = finite_mask & (z_scores.abs() > z_threshold)

    findings: List[NumericAnomaly] = []
    for idx in df.index[outlier_mask]:
        val = float(series.loc[idx])
        z_val = float(z_scores.loc[idx])
        severity = "high" if abs(z_val) >= max(5.0, z_threshold * 1.5) else "medium"
        direction = "above" if z_val > 0 else "below"
        magnitude_msg = _format_magnitude_phrase(val, mean)
        reason = (
            f"Value {val:,.2f} in '{col}' has z-score {z_val:+.2f} "
            f"({direction} threshold |z| > {z_threshold:.2f}) and {magnitude_msg} "
            f"(mean {mean:,.2f}, median {median:,.2f}, std {std:,.2f})."
        )
        findings.append(
            _build_numeric_anomaly(
                row=df.loc[idx],
                idx=idx,
                col=col,
                val=val,
                method="zscore",
                score=abs(z_val),
                severity=severity,
                reference_value=mean,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                reason=reason,
            )
        )
    return findings


def detect_numeric_anomalies(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    method: str = "iqr",
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
    max_findings: int = 100,
) -> List[NumericAnomaly]:
    """Detect outliers in numeric columns using IQR fences or z-scores.

    Args:
        df: Input DataFrame.
        columns: Optional subset of numeric columns; auto-selects non-ID numeric columns if None.
        method: Outlier detection method (`"iqr"` or `"zscore"`).
        iqr_multiplier: Multiplier applied to IQR when `method="iqr"`.
        z_threshold: Absolute z-score threshold when `method="zscore"`.
        max_findings: Maximum number of sorted findings to return.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("`df` must be a pandas DataFrame.")

    normalized_method = method.strip().lower()
    if normalized_method not in SUPPORTED_NUMERIC_METHODS:
        raise ValueError(
            f"Unsupported anomaly detection method '{method}'. "
            f"Supported methods: {sorted(SUPPORTED_NUMERIC_METHODS)}."
        )
    if iqr_multiplier <= 0:
        raise ValueError(f"iqr_multiplier must be > 0, got {iqr_multiplier}.")
    if z_threshold <= 0:
        raise ValueError(f"z_threshold must be > 0, got {z_threshold}.")
    if max_findings < 1:
        raise ValueError(f"max_findings must be >= 1, got {max_findings}.")

    target_columns = _select_numeric_columns(df, columns)
    if df.empty or not target_columns:
        return []

    all_findings: List[NumericAnomaly] = []
    for col in target_columns:
        if normalized_method == "iqr":
            all_findings.extend(_detect_column_iqr_outliers(df, col, iqr_multiplier))
        else:
            all_findings.extend(_detect_column_zscore_outliers(df, col, z_threshold))

    all_findings.sort(key=lambda item: item.score, reverse=True)
    return all_findings[:max_findings]


def _aggregate_timeseries_periods(
    df: pd.DataFrame, date_col: str, value_col: str, normalized_freq: str
) -> pd.DataFrame:
    """Parse dates and aggregate `value_col` sums per period."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
    numeric_vals = pd.to_numeric(df[value_col], errors="coerce")
    valid_mask = parsed_dates.notna() & np.isfinite(numeric_vals)

    if not valid_mask.any():
        if df[date_col].notna().any():
            raise ValueError(
                f"Column '{date_col}' could not be parsed as valid dates/timestamps."
            )
        return cast(
            pd.DataFrame, pd.DataFrame(columns=["period", "actual_value", "record_count"])
        )

    work = pd.DataFrame(
        {
            "period": parsed_dates[valid_mask].dt.to_period(normalized_freq),
            "value": numeric_vals[valid_mask],
        }
    )
    agg_df = (
        work.groupby("period", as_index=False)
        .agg(actual_value=("value", "sum"), record_count=("value", "count"))
        .sort_values("period")
        .reset_index(drop=True)
    )
    return cast(pd.DataFrame, agg_df)


def _compute_baseline_and_spread(values: pd.Series) -> Optional[Tuple[float, float]]:
    """Compute period mean/std with median/MAD fallback when std is zero."""
    mean_val = float(values.mean())
    std_val = float(values.std(ddof=0))
    if std_val > 0 and not np.isnan(std_val):
        return mean_val, std_val

    median_val = float(values.median())
    mad = float((values - median_val).abs().median())
    scale = 1.4826 * mad
    if scale <= 0 or np.isnan(scale):
        return None
    return median_val, scale


def _score_timeseries_periods(
    aggregated: pd.DataFrame,
    baseline: float,
    spread: float,
    date_col: str,
    value_col: str,
    normalized_freq: str,
    z_threshold: float,
) -> List[TimeSeriesAnomaly]:
    """Flag aggregated periods exceeding `z_threshold` and format explanations."""
    findings: List[TimeSeriesAnomaly] = []
    for _, row in aggregated.iterrows():
        actual = float(row["actual_value"])
        z_score = (actual - baseline) / spread
        if abs(z_score) < z_threshold:
            continue

        direction = "spike" if z_score > 0 else "drop"
        pct_dev = ((actual - baseline) / abs(baseline)) * 100.0 if baseline != 0 else None
        pct_str = f" ({pct_dev:+.1f}% vs. baseline)" if pct_dev is not None else ""
        severity = "high" if abs(z_score) >= max(3.0, z_threshold * 1.5) else "medium"
        period_str = str(row["period"])

        reason = (
            f"Period {period_str} showed a {direction} in '{value_col}': "
            f"actual {actual:,.2f} vs. expected baseline {baseline:,.2f}"
            f"{pct_str}, z-score {z_score:+.2f} across {int(row['record_count'])} records."
        )
        findings.append(
            TimeSeriesAnomaly(
                period=period_str,
                date_col=date_col,
                value_col=value_col,
                freq=normalized_freq,
                actual_value=round(actual, 4),
                expected_baseline=round(baseline, 4),
                z_score=round(float(z_score), 4),
                pct_deviation=round(float(pct_dev), 2) if pct_dev is not None else None,
                direction=direction,
                severity=severity,
                record_count=int(row["record_count"]),
                reason=reason,
            )
        )

    findings.sort(key=lambda item: abs(item.z_score), reverse=True)
    return findings


def detect_timeseries_anomalies(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    freq: str = "M",
    z_threshold: float = 2.0,
) -> List[TimeSeriesAnomaly]:
    """Aggregate a metric over time periods and flag sharp spikes or drops."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("`df` must be a pandas DataFrame.")
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in DataFrame.")
    if value_col not in df.columns:
        raise ValueError(f"Value column '{value_col}' not found in DataFrame.")
    if not is_numeric_metric_series(df[value_col]):
        raise ValueError(f"Value column '{value_col}' must be numeric.")

    normalized_freq = freq.strip().upper()
    if normalized_freq not in SUPPORTED_FREQS:
        raise ValueError(
            f"Unsupported frequency '{freq}'. Supported frequencies: {sorted(SUPPORTED_FREQS)}."
        )
    if z_threshold <= 0:
        raise ValueError(f"z_threshold must be > 0, got {z_threshold}.")
    if df.empty:
        return []

    aggregated = _aggregate_timeseries_periods(df, date_col, value_col, normalized_freq)
    if len(aggregated) < 4:
        return []

    stats = _compute_baseline_and_spread(aggregated["actual_value"].astype(float))
    if stats is None:
        return []

    baseline, spread = stats
    return _score_timeseries_periods(
        aggregated=aggregated,
        baseline=baseline,
        spread=spread,
        date_col=date_col,
        value_col=value_col,
        normalized_freq=normalized_freq,
        z_threshold=z_threshold,
    )


def _pick_default_timeseries_value_col(
    df: pd.DataFrame, numeric_cols: Optional[Sequence[str]]
) -> Optional[str]:
    """Select the primary numeric metric column for unified time-series scanning."""
    candidates = _select_numeric_columns(df, numeric_cols)
    if not candidates:
        return None
    for preferred in ("revenue", "amount", "sales", "total", "value"):
        if preferred in candidates:
            return preferred
    return candidates[0]


def _build_anomalies_dataframe(
    numeric_findings: Sequence[NumericAnomaly],
    ts_findings: Sequence[TimeSeriesAnomaly],
) -> pd.DataFrame:
    """Assemble numeric and time-series anomalies into a single display-ready DataFrame."""
    rows: List[Dict[str, Any]] = []

    for num_item in numeric_findings:
        row: Dict[str, Any] = {
            "anomaly_type": "numeric",
            "target": num_item.column,
            "record_or_period": f"row {num_item.row_index}",
            "value": num_item.value,
            "baseline_or_bounds": f"[{num_item.lower_bound:,.2f}, {num_item.upper_bound:,.2f}]",
            "method": num_item.method,
            "score": num_item.score,
            "severity": num_item.severity,
            "reason": num_item.reason,
        }
        for ctx_key, ctx_val in num_item.context.items():
            row[ctx_key] = ctx_val
        rows.append(row)

    for ts_item in ts_findings:
        rows.append(
            {
                "anomaly_type": "timeseries",
                "target": ts_item.value_col,
                "record_or_period": ts_item.period,
                "value": ts_item.actual_value,
                "baseline_or_bounds": f"baseline {ts_item.expected_baseline:,.2f} ({ts_item.direction})",
                "method": f"period_{ts_item.freq.lower()}_zscore",
                "score": round(abs(ts_item.z_score), 4),
                "severity": ts_item.severity,
                "reason": ts_item.reason,
            }
        )

    if not rows:
        return cast(
            pd.DataFrame,
            pd.DataFrame(
                columns=[
                    "anomaly_type",
                    "target",
                    "record_or_period",
                    "value",
                    "baseline_or_bounds",
                    "method",
                    "score",
                    "severity",
                    "reason",
                ]
            ),
        )

    return cast(pd.DataFrame, pd.DataFrame(rows))


def run_anomaly_scan(
    df: pd.DataFrame,
    date_col: Optional[str] = None,
    numeric_cols: Optional[Sequence[str]] = None,
    method: str = "iqr",
    value_col: Optional[str] = None,
    freq: str = "M",
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
    ts_z_threshold: float = 2.0,
    max_findings: int = 100,
) -> AnomalyReport:
    """Run numeric and optional time-series anomaly detection in one unified scan."""
    scanned_cols = _select_numeric_columns(df, numeric_cols)
    numeric_findings = detect_numeric_anomalies(
        df=df,
        columns=numeric_cols,
        method=method,
        iqr_multiplier=iqr_multiplier,
        z_threshold=z_threshold,
        max_findings=max_findings,
    )

    ts_findings: List[TimeSeriesAnomaly] = []
    ts_value_col: Optional[str] = None
    if date_col is not None:
        ts_value_col = value_col or _pick_default_timeseries_value_col(df, numeric_cols)
        if ts_value_col is not None:
            ts_findings = detect_timeseries_anomalies(
                df=df,
                date_col=date_col,
                value_col=ts_value_col,
                freq=freq,
                z_threshold=ts_z_threshold,
            )

    anomalies_df = _build_anomalies_dataframe(numeric_findings, ts_findings)
    explanations = [item.reason for item in numeric_findings] + [
        item.reason for item in ts_findings
    ]
    high_count = sum(1 for item in numeric_findings if item.severity == "high") + sum(
        1 for item in ts_findings if item.severity == "high"
    )

    summary = {
        "total_anomalies": len(numeric_findings) + len(ts_findings),
        "numeric_anomalies": len(numeric_findings),
        "timeseries_anomalies": len(ts_findings),
        "high_severity_count": high_count,
        "columns_scanned": scanned_cols,
        "method": method.strip().lower(),
        "date_col": date_col,
        "value_col": ts_value_col,
        "freq": freq.strip().upper() if date_col is not None else None,
    }

    return AnomalyReport(
        summary=summary,
        anomalies_df=anomalies_df,
        explanations=explanations,
        numeric_findings=numeric_findings,
        timeseries_findings=ts_findings,
    )
