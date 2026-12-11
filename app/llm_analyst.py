"""LLM-powered data analyst orchestrating grounded SQL, anomalies, and insights."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import duckdb
import pandas as pd
from google import genai
from google.genai import types

from app.anomalies import AnomalyReport, run_anomaly_scan
from app.catalog import DataCatalog, YEAR_MONTH_RE, build_data_catalog
from app.config import settings
from app.query_engine import QueryResult, execute_sql

ALLOWED_LLM_CHART_TYPES = frozenset({"bar", "line", "pie", "scatter"})
MAX_SQL_RETRIES = 2
MAX_HISTORY_MESSAGES = 6
MAX_PREVIEW_ROWS_FOR_LLM = 40

CompletionFn = Callable[[List[Dict[str, str]]], str]


@dataclass(frozen=True)
class AnalystPlan:
    """Intermediate structured plan produced in Step 1."""

    sql: Optional[str]
    pandas_code: Optional[str]
    chart: Optional[Dict[str, Any]]
    needs_anomaly_scan: bool
    initial_reasoning: str


@dataclass(frozen=True)
class AnalystResponse:
    """Final grounded response returned by the LLM analyst."""

    answer: str
    insights: List[str]
    sql: Optional[str] = None
    pandas_code: Optional[str] = None
    chart: Optional[Dict[str, Any]] = None
    reasoning: str = ""
    needs_anomaly_scan: bool = False
    query_result: Optional[QueryResult] = None
    anomaly_report: Optional[AnomalyReport] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "answer": self.answer,
            "insights": list(self.insights),
            "sql": self.sql,
            "pandas_code": self.pandas_code,
            "chart": dict(self.chart) if self.chart is not None else None,
            "reasoning": self.reasoning,
            "needs_anomaly_scan": self.needs_anomaly_scan,
            "error": self.error,
        }


def parse_json_response(raw_text: str) -> Dict[str, Any]:
    """Parse JSON from an LLM completion, handling markdown code fences and surrounding prose."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("LLM returned an empty response.")

    cleaned = raw_text.strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Strip markdown ```json ... ``` or ``` ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        fenced_body = fence_match.group(1).strip()
        try:
            parsed = json.loads(fenced_body)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Extract outermost JSON object braces
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = cleaned[first_brace : last_brace + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise ValueError(f"LLM returned malformed JSON: {cleaned[:200]}")


def validate_chart_spec(
    chart_spec: Any,
    df: Optional[pd.DataFrame],
    allowed_types: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Validate a chart spec against allowed chart types and DataFrame columns."""
    if not isinstance(chart_spec, dict) or df is None or df.empty:
        return None

    configured_allowed = set(t.lower() for t in (allowed_types or settings.allowed_chart_types))
    effective_allowed = ALLOWED_LLM_CHART_TYPES.intersection(configured_allowed)
    if not effective_allowed:
        effective_allowed = set(ALLOWED_LLM_CHART_TYPES)

    chart_type = str(chart_spec.get("type", "")).strip().lower()
    if chart_type not in effective_allowed:
        return None

    col_lookup = {str(col).lower(): str(col) for col in df.columns}
    raw_x = chart_spec.get("x")
    raw_y = chart_spec.get("y")
    if not isinstance(raw_x, str) or not isinstance(raw_y, str):
        return None

    resolved_x = col_lookup.get(raw_x.strip().lower())
    resolved_y = col_lookup.get(raw_y.strip().lower())
    if resolved_x is None or resolved_y is None:
        return None

    validated: Dict[str, Any] = {
        "type": chart_type,
        "x": resolved_x,
        "y": resolved_y,
    }

    raw_color = chart_spec.get("color")
    if isinstance(raw_color, str) and raw_color.strip():
        resolved_color = col_lookup.get(raw_color.strip().lower())
        if resolved_color is not None:
            validated["color"] = resolved_color

    raw_title = chart_spec.get("title")
    if isinstance(raw_title, str) and raw_title.strip():
        validated["title"] = raw_title.strip()

    return validated


def _normalize_optional_str(value: Any) -> Optional[str]:
    """Normalize optional string fields from JSON responses."""
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.lower() != "null" else None


def _normalize_insights(raw_insights: Any, fallback_answer: str) -> List[str]:
    """Ensure insights are a clean list of 2 to 4 concise strings."""
    if isinstance(raw_insights, list):
        items = [str(item).strip() for item in raw_insights if str(item).strip()]
    elif isinstance(raw_insights, str) and raw_insights.strip():
        items = [raw_insights.strip()]
    else:
        items = []

    if len(items) > 4:
        items = items[:4]
    while len(items) < 2 and fallback_answer.strip():
        if len(items) == 0:
            items.append(fallback_answer.strip())
        else:
            items.append("Metrics above are computed directly from the active DuckDB dataset.")
            break
    return items


def _format_chat_history(chat_history: Optional[Sequence[Dict[str, str]]]) -> str:
    """Format recent chat turns concisely for prompt context."""
    if not chat_history:
        return "None"
    recent = chat_history[-MAX_HISTORY_MESSAGES:]
    lines = []
    for msg in recent:
        role = str(msg.get("role", "user")).upper()
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content[:1200]}")
    return "\n".join(lines) if lines else "None"


def _build_plan_messages(
    question: str,
    catalog_context: str,
    chat_history: Optional[Sequence[Dict[str, str]]],
) -> List[Dict[str, str]]:
    """Construct Step 1 prompt messages asking the LLM for a structured analysis plan."""
    system_prompt = (
        "You are DataLens AI, an expert senior data analyst. "
        "Your job is to create a grounded execution plan in strict JSON.\n"
        "Rules:\n"
        "1. Write read-only DuckDB SQL starting with SELECT or WITH using ONLY exact table "
        "and column names from the provided schema.\n"
        "2. Never invent tables or columns. If joining a YYYY-MM-DD date string column with "
        "a YYYY-MM month column, use SUBSTR(CAST(date_col AS VARCHAR), 1, 7) = month_col.\n"
        "3. Set `needs_anomaly_scan` to true if the user asks about anomalies, outliers, "
        "unusual spikes/drops, data errors, or suspicious records.\n"
        "4. Optionally provide a complementary `pandas_code` snippet using `dfs['table_name']` "
        "assigning to `result`, or null.\n"
        "5. Choose a `chart` spec ONLY from types: 'bar', 'line', 'pie', 'scatter', referencing "
        "exact output column names from your SQL query (or null if a chart is unhelpful).\n"
        "6. Respond ONLY with a valid JSON object matching:\n"
        "{\n"
        '  "sql": string or null,\n'
        '  "pandas_code": string or null,\n'
        '  "chart": {"type": "bar|line|pie|scatter", "x": "col", "y": "col", "color": "optional_col or null", "title": "Chart Title"} or null,\n'
        '  "needs_anomaly_scan": boolean,\n'
        '  "initial_reasoning": string\n'
        "}"
    )

    user_prompt = (
        f"DATASET CATALOG & QUALITY:\n{catalog_context}\n\n"
        f"RECENT CHAT HISTORY:\n{_format_chat_history(chat_history)}\n\n"
        f"USER QUESTION:\n{question}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _build_sql_retry_messages(
    question: str,
    catalog_context: str,
    failed_sql: str,
    error_message: str,
) -> List[Dict[str, str]]:
    """Construct self-correction prompt messages after a failed SQL execution."""
    system_prompt = (
        "You are DataLens AI. Your previous DuckDB SQL query failed. "
        "Fix the SQL using ONLY valid table and column names from the schema and read-only "
        "SELECT/WITH syntax.\n"
        "Respond ONLY with a valid JSON object:\n"
        "{\n"
        '  "sql": string,\n'
        '  "pandas_code": string or null,\n'
        '  "chart": {"type": "bar|line|pie|scatter", "x": "col", "y": "col", "color": "optional_col or null", "title": "Chart Title"} or null,\n'
        '  "needs_anomaly_scan": boolean,\n'
        '  "initial_reasoning": string\n'
        "}"
    )
    user_prompt = (
        f"DATASET CATALOG:\n{catalog_context}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        f"FAILED SQL:\n{failed_sql}\n\n"
        f"DUCKDB ERROR:\n{error_message}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _serialize_query_result_for_llm(query_result: Optional[QueryResult]) -> str:
    """Serialize executed SQL results compactly so Step 2 synthesis stays grounded."""
    if query_result is None:
        return "No SQL query was executed."

    df = query_result.dataframe
    preview_df = df.head(MAX_PREVIEW_ROWS_FOR_LLM)
    records = json.loads(preview_df.to_json(orient="records", date_format="iso"))
    payload = {
        "sql_used": query_result.sql_used,
        "columns": list(df.columns),
        "row_count": query_result.row_count,
        "truncated_by_row_limit": query_result.truncated,
        "preview_rows_count": len(records),
        "rows": records,
    }
    return json.dumps(payload, indent=2)


def _serialize_anomaly_report_for_llm(report: Optional[AnomalyReport]) -> str:
    """Serialize anomaly scan findings concisely for Step 2 synthesis."""
    if report is None:
        return "No anomaly scan was run."

    payload = {
        "summary": report.summary,
        "explanations": report.explanations[:15],
    }
    return json.dumps(payload, indent=2, default=str)


def _build_synthesis_messages(
    question: str,
    catalog_context: str,
    plan: AnalystPlan,
    query_result: Optional[QueryResult],
    anomaly_report: Optional[AnomalyReport],
) -> List[Dict[str, str]]:
    """Construct Step 2 prompt messages to synthesize a grounded final answer."""
    system_prompt = (
        "You are DataLens AI, an expert data analyst. "
        "Synthesize a clear, accurate response strictly grounded in the executed query "
        "results and anomaly findings provided.\n"
        "Rules:\n"
        "1. NEVER invent numbers, rows, or entities that are not present in the executed results.\n"
        "2. Provide 2 to 4 concise, actionable business insights in `insights`.\n"
        "3. In `reasoning`, explain step-by-step why this metric/SQL/chart or anomaly method "
        "was chosen, and note any caveats (e.g., row truncation or anomalies).\n"
        "4. Respond ONLY with a valid JSON object:\n"
        "{\n"
        '  "answer": string,\n'
        '  "insights": [string, ...],\n'
        '  "reasoning": string\n'
        "}"
    )

    user_prompt = (
        f"USER QUESTION:\n{question}\n\n"
        f"INITIAL PLAN REASONING:\n{plan.initial_reasoning}\n\n"
        f"DATASET CONTEXT:\n{catalog_context}\n\n"
        f"EXECUTED SQL RESULT:\n{_serialize_query_result_for_llm(query_result)}\n\n"
        f"ANOMALY SCAN RESULT:\n{_serialize_anomaly_report_for_llm(anomaly_report)}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _pick_anomaly_target_from_catalog(
    con: duckdb.DuckDBPyConnection,
    catalog: Optional[DataCatalog],
    dfs: Optional[Dict[str, pd.DataFrame]],
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Select the primary DataFrame and optional date column for anomaly scanning."""
    if catalog is not None and catalog.tables:
        # Prefer the largest table with numeric columns
        ranked = sorted(catalog.tables, key=lambda t: t.row_count, reverse=True)
        chosen_entry = ranked[0]
        table_name = chosen_entry.table_name

        date_col: Optional[str] = None
        for col_name, col_q in chosen_entry.quality.columns.items():
            if col_q.date_range is not None and not YEAR_MONTH_RE.match(col_q.date_range.min):
                date_col = col_name
                break

        if dfs and table_name in dfs:
            return dfs[table_name], date_col
        df = con.execute(f'SELECT * FROM "{table_name}"').df()
        return df, date_col

    if dfs:
        first_name = next(iter(dfs))
        return dfs[first_name], None

    tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    if not tables:
        return None, None
    return con.execute(f'SELECT * FROM "{tables[0]}"').df(), None


def _split_messages_for_gemini(messages: Sequence[Dict[str, str]]) -> Tuple[Optional[str], str]:
    """Extract system instruction and formatted user content for Gemini generate_content."""
    system_parts: List[str] = []
    content_parts: List[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            system_parts.append(content)
        elif role == "assistant":
            content_parts.append(f"Assistant:\n{content}")
        else:
            content_parts.append(content)

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    user_contents = "\n\n".join(content_parts)
    return system_instruction, user_contents


class LLMAnalyst:
    """Two-step grounded AI data analyst backed by Google Gemini, DuckDB, and anomaly detection."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        client: Optional[genai.Client] = None,
        completion_fn: Optional[CompletionFn] = None,
        max_sql_retries: int = MAX_SQL_RETRIES,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.gemini_api_key
        self.model = model or settings.llm_model
        self._client = client
        self._completion_fn = completion_fn
        self.max_sql_retries = max(0, max_sql_retries)

    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        """Invoke the configured completion function or Google Gemini generate_content API."""
        if self._completion_fn is not None:
            return self._completion_fn(messages)

        client = self._client
        if client is None:
            if not self.api_key:
                raise ValueError(
                    "GEMINI_API_KEY is not configured. Set it in `.env` or pass `api_key`."
                )
            client = genai.Client(api_key=self.api_key)
            self._client = client

        system_instruction, user_contents = _split_messages_for_gemini(messages)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
            response_mime_type="application/json",
        )
        response = client.models.generate_content(
            model=self.model,
            contents=user_contents,
            config=config,
        )
        content = getattr(response, "text", None)
        if not content:
            raise RuntimeError("Gemini returned an empty completion.")
        return content

    def _parse_plan(self, raw_json: Dict[str, Any]) -> AnalystPlan:
        """Convert parsed JSON dictionary into an `AnalystPlan`."""
        return AnalystPlan(
            sql=_normalize_optional_str(raw_json.get("sql")),
            pandas_code=_normalize_optional_str(raw_json.get("pandas_code")),
            chart=raw_json.get("chart") if isinstance(raw_json.get("chart"), dict) else None,
            needs_anomaly_scan=bool(raw_json.get("needs_anomaly_scan", False)),
            initial_reasoning=str(raw_json.get("initial_reasoning", "")).strip(),
        )

    def _execute_plan_sql_with_retries(
        self,
        question: str,
        catalog_context: str,
        plan: AnalystPlan,
        con: duckdb.DuckDBPyConnection,
        max_rows: Optional[int],
    ) -> Tuple[AnalystPlan, Optional[QueryResult], Optional[str]]:
        """Execute planned SQL with up to `max_sql_retries` self-correction passes."""
        if not plan.sql:
            return plan, None, None

        current_plan = plan
        last_error: Optional[str] = None

        for attempt in range(self.max_sql_retries + 1):
            if not current_plan.sql:
                return current_plan, None, None
            try:
                result = execute_sql(con, current_plan.sql, max_rows=max_rows)
                return current_plan, result, None
            except (ValueError, RuntimeError) as exc:
                last_error = str(exc)
                if attempt >= self.max_sql_retries:
                    break
                retry_msgs = _build_sql_retry_messages(
                    question=question,
                    catalog_context=catalog_context,
                    failed_sql=current_plan.sql,
                    error_message=last_error,
                )
                retry_raw = self._call_llm(retry_msgs)
                retry_json = parse_json_response(retry_raw)
                current_plan = self._parse_plan(retry_json)

        return current_plan, None, last_error

    def analyze(
        self,
        question: str,
        con: duckdb.DuckDBPyConnection,
        catalog: Optional[Union[DataCatalog, str]] = None,
        chat_history: Optional[Sequence[Dict[str, str]]] = None,
        dfs: Optional[Dict[str, pd.DataFrame]] = None,
        max_rows: Optional[int] = None,
    ) -> AnalystResponse:
        """Run the two-step grounded analysis flow for a natural-language question."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        resolved_catalog: Optional[DataCatalog] = None
        if isinstance(catalog, DataCatalog):
            resolved_catalog = catalog
            catalog_context = catalog.llm_context
        elif isinstance(catalog, str) and catalog.strip():
            catalog_context = catalog.strip()
        else:
            table_names = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
            resolved_catalog = build_data_catalog(con, table_names)
            catalog_context = resolved_catalog.llm_context

        # Step 1: Plan
        plan_messages = _build_plan_messages(question.strip(), catalog_context, chat_history)
        plan_json = parse_json_response(self._call_llm(plan_messages))
        plan = self._parse_plan(plan_json)

        # Step 2a: Execute SQL (with self-correction retries) and/or anomaly scan
        plan, query_result, sql_error = self._execute_plan_sql_with_retries(
            question=question.strip(),
            catalog_context=catalog_context,
            plan=plan,
            con=con,
            max_rows=max_rows,
        )

        anomaly_report: Optional[AnomalyReport] = None
        if plan.needs_anomaly_scan:
            target_df, date_col = _pick_anomaly_target_from_catalog(con, resolved_catalog, dfs)
            if target_df is not None and not target_df.empty:
                anomaly_report = run_anomaly_scan(target_df, date_col=date_col)

        if sql_error is not None and anomaly_report is None:
            return AnalystResponse(
                answer=(
                    "I could not execute a valid SQL query for that question after "
                    f"{self.max_sql_retries} correction attempt(s): {sql_error}"
                ),
                insights=[
                    "Check that the requested metrics or columns exist in the loaded CSV schema.",
                    "Try rephrasing the question using column names shown in the dataset preview.",
                ],
                sql=plan.sql,
                pandas_code=plan.pandas_code,
                chart=None,
                reasoning=plan.initial_reasoning or f"SQL execution failed: {sql_error}",
                needs_anomaly_scan=plan.needs_anomaly_scan,
                query_result=None,
                anomaly_report=None,
                error=sql_error,
            )

        validated_chart = validate_chart_spec(
            plan.chart,
            query_result.dataframe if query_result is not None else None,
        )

        # Step 2b: Synthesize grounded answer, insights, and reasoning
        synth_messages = _build_synthesis_messages(
            question=question.strip(),
            catalog_context=catalog_context,
            plan=plan,
            query_result=query_result,
            anomaly_report=anomaly_report,
        )
        synth_json = parse_json_response(self._call_llm(synth_messages))

        answer = str(synth_json.get("answer", "")).strip() or (
            "Analysis completed based on the executed query results."
        )
        insights = _normalize_insights(synth_json.get("insights"), answer)
        reasoning = str(synth_json.get("reasoning", "")).strip() or plan.initial_reasoning

        return AnalystResponse(
            answer=answer,
            insights=insights,
            sql=query_result.sql_used if query_result is not None else plan.sql,
            pandas_code=plan.pandas_code,
            chart=validated_chart,
            reasoning=reasoning,
            needs_anomaly_scan=plan.needs_anomaly_scan,
            query_result=query_result,
            anomaly_report=anomaly_report,
            error=sql_error,
        )


def analyze_question(
    question: str,
    con: duckdb.DuckDBPyConnection,
    catalog: Optional[Union[DataCatalog, str]] = None,
    chat_history: Optional[Sequence[Dict[str, str]]] = None,
    dfs: Optional[Dict[str, pd.DataFrame]] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    max_rows: Optional[int] = None,
) -> AnalystResponse:
    """Convenience entrypoint to run `LLMAnalyst.analyze` with default settings."""
    analyst = LLMAnalyst(api_key=api_key, model=model)
    return analyst.analyze(
        question=question,
        con=con,
        catalog=catalog,
        chat_history=chat_history,
        dfs=dfs,
        max_rows=max_rows,
    )
