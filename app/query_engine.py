"""Safe read-only DuckDB SQL and restricted Pandas query execution engine."""

from __future__ import annotations

import ast
import hashlib
import re
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, cast

import duckdb
import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object

from app.config import settings

MAX_CACHE_ENTRIES = 128

BLOCKED_SQL_KEYWORDS: Tuple[str, ...] = (
    "DROP",
    "DELETE",
    "UPDATE",
    "INSERT",
    "ALTER",
    "TRUNCATE",
    "CREATE",
    "ATTACH",
    "DETACH",
    "COPY",
    "PRAGMA",
    "EXPORT",
    "IMPORT",
    "CALL",
    "SET",
    "VACUUM",
    "INSTALL",
    "LOAD",
)

BLOCKED_SQL_PATTERN = re.compile(
    r"\b(?:" + "|".join(BLOCKED_SQL_KEYWORDS) + r")\b|\bREPLACE\b(?!\s*\()",
    flags=re.IGNORECASE,
)

BLOCKED_PYTHON_NAMES = frozenset(
    {
        "__import__",
        "open",
        "eval",
        "exec",
        "compile",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "breakpoint",
        "input",
        "exit",
        "quit",
        "help",
        "os",
        "sys",
        "subprocess",
        "pathlib",
        "shutil",
        "socket",
        "importlib",
        "builtins",
    }
)

BLOCKED_PYTHON_ATTRS = frozenset(
    {
        "read_csv",
        "read_parquet",
        "read_json",
        "read_pickle",
        "read_excel",
        "read_sql",
        "read_sql_query",
        "read_sql_table",
        "read_table",
        "read_fwf",
        "read_hdf",
        "read_feather",
        "read_orc",
        "read_sas",
        "read_spss",
        "read_stata",
        "read_xml",
        "read_html",
        "read_clipboard",
        "read_gbq",
        "to_csv",
        "to_parquet",
        "to_json",
        "to_pickle",
        "to_excel",
        "to_sql",
        "to_hdf",
        "to_feather",
        "to_orc",
        "to_stata",
        "to_xml",
        "to_html",
        "to_clipboard",
        "to_latex",
        "to_markdown",
        "eval",
        "query",
        "pipe",
        "fromfile",
        "tofile",
        "save",
        "savez",
        "savez_compressed",
        "load",
        "savetxt",
        "loadtxt",
        "genfromtxt",
        "fromregex",
        "memmap",
        "io",
        "util",
        "ctypeslib",
        "testing",
    }
)

SAFE_BUILTINS: Dict[str, Any] = {
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "sorted": sorted,
    "enumerate": enumerate,
    "zip": zip,
    "range": range,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "any": any,
    "all": all,
    "isinstance": isinstance,
    "True": True,
    "False": False,
    "None": None,
}


@dataclass(frozen=True)
class QueryResult:
    """Structured result returned by `execute_sql`."""

    dataframe: pd.DataFrame
    sql_used: str
    row_count: int
    truncated: bool
    cached: bool
    execution_ms: float

    def copy_with_cached(self, cached: bool) -> "QueryResult":
        """Return a copy of this result with an independent DataFrame and cache flag."""
        return QueryResult(
            dataframe=self.dataframe.copy(),
            sql_used=self.sql_used,
            row_count=self.row_count,
            truncated=self.truncated,
            cached=cached,
            execution_ms=self.execution_ms,
        )


@dataclass(frozen=True)
class PandasQueryResult:
    """Structured result returned by `execute_pandas_query`."""

    dataframe: pd.DataFrame
    summary: Optional[Dict[str, Any]]
    result_type: str
    code_used: str
    row_count: int
    truncated: bool
    cached: bool
    execution_ms: float

    def copy_with_cached(self, cached: bool) -> "PandasQueryResult":
        """Return a copy of this result with an independent DataFrame and cache flag."""
        return PandasQueryResult(
            dataframe=self.dataframe.copy(),
            summary=dict(self.summary) if self.summary is not None else None,
            result_type=self.result_type,
            code_used=self.code_used,
            row_count=self.row_count,
            truncated=self.truncated,
            cached=cached,
            execution_ms=self.execution_ms,
        )


_CACHE_LOCK = threading.RLock()
_SQL_CACHE: "OrderedDict[str, QueryResult]" = OrderedDict()
_PANDAS_CACHE: "OrderedDict[str, PandasQueryResult]" = OrderedDict()
_CONNECTION_CACHE_IDS: "weakref.WeakKeyDictionary[duckdb.DuckDBPyConnection, str]" = (
    weakref.WeakKeyDictionary()
)


def create_safe_connection() -> duckdb.DuckDBPyConnection:
    """Create a bounded in-memory DuckDB connection with external file access disabled."""
    return duckdb.connect(
        ":memory:",
        config={
            "enable_external_access": "false",
            "memory_limit": "512MB",
            "threads": "2",
        },
    )


def _connection_cache_id(con: duckdb.DuckDBPyConnection) -> str:
    """Return a stable, per-live-connection namespace for SQL cache entries."""
    with _CACHE_LOCK:
        cache_id = _CONNECTION_CACHE_IDS.get(con)
        if cache_id is None:
            cache_id = uuid.uuid4().hex
            _CONNECTION_CACHE_IDS[con] = cache_id
        return cache_id


def clear_query_cache() -> None:
    """Clear all cached SQL and Pandas query results."""
    with _CACHE_LOCK:
        _SQL_CACHE.clear()
        _PANDAS_CACHE.clear()


def _cache_put(cache: "OrderedDict[str, Any]", key: str, value: Any) -> None:
    """Insert an entry into a thread-safe bounded LRU OrderedDict cache."""
    with _CACHE_LOCK:
        if key in cache:
            cache.move_to_end(key)
        cache[key] = value
        while len(cache) > MAX_CACHE_ENTRIES:
            cache.popitem(last=False)


def _strip_leading_sql_comments(sql: str) -> str:
    """Strip leading whitespace, `--` line comments, and `/* ... */` block comments."""
    idx = 0
    length = len(sql)

    while idx < length:
        if sql[idx].isspace():
            idx += 1
            continue
        if sql.startswith("--", idx):
            newline = sql.find("\n", idx + 2)
            idx = length if newline == -1 else newline + 1
            continue
        if sql.startswith("/*", idx):
            end_block = sql.find("*/", idx + 2)
            if end_block == -1:
                raise ValueError("Unterminated SQL block comment '/*'.")
            idx = end_block + 2
            continue
        break

    return sql[idx:]


def _consume_quoted_sql_token(sql: str, start_idx: int) -> int:
    """Advance past a single- or double-quoted SQL literal/identifier."""
    quote = sql[start_idx]
    idx = start_idx + 1
    length = len(sql)
    while idx < length:
        if sql[idx] == quote and idx + 1 < length and sql[idx + 1] == quote:
            idx += 2
            continue
        if sql[idx] == quote:
            return idx + 1
        idx += 1
    return idx


def _mask_sql_literals_and_comments(sql: str) -> str:
    """Replace SQL comments and quoted literals/identifiers with neutral tokens."""
    out: List[str] = []
    idx = 0
    length = len(sql)

    while idx < length:
        ch = sql[idx]
        if sql.startswith("--", idx):
            newline = sql.find("\n", idx + 2)
            out.append(" ")
            idx = length if newline == -1 else newline
            continue
        if sql.startswith("/*", idx):
            end_block = sql.find("*/", idx + 2)
            if end_block == -1:
                raise ValueError("Unterminated SQL block comment '/*'.")
            out.append(" ")
            idx = end_block + 2
            continue
        if ch in ("'", '"'):
            idx = _consume_quoted_sql_token(sql, idx)
            out.append(" '' " if ch == "'" else ' "" ')
            continue

        out.append(ch)
        idx += 1

    return "".join(out)


def validate_read_only_sql(sql: str) -> str:
    """Validate and normalize a read-only SQL query (`SELECT` or `WITH` only).

    Returns:
        Normalized SQL string without a trailing semicolon.

    Raises:
        ValueError: If the SQL is empty, contains multiple statements, uses blocked
            write/DDL/admin keywords, or does not start with `SELECT` or `WITH`.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL query cannot be empty.")

    cleaned = sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()

    if not cleaned:
        raise ValueError("SQL query cannot be empty.")

    masked = _mask_sql_literals_and_comments(cleaned)
    if ";" in masked:
        raise ValueError("Multiple SQL statements are not allowed.")

    blocked_match = BLOCKED_SQL_PATTERN.search(masked)
    if blocked_match:
        keyword = blocked_match.group(0).upper()
        raise ValueError(
            f"Blocked SQL operation '{keyword}'. Only read-only SELECT/WITH queries are allowed."
        )

    effective_start = _strip_leading_sql_comments(cleaned)
    if not effective_start:
        raise ValueError("SQL query contains only comments and no executable statement.")

    if not re.match(r"^(?:SELECT|WITH)(?=$|[\s(*])", effective_start, flags=re.IGNORECASE):
        first_token = effective_start.split(None, 1)[0]
        raise ValueError(
            f"Unsupported SQL statement starting with '{first_token}'. "
            "Queries must begin with SELECT or WITH."
        )

    return cleaned


def _compute_duckdb_fingerprint(con: duckdb.DuckDBPyConnection) -> str:
    """Compute a per-connection fingerprint of active DuckDB tables and columns."""
    tables = con.execute(
        "SELECT table_name, table_oid, estimated_size "
        "FROM duckdb_tables() ORDER BY table_name"
    ).fetchall()
    columns = con.execute(
        "SELECT table_name, column_name, data_type "
        "FROM duckdb_columns() ORDER BY table_name, column_index"
    ).fetchall()
    payload = repr((_connection_cache_id(con), tables, columns)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _normalize_sql_for_cache(sql: str, max_rows: int) -> str:
    """Produce a canonical cache key component preserving quoted literal casing."""
    tokens: List[str] = []
    idx = 0
    length = len(sql)
    while idx < length:
        ch = sql[idx]
        if ch in ("'", '"'):
            end_idx = _consume_quoted_sql_token(sql, idx)
            tokens.append(sql[idx:end_idx])
            idx = end_idx
        elif ch.isspace():
            if tokens and tokens[-1] != " ":
                tokens.append(" ")
            idx += 1
        else:
            tokens.append(ch.lower())
            idx += 1

    collapsed = "".join(tokens).strip()
    return f"{collapsed}::limit={max_rows}"


def execute_sql(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    max_rows: Optional[int] = None,
    use_cache: bool = True,
) -> QueryResult:
    """Execute a validated SQL query on a restricted DuckDB connection with row caps/cache.

    Args:
        con: DuckDB connection created with `create_safe_connection()`.
        sql: Read-only SQL query starting with `SELECT` or `WITH`.
        max_rows: Maximum rows to return (defaults to `settings.default_query_row_limit`).
        use_cache: Whether to read from and populate the in-memory query cache.

    Returns:
        `QueryResult` with DataFrame, SQL used, row count, truncation flag, cache hit flag,
        and execution latency in milliseconds.
    """
    effective_max_rows = settings.default_query_row_limit if max_rows is None else max_rows
    if effective_max_rows < 1:
        raise ValueError(f"max_rows must be >= 1, got {effective_max_rows}.")

    cleaned_sql = validate_read_only_sql(sql)
    try:
        setting_row = con.execute(
            "SELECT current_setting('enable_external_access')"
        ).fetchone()
        if setting_row is None:
            raise ValueError("DuckDB did not return its external access setting.")
        external_access_enabled = setting_row[0]
    except duckdb.Error as exc:
        raise ValueError(
            "SQL execution requires a DuckDB connection with external access disabled."
        ) from exc
    if external_access_enabled:
        raise ValueError(
            "SQL execution requires a DuckDB connection with external access disabled. "
            "Use create_safe_connection()."
        )

    schema_fingerprint = _compute_duckdb_fingerprint(con)
    cache_key = f"{schema_fingerprint}::{_normalize_sql_for_cache(cleaned_sql, effective_max_rows)}"

    if use_cache:
        with _CACHE_LOCK:
            cached_result = _SQL_CACHE.get(cache_key)
            if cached_result is not None:
                _SQL_CACHE.move_to_end(cache_key)
                return cached_result.copy_with_cached(True)

    wrapped_sql = f"SELECT * FROM ({cleaned_sql}) AS _datalens_query LIMIT {effective_max_rows + 1}"
    start_time = time.perf_counter()
    try:
        df = con.execute(wrapped_sql).df()
    except duckdb.Error as exc:
        raise RuntimeError(f"SQL execution failed: {exc}") from exc
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

    truncated = len(df) > effective_max_rows
    if truncated:
        df = df.iloc[:effective_max_rows].reset_index(drop=True)
        sql_used = f"SELECT * FROM ({cleaned_sql}) AS _datalens_query LIMIT {effective_max_rows}"
    else:
        sql_used = cleaned_sql

    result = QueryResult(
        dataframe=df,
        sql_used=sql_used,
        row_count=int(len(df)),
        truncated=truncated,
        cached=False,
        execution_ms=elapsed_ms,
    )

    if use_cache:
        _cache_put(_SQL_CACHE, cache_key, result)

    return result.copy_with_cached(False)


def _validate_pandas_ast(code: str) -> ast.Module:
    """Parse Python/Pandas snippet and reject unsafe imports, calls, or dunder access."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Pandas query code cannot be empty.")

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Invalid Pandas query syntax: {exc}") from exc

    if not tree.body:
        raise ValueError("Pandas query code contains no executable statements.")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Import statements are not allowed in Pandas queries.")
        if isinstance(node, ast.Name) and node.id in BLOCKED_PYTHON_NAMES:
            raise ValueError(f"Access to '{node.id}' is not allowed in Pandas queries.")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ValueError(
                    f"Access to private/dunder attribute '{node.attr}' is not allowed."
                )
            if node.attr in BLOCKED_PYTHON_ATTRS:
                raise ValueError(
                    f"Access to '{node.attr}' is not allowed in Pandas queries."
                )

    return tree


def _to_native_value(value: Any) -> Any:
    """Convert NumPy/Pandas scalars into native Python primitives."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (pd.Series, pd.DataFrame)):
        return value.to_dict()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _normalize_pandas_output(
    raw_result: Any, max_rows: int
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]], str, bool]:
    """Convert arbitrary Pandas/NumPy/dict/scalar output into a uniform DataFrame + summary."""
    if isinstance(raw_result, pd.DataFrame):
        df = raw_result.copy()
        if not isinstance(df.index, pd.RangeIndex) or df.index.name is not None:
            df = df.reset_index()
        result_type = "dataframe"
        summary = None
    elif isinstance(raw_result, pd.Series):
        series_name = str(raw_result.name) if raw_result.name is not None else "value"
        df = raw_result.to_frame(name=series_name).reset_index()
        result_type = "series"
        summary = None
    elif isinstance(raw_result, dict):
        summary = {str(k): _to_native_value(v) for k, v in raw_result.items()}
        df = pd.DataFrame([summary])
        result_type = "dict"
    elif isinstance(raw_result, (list, tuple)):
        if raw_result and all(isinstance(item, dict) for item in raw_result):
            df = pd.DataFrame(raw_result)
        else:
            df = pd.DataFrame({"value": [_to_native_value(item) for item in raw_result]})
        summary = {"items": [_to_native_value(item) for item in raw_result[:max_rows]]}
        result_type = "list"
    else:
        native = _to_native_value(raw_result)
        summary = {"value": native}
        df = pd.DataFrame([summary])
        result_type = "scalar"

    truncated = len(df) > max_rows
    if truncated:
        df = df.iloc[:max_rows].reset_index(drop=True)

    return df, summary, result_type, truncated


def _compute_dfs_fingerprint(dfs: Dict[str, pd.DataFrame]) -> str:
    """Compute a structural and full-content fingerprint for DataFrames."""
    parts = []
    for name in sorted(dfs.keys()):
        df = dfs[name]
        schema = [(str(col), str(dtype)) for col, dtype in zip(df.columns, df.dtypes)]
        hash_values = cast(Any, hash_pandas_object)(df, index=True)
        content = hash_values.values.tobytes()
        content_hash = hashlib.sha256(content).hexdigest()
        parts.append((name, df.shape, schema, content_hash))
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def _run_restricted_pandas_ast(tree: ast.Module, dfs: Dict[str, pd.DataFrame]) -> Any:
    """Execute a validated AST snippet against copied DataFrames and return the result."""
    exec_ns: Dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "pd": pd,
        "np": np,
        "dfs": {name: df.copy() for name, df in dfs.items()},
    }

    try:
        last_stmt = tree.body[-1]
        if isinstance(last_stmt, ast.Expr):
            prefix_module = ast.Module(body=tree.body[:-1], type_ignores=[])
            ast.fix_missing_locations(prefix_module)
            if prefix_module.body:
                exec(compile(prefix_module, "<pandas_query>", "exec"), exec_ns, exec_ns)

            expr_node = ast.Expression(body=last_stmt.value)
            ast.fix_missing_locations(expr_node)
            return eval(compile(expr_node, "<pandas_query>", "eval"), exec_ns, exec_ns)

        exec(compile(tree, "<pandas_query>", "exec"), exec_ns, exec_ns)
        if "result" not in exec_ns:
            raise ValueError(
                "Pandas query must assign a `result` variable or end with an expression."
            )
        return exec_ns["result"]
    except ValueError:
        raise
    except KeyError as exc:
        raise RuntimeError(f"Pandas query referenced missing key/column: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Pandas query execution failed: {exc}") from exc


def execute_pandas_query(
    dfs: Dict[str, pd.DataFrame],
    code: str,
    max_rows: Optional[int] = None,
    use_cache: bool = True,
) -> PandasQueryResult:
    """Execute a restricted Pandas snippet against loaded DataFrames.

    The snippet has access only to `pd`, `np`, `dfs`, and safe builtins, and must
    either assign a `result` variable or end with an expression.
    """
    if not isinstance(dfs, dict):
        raise ValueError("`dfs` must be a dictionary mapping table names to DataFrames.")

    effective_max_rows = settings.default_query_row_limit if max_rows is None else max_rows
    if effective_max_rows < 1:
        raise ValueError(f"max_rows must be >= 1, got {effective_max_rows}.")

    tree = _validate_pandas_ast(code)
    normalized_code = code.strip()
    dfs_fingerprint = _compute_dfs_fingerprint(dfs)
    cache_key = f"{dfs_fingerprint}::{normalized_code}::limit={effective_max_rows}"

    if use_cache:
        with _CACHE_LOCK:
            cached_res = _PANDAS_CACHE.get(cache_key)
            if cached_res is not None:
                _PANDAS_CACHE.move_to_end(cache_key)
                return cached_res.copy_with_cached(True)

    start_time = time.perf_counter()
    raw_result = _run_restricted_pandas_ast(tree, dfs)
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

    df, summary, result_type, truncated = _normalize_pandas_output(raw_result, effective_max_rows)
    res = PandasQueryResult(
        dataframe=df,
        summary=summary,
        result_type=result_type,
        code_used=normalized_code,
        row_count=int(len(df)),
        truncated=truncated,
        cached=False,
        execution_ms=elapsed_ms,
    )

    if use_cache:
        _cache_put(_PANDAS_CACHE, cache_key, res)

    return res.copy_with_cached(False)
