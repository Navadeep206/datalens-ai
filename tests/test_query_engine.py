"""Unit tests for safe read-only SQL and Pandas query execution."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from app.ingestion import load_multiple_csvs
from app.query_engine import (
    PandasQueryResult,
    QueryResult,
    clear_query_cache,
    create_safe_connection,
    execute_pandas_query,
    execute_sql,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def reset_cache() -> None:
    """Ensure a clean query cache before and after every test."""
    clear_query_cache()
    yield
    clear_query_cache()


def _load_sample_db() -> duckdb.DuckDBPyConnection:
    con = create_safe_connection()
    load_multiple_csvs(
        con,
        [
            PROJECT_ROOT / "data" / "sales_data.csv",
            PROJECT_ROOT / "data" / "regional_targets.csv",
        ],
    )
    return con


def test_create_safe_connection_disables_external_access() -> None:
    con = create_safe_connection()
    assert con.execute("SELECT current_setting('enable_external_access')").fetchone()[0] is False


def test_execute_sql_rejects_unrestricted_connections() -> None:
    con = duckdb.connect(":memory:")
    with pytest.raises(ValueError, match="external access disabled"):
        execute_sql(con, "SELECT 1")


def test_execute_sql_cache_is_scoped_to_connection() -> None:
    first_con = create_safe_connection()
    second_con = create_safe_connection()
    first_con.execute("CREATE TABLE metrics AS SELECT 100 AS value")
    second_con.execute("CREATE TABLE metrics AS SELECT 250 AS value")

    first = execute_sql(first_con, "SELECT SUM(value) AS total FROM metrics")
    second = execute_sql(second_con, "SELECT SUM(value) AS total FROM metrics")

    assert first.cached is False
    assert second.cached is False
    assert first.dataframe.iloc[0]["total"] == 100
    assert second.dataframe.iloc[0]["total"] == 250


def test_execute_sql_select_with_cte_comments_and_joins() -> None:
    con = _load_sample_db()
    sql = """
    -- Regional actual vs target summary
    /* Multi-line comment */
    WITH actuals AS (
        SELECT region, SUM(revenue) AS actual_revenue
        FROM sales_data
        WHERE product <> 'Update Plan'
        GROUP BY region
    ),
    targets AS (
        SELECT region, SUM(target_revenue) AS target_revenue
        FROM regional_targets
        GROUP BY region
    )
    SELECT
        REPLACE(a.region, ' ', '_') AS region_key,
        ROUND(a.actual_revenue, 2) AS actual_revenue,
        ROUND(t.target_revenue, 2) AS target_revenue
    FROM actuals a
    JOIN targets t ON a.region = t.region
    ORDER BY a.actual_revenue DESC;
    """

    res = execute_sql(con, sql)
    assert isinstance(res, QueryResult)
    assert res.row_count == 5
    assert res.truncated is False
    assert res.cached is False
    assert res.execution_ms >= 0.0
    assert res.dataframe.iloc[0]["region_key"] == "North"


def test_execute_sql_row_cap_and_truncation() -> None:
    con = _load_sample_db()

    res_capped = execute_sql(con, "SELECT * FROM sales_data", max_rows=25)
    assert res_capped.row_count == 25
    assert res_capped.truncated is True
    assert "LIMIT 25" in res_capped.sql_used

    res_exact = execute_sql(con, "SELECT * FROM sales_data LIMIT 10", max_rows=25)
    assert res_exact.row_count == 10
    assert res_exact.truncated is False


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   \n  ",
        "-- only a comment",
        "SELECT 1; DROP TABLE sales_data;",
        "DROP TABLE sales_data",
        "DELETE FROM sales_data WHERE 1=1",
        "UPDATE sales_data SET revenue = 0",
        "INSERT INTO sales_data (order_id) VALUES ('X')",
        "ALTER TABLE sales_data ADD COLUMN x INT",
        "TRUNCATE TABLE sales_data",
        "CREATE TABLE evil AS SELECT 1",
        "REPLACE INTO sales_data VALUES ('X')",
        "ATTACH '/tmp/x.db' AS x",
        "COPY sales_data TO '/tmp/out.csv'",
        "PRAGMA table_info('sales_data')",
        "EXPORT DATABASE '/tmp/db'",
        "IMPORT DATABASE '/tmp/db'",
        "CALL duckdb_tables()",
        "SET threads TO 1",
        "SHOW TABLES",
        "DESCRIBE sales_data",
        "WITH d AS (DELETE FROM sales_data RETURNING *) SELECT * FROM d",
    ],
)
def test_execute_sql_blocks_unsafe_statements(bad_sql: str) -> None:
    con = _load_sample_db()
    with pytest.raises(ValueError):
        execute_sql(con, bad_sql)


def test_execute_sql_raises_runtime_error_on_bad_syntax_or_missing_table() -> None:
    con = _load_sample_db()

    with pytest.raises(RuntimeError, match="SQL execution failed"):
        execute_sql(con, "SELECT * FROM missing_table")

    with pytest.raises(RuntimeError, match="SQL execution failed"):
        execute_sql(con, "SELECT FROM WHERE")


def test_execute_sql_cache_hit_and_schema_invalidation() -> None:
    con = create_safe_connection()
    con.execute("CREATE OR REPLACE TABLE metrics AS SELECT 1 AS id, 100 AS val")

    first = execute_sql(con, "SELECT SUM(val) AS total FROM metrics")
    assert first.cached is False
    assert first.dataframe.iloc[0]["total"] == 100

    second = execute_sql(con, "  select  SUM(val) AS total FROM metrics; ")
    assert second.cached is True
    assert second.dataframe.iloc[0]["total"] == 100

    # Replace table with identical schema but new data -> cache must invalidate
    con.execute("CREATE OR REPLACE TABLE metrics AS SELECT 1 AS id, 250 AS val")
    third = execute_sql(con, "SELECT SUM(val) AS total FROM metrics")
    assert third.cached is False
    assert third.dataframe.iloc[0]["total"] == 250

    clear_query_cache()
    fourth = execute_sql(con, "SELECT SUM(val) AS total FROM metrics")
    assert fourth.cached is False

    # Quoted literal casing must not collide in cache
    con.execute("CREATE OR REPLACE TABLE labels AS SELECT 'North' AS name")
    lit1 = execute_sql(con, "SELECT * FROM labels WHERE name = 'North'")
    lit2 = execute_sql(con, "SELECT * FROM labels WHERE name = 'north'")
    assert lit1.row_count == 1
    assert lit2.cached is False
    assert lit2.row_count == 0


def test_execute_pandas_query_supports_dataframe_series_dict_and_scalar() -> None:
    sales_df = pd.read_csv(PROJECT_ROOT / "data" / "sales_data.csv")
    dfs = {"sales_data": sales_df}

    # Series via final expression
    series_res = execute_pandas_query(
        dfs,
        'df = dfs["sales_data"]\ndf.groupby("region")["revenue"].sum().sort_values(ascending=False)',
    )
    assert isinstance(series_res, PandasQueryResult)
    assert series_res.result_type == "series"
    assert series_res.row_count == 5
    assert series_res.dataframe.iloc[0]["region"] == "North"
    assert series_res.cached is False

    # Repeat call hits cache
    series_cached = execute_pandas_query(
        dfs,
        'df = dfs["sales_data"]\ndf.groupby("region")["revenue"].sum().sort_values(ascending=False)',
    )
    assert series_cached.cached is True

    # Dict via explicit `result` variable
    dict_res = execute_pandas_query(
        dfs,
        'df = dfs["sales_data"]\nresult = {"orders": len(df), "max_rev": float(df["revenue"].max())}',
    )
    assert dict_res.result_type == "dict"
    assert dict_res.summary == {"orders": 210, "max_rev": 239400.0}

    # Scalar output
    scalar_res = execute_pandas_query(dfs, 'result = int(dfs["sales_data"]["units_sold"].sum())')
    assert scalar_res.result_type == "scalar"
    assert scalar_res.summary is not None
    assert scalar_res.summary["value"] > 0

    # Caller's DataFrame must not be mutated
    execute_pandas_query(dfs, 'dfs["sales_data"]["revenue"] = 0\nresult = len(dfs["sales_data"])')
    assert sales_df["revenue"].max() == 239400.0


@pytest.mark.parametrize(
    "unsafe_code",
    [
        "import os\nresult = os.getcwd()",
        "from sys import exit\nresult = 1",
        "result = __import__('os').listdir('.')",
        "result = open('/etc/passwd').read()",
        "result = eval('1 + 1')",
        "exec('x = 1')\nresult = 1",
        "result = ().__class__.__base__.__subclasses__()",
        "x = 1 + 1",  # Neither assigns `result` nor ends with expression
        "def broken(",  # Syntax error
        "result = pd.read_csv('/etc/passwd')",
        "result = dfs['t'].to_csv('/tmp/out.csv')",
        "result = dfs['t'].eval('a + 1')",
        "result = dfs['t'].query('a > 0')",
        "result = np.loadtxt('/etc/passwd')",
        "result = pd.io.common.stringify_path('/tmp')",
    ],
)
def test_execute_pandas_query_blocks_unsafe_or_invalid_code(unsafe_code: str) -> None:
    dfs = {"t": pd.DataFrame({"a": [1, 2]})}
    with pytest.raises(ValueError):
        execute_pandas_query(dfs, unsafe_code)


def test_execute_pandas_cache_detects_changes_outside_large_frame_samples() -> None:
    df = pd.DataFrame({"value": range(2501)})
    dfs = {"metrics": df}
    code = 'result = int(dfs["metrics"]["value"].sum())'

    first = execute_pandas_query(dfs, code)
    df.loc[1250, "value"] = -5000
    second = execute_pandas_query(dfs, code)

    assert first.cached is False
    assert second.cached is False
    assert second.summary["value"] == int(df["value"].sum())


def test_execute_pandas_query_missing_column_and_cache_invalidation() -> None:
    dfs = {"t": pd.DataFrame({"a": [1, 2, 3]})}

    with pytest.raises(RuntimeError):
        execute_pandas_query(dfs, 'result = dfs["t"]["missing_col"].sum()')

    first = execute_pandas_query(dfs, 'result = int(dfs["t"]["a"].sum())')
    assert first.cached is False
    assert first.summary == {"value": 6}

    # Update DataFrame contents -> cache invalidates automatically
    dfs["t"] = pd.DataFrame({"a": [10, 20, 30]})
    second = execute_pandas_query(dfs, 'result = int(dfs["t"]["a"].sum())')
    assert second.cached is False
    assert second.summary == {"value": 60}
