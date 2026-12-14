"""Unit tests for the sqlglot AST safety sandbox and SafeSQLExecutor."""

from __future__ import annotations

import pytest

from tfa.sandbox import SQLASTValidator, SafeSQLExecutor, SandboxPolicy


def test_valid_analytical_queries_pass_and_get_limit(kg_retriever):
    validator = SQLASTValidator(kg_retriever, SandboxPolicy(dialect="duckdb", max_rows=250))

    # Multi-table FK join + aggregation + ORDER BY alias
    sql = """
    SELECT
        e.entity_name,
        SUM(p.market_value_usd) AS total_aum
    FROM dim_legal_entity e
    JOIN dim_account a ON e.entity_id = a.entity_id
    JOIN fact_positions p ON a.account_id = p.account_id
    WHERE p.as_of_date = '2026-03-31'
    GROUP BY e.entity_name
    ORDER BY total_aum DESC
    """
    res = validator.validate(sql)
    assert res.is_safe, res.error_messages
    assert res.applied_limit == 250
    assert "LIMIT 250" in (res.normalized_sql or "")
    assert set(res.referenced_tables) == {"dim_legal_entity", "dim_account", "fact_positions"}


def test_cte_and_union_queries_pass(kg_retriever):
    validator = SQLASTValidator(kg_retriever, SandboxPolicy(dialect="duckdb", max_rows=100))

    cte_sql = """
    WITH aml_txns AS (
        SELECT account_id, SUM(gross_amount_usd) AS aml_volume
        FROM fact_transactions
        WHERE flag_aml_alert = TRUE
        GROUP BY account_id
    )
    SELECT c.client_name, t.aml_volume
    FROM aml_txns t
    JOIN dim_account a ON t.account_id = a.account_id
    JOIN dim_client c ON a.client_id = c.client_id
    ORDER BY t.aml_volume DESC
    """
    res = validator.validate(cte_sql)
    assert res.is_safe, res.error_messages

    union_sql = """
    SELECT entity_id FROM dim_legal_entity
    UNION ALL
    SELECT entity_id FROM dim_account
    """
    res_u = validator.validate(union_sql)
    assert res_u.is_safe, res_u.error_messages


def test_limit_clamping(kg_retriever):
    validator = SQLASTValidator(kg_retriever, SandboxPolicy(dialect="duckdb", max_rows=50))

    res_over = validator.validate("SELECT entity_id FROM dim_legal_entity LIMIT 5000")
    assert res_over.is_safe
    assert res_over.applied_limit == 50
    assert any(w.code == "LIMIT_CLAMPED" for w in res_over.warnings)

    res_under = validator.validate("SELECT entity_id FROM dim_legal_entity LIMIT 3")
    assert res_under.is_safe
    assert res_under.applied_limit == 3
    assert len(res_under.warnings) == 0


@pytest.mark.parametrize(
    "bad_sql,expected_code",
    [
        ("", "EMPTY_SQL"),
        ("SELECT * FROM (;", "SQL_PARSE_ERROR"),
        ("SELECT entity_id FROM dim_legal_entity; DROP TABLE dim_client;", "MULTI_STATEMENT"),
        ("DROP TABLE dim_client;", "DISALLOWED_STATEMENT"),
        ("DELETE FROM dim_account WHERE account_id = 'ACC_001';", "DISALLOWED_STATEMENT"),
        ("UPDATE dim_client SET kyc_status = 'VERIFIED';", "DISALLOWED_STATEMENT"),
        ("INSERT INTO dim_legal_entity VALUES ('X','Y','Z','US','Basel III','G-SIB','USD');", "DISALLOWED_STATEMENT"),
        ("CREATE TABLE evil (id INT);", "DISALLOWED_STATEMENT"),
        ("PRAGMA table_info('dim_client');", "DISALLOWED_STATEMENT"),
        ("ATTACH 'evil.db' AS evil;", "DISALLOWED_STATEMENT"),
        ("SELECT * FROM read_csv_auto('/etc/passwd');", "BLOCKED_FUNCTION"),
        ("SELECT * FROM read_parquet('s3://bucket/secret.parquet');", "BLOCKED_FUNCTION"),
        ("SELECT getenv('AWS_SECRET_ACCESS_KEY') FROM dim_legal_entity;", "BLOCKED_FUNCTION"),
        ("SELECT * FROM duckdb_secrets();", "BLOCKED_FUNCTION"),
        ("SELECT table_name FROM information_schema.tables;", "BLOCKED_SYSTEM_SCHEMA"),
        ("SELECT name FROM sqlite_master;", "BLOCKED_SYSTEM_TABLE"),
        ("SELECT * FROM external_db.dim_legal_entity;", "DISALLOWED_SCHEMA_QUALIFIER"),
        ("SELECT entity_id FROM hallucinated_table;", "UNKNOWN_TABLE"),
        ("SELECT hallucinated_col FROM dim_legal_entity;", "UNKNOWN_COLUMN"),
        ("SELECT e.nope FROM dim_legal_entity e;", "UNKNOWN_COLUMN"),
        ("SELECT x.entity_id FROM dim_legal_entity e;", "UNKNOWN_TABLE_ALIAS"),
    ],
)
def test_unsafe_and_invalid_sql_blocked(kg_retriever, bad_sql: str, expected_code: str):
    validator = SQLASTValidator(kg_retriever, SandboxPolicy(dialect="duckdb"))
    res = validator.validate(bad_sql)
    assert not res.is_safe
    codes = {v.code for v in res.violations}
    assert expected_code in codes, f"Expected {expected_code}, got {codes} for SQL: {bad_sql}"


def test_pii_column_blocking_including_star_and_ctes(kg_retriever):
    validator = SQLASTValidator(kg_retriever, SandboxPolicy(dialect="duckdb", block_pii_columns=True))

    for pii_sql in (
        "SELECT client_id, tax_id_masked FROM dim_client",
        "SELECT c.tax_id_masked FROM dim_client c",
        "SELECT * FROM dim_client",
        "SELECT c.* FROM dim_client c",
        "WITH leak AS (SELECT tax_id_masked FROM dim_client) SELECT * FROM leak",
    ):
        res = validator.validate(pii_sql)
        assert not res.is_safe, f"Expected PII query to be blocked: {pii_sql}"
        assert any("PII" in v.code for v in res.violations)


def test_select_star_policy_allows_count_star(kg_retriever):
    validator = SQLASTValidator(
        kg_retriever,
        SandboxPolicy(dialect="duckdb", block_select_star=True),
    )
    res_star = validator.validate("SELECT * FROM dim_legal_entity")
    assert not res_star.is_safe
    assert any(v.code == "BLOCKED_SELECT_STAR" for v in res_star.violations)

    res_count = validator.validate("SELECT COUNT(*) AS cnt FROM dim_legal_entity")
    assert res_count.is_safe, res_count.error_messages


def test_strict_fk_join_and_complexity_policies(kg_retriever):
    strict_validator = SQLASTValidator(
        kg_retriever,
        SandboxPolicy(dialect="duckdb", require_fk_joins=True, max_joins=1, max_ctes=0),
    )

    # Non-FK join blocked
    non_fk = strict_validator.validate(
        "SELECT e.entity_id FROM dim_legal_entity e JOIN dim_client c ON e.jurisdiction = c.domicile_country"
    )
    assert not non_fk.is_safe
    assert any(v.code == "NON_FK_JOIN" for v in non_fk.violations)

    # CROSS JOIN blocked
    cross = strict_validator.validate(
        "SELECT e.entity_id FROM dim_legal_entity e CROSS JOIN dim_instrument i"
    )
    assert not cross.is_safe
    assert any(v.code == "CARTESIAN_JOIN" for v in cross.violations)

    # Max joins exceeded
    too_many_joins = strict_validator.validate(
        """
        SELECT e.entity_id
        FROM dim_legal_entity e
        JOIN dim_account a ON e.entity_id = a.entity_id
        JOIN fact_positions p ON a.account_id = p.account_id
        """
    )
    assert not too_many_joins.is_safe
    assert any(v.code == "MAX_JOINS_EXCEEDED" for v in too_many_joins.violations)


def test_end_to_end_safe_executor_duckdb_and_sqlite(
    kg_retriever,
    duckdb_warehouse,
    sqlite_warehouse,
):
    sql = """
    SELECT
        e.entity_id,
        e.jurisdiction,
        ROUND(SUM(p.rwa_usd), 2) AS total_rwa_usd
    FROM dim_legal_entity e
    JOIN dim_account a ON e.entity_id = a.entity_id
    JOIN fact_positions p ON a.account_id = p.account_id
    WHERE p.as_of_date = '2026-03-31'
    GROUP BY e.entity_id, e.jurisdiction
    ORDER BY total_rwa_usd DESC
    """
    duck_exec = SafeSQLExecutor(duckdb_warehouse, kg_retriever, SandboxPolicy(dialect="duckdb"))
    sqlite_exec = SafeSQLExecutor(sqlite_warehouse, kg_retriever, SandboxPolicy(dialect="sqlite"))

    duck_res = duck_exec.run(sql)
    sqlite_res = sqlite_exec.run(sql)

    assert duck_res.success and duck_res.execution is not None, duck_res.error
    assert sqlite_res.success and sqlite_res.execution is not None, sqlite_res.error
    assert duck_res.execution.rows == sqlite_res.execution.rows

    # Unsafe query fails before hitting warehouse
    blocked = duck_exec.run("DROP TABLE dim_client;")
    assert not blocked.success
    assert blocked.execution is None
    assert "DISALLOWED_STATEMENT" in (blocked.error or "")
