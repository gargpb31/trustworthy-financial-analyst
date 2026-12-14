"""Safety policies, violation codes, and blocklists for the SQL AST sandbox."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


BLOCKED_FUNCTIONS: frozenset[str] = frozenset(
    {
        # File / external I/O & DuckDB/SQLite readers
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "read_text",
        "read_blob",
        "parquet_scan",
        "csv_scan",
        "sqlite_scan",
        "postgres_scan",
        "mysql_scan",
        "iceberg_scan",
        "delta_scan",
        "glob",
        "write_parquet",
        "copy_to",
        # Network & extension execution
        "http_get",
        "http_post",
        "load_extension",
        "install_extension",
        "fts3_tokenizer",
        # System / env / secret introspection
        "getenv",
        "current_setting",
        "set_config",
        "duckdb_secrets",
        "duckdb_settings",
        "duckdb_extensions",
        "duckdb_databases",
        "duckdb_tables",
        "duckdb_columns",
        "duckdb_views",
        "sqlite_version",
        "pragma_table_info",
        "query_table",
        # DoS / side-effect primitives
        "randomblob",
        "zeroblob",
        "sleep",
        "pg_sleep",
        "system",
        "exec",
        "eval",
        "edit",
    }
)

BLOCKED_SYSTEM_SCHEMAS: frozenset[str] = frozenset(
    {
        "information_schema",
        "pg_catalog",
        "sys",
        "mysql",
        "performance_schema",
        "temp",
    }
)

BLOCKED_TABLE_PREFIXES: tuple[str, ...] = (
    "sqlite_",
    "duckdb_",
    "pragma_",
    "pg_",
)


@dataclass(frozen=True)
class SandboxPolicy:
    """Configurable security & semantic guardrails for SQL AST verification."""

    dialect: Literal["duckdb", "sqlite"] = "duckdb"
    max_rows: int = 500
    max_joins: int = 6
    max_ctes: int = 5
    max_subquery_depth: int = 4
    block_select_star: bool = False
    block_pii_columns: bool = True
    require_known_schema: bool = True
    require_fk_joins: bool = False
    blocked_functions: frozenset[str] = field(default_factory=lambda: BLOCKED_FUNCTIONS)
    blocked_schemas: frozenset[str] = field(default_factory=lambda: BLOCKED_SYSTEM_SCHEMAS)
    blocked_table_prefixes: tuple[str, ...] = BLOCKED_TABLE_PREFIXES
