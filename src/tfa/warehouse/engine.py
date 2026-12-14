"""Unified DuckDB / SQLite FSI warehouse engine with read-only execution support."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import duckdb

from tfa.warehouse.schema import FSI_TABLES, generate_all_ddl
from tfa.warehouse.seed_data import generate_seed_dataset


BackendType = Literal["duckdb", "sqlite"]


@dataclass(frozen=True)
class QueryExecutionResult:
    """Structured result returned from a read-only FSI warehouse query."""

    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    execution_time_ms: float
    backend: BackendType
    warnings: list[str] = field(default_factory=list)


class FSIWarehouse:
    """Manages initialization, seeding, and strict read-only querying for DuckDB or SQLite."""

    def __init__(
        self,
        backend: BackendType = "duckdb",
        db_path: str | Path = "data/fsi_warehouse.duckdb",
    ) -> None:
        self.backend: BackendType = backend
        self.db_path_str: str = str(db_path)
        self.is_memory: bool = self.db_path_str == ":memory:"
        self.db_path: Path | None = None if self.is_memory else Path(db_path)
        self._mem_conn: Any = None

    def initialize(self, overwrite: bool = False, seed: int = 42) -> dict[str, int]:
        """Create schema and load deterministic FSI seed data. Returns row counts per table."""
        if not self.is_memory and self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            if overwrite and self.db_path.exists():
                self.db_path.unlink()
                wal_path = Path(f"{self.db_path}.wal")
                if wal_path.exists():
                    wal_path.unlink()
            elif self.db_path.exists():
                counts = self.get_table_row_counts()
                if all(c > 0 for c in counts.values()):
                    return counts

        dataset = generate_seed_dataset(seed=seed).as_dict()
        ddls = generate_all_ddl(dialect=self.backend)

        if self.backend == "duckdb":
            conn = self._get_write_connection()
            try:
                for ddl in ddls:
                    conn.execute(ddl)
                # Ensure idempotency if DB existed empty
                existing = conn.execute("SELECT COUNT(*) FROM dim_legal_entity").fetchone()[0]
                if existing == 0:
                    for table in FSI_TABLES:
                        rows = dataset[table.name]
                        placeholders = ", ".join(["?"] * len(table.columns))
                        conn.executemany(
                            f"INSERT INTO {table.name} VALUES ({placeholders})",
                            rows,
                        )
                conn.commit()
            finally:
                if not self.is_memory:
                    conn.close()
        else:
            conn = self._get_write_connection()
            try:
                conn.execute("PRAGMA foreign_keys = ON;")
                for ddl in ddls:
                    conn.execute(ddl)
                existing = conn.execute("SELECT COUNT(*) FROM dim_legal_entity").fetchone()[0]
                if existing == 0:
                    for table in FSI_TABLES:
                        rows = [
                            tuple(int(v) if isinstance(v, bool) else v for v in row)
                            for row in dataset[table.name]
                        ]
                        placeholders = ", ".join(["?"] * len(table.columns))
                        conn.executemany(
                            f"INSERT INTO {table.name} VALUES ({placeholders})",
                            rows,
                        )
                conn.commit()
            finally:
                if not self.is_memory:
                    conn.close()

        return self.get_table_row_counts()

    def _get_write_connection(self) -> Any:
        if self.is_memory:
            if self._mem_conn is None:
                self._mem_conn = (
                    duckdb.connect(":memory:")
                    if self.backend == "duckdb"
                    else sqlite3.connect(":memory:")
                )
            return self._mem_conn

        assert self.db_path is not None
        if self.backend == "duckdb":
            return duckdb.connect(str(self.db_path), read_only=False)
        return sqlite3.connect(str(self.db_path))

    def _open_readonly_connection(self) -> tuple[Any, bool]:
        """Return (connection, should_close). Uses engine-level read-only mode when file-backed."""
        if self.is_memory:
            if self._mem_conn is None:
                raise RuntimeError("In-memory FSIWarehouse has not been initialized.")
            if self.backend == "sqlite":
                self._mem_conn.execute("PRAGMA query_only = ON;")
            return self._mem_conn, False

        assert self.db_path is not None
        if not self.db_path.exists():
            raise FileNotFoundError(f"Warehouse database does not exist: {self.db_path}")

        if self.backend == "duckdb":
            return duckdb.connect(str(self.db_path), read_only=True), True
        return sqlite3.connect(f"file:{self.db_path.resolve()}?mode=ro", uri=True), True

    def execute_readonly(self, sql: str, max_rows: int = 500) -> QueryExecutionResult:
        """Execute a validated read-only SQL query and return bounded structured rows."""
        conn, should_close = self._open_readonly_connection()
        start = time.perf_counter()
        try:
            cursor = conn.execute(sql)
            description = cursor.description or []
            columns = [col[0] for col in description]
            # Fetch max_rows + 1 to detect truncation cleanly without loading unbounded results
            fetched = cursor.fetchmany(max_rows + 1)
            truncated = len(fetched) > max_rows
            bounded = fetched[:max_rows]
            rows = [dict(zip(columns, row)) for row in bounded]
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return QueryExecutionResult(
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=truncated,
                execution_time_ms=elapsed_ms,
                backend=self.backend,
            )
        finally:
            if should_close:
                conn.close()

    def get_table_row_counts(self) -> dict[str, int]:
        """Return row counts for all registered FSI tables."""
        counts: dict[str, int] = {}
        conn, should_close = self._open_readonly_connection()
        try:
            for table in FSI_TABLES:
                res = conn.execute(f"SELECT COUNT(*) FROM {table.name}").fetchone()
                counts[table.name] = int(res[0]) if res else 0
            return counts
        finally:
            if should_close:
                conn.close()

    def close(self) -> None:
        """Close any held in-memory connection."""
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None
