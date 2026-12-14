"""Unit tests for the DuckDB / SQLite FSI warehouse and configuration loader."""

from __future__ import annotations

import pytest

from tfa.config import AppConfig
from tfa.warehouse import FSI_TABLES, FSIWarehouse


def test_config_loads_default_yaml():
    cfg = AppConfig.from_yaml("configs/default.yaml")
    assert cfg.warehouse.backend in ("duckdb", "sqlite")
    assert cfg.sandbox.max_rows == 500
    assert cfg.hybrid_models.local_nli.model_id.startswith("MoritzLaurer/")
    assert cfg.hybrid_models.local_embeddings.model_id == "BAAI/bge-small-en-v1.5"


def test_duckdb_and_sqlite_parity(duckdb_warehouse: FSIWarehouse, sqlite_warehouse: FSIWarehouse):
    duck_counts = duckdb_warehouse.get_table_row_counts()
    sqlite_counts = sqlite_warehouse.get_table_row_counts()

    assert set(duck_counts.keys()) == {t.name for t in FSI_TABLES}
    assert duck_counts == sqlite_counts
    assert duck_counts["dim_legal_entity"] == 5
    assert duck_counts["dim_client"] == 12
    assert duck_counts["dim_account"] == 20
    assert duck_counts["dim_instrument"] == 18
    assert duck_counts["fact_financial_metrics"] == 20
    assert duck_counts["fact_compliance_events"] == 12
    assert duck_counts["fact_transactions"] == 110
    assert duck_counts["fact_positions"] > 60


def test_financial_math_and_fk_integrity(duckdb_warehouse: FSIWarehouse):
    # Verify unrealized_pnl_usd = market_value_usd - cost_basis_usd
    res_pnl = duckdb_warehouse.execute_readonly(
        """
        SELECT COUNT(*) AS mismatches
        FROM fact_positions
        WHERE ABS((market_value_usd - cost_basis_usd) - unrealized_pnl_usd) > 0.02
        """
    )
    assert res_pnl.rows[0]["mismatches"] == 0

    # Verify rwa_usd = ABS(market_value_usd) * risk_weight_pct / 100
    res_rwa = duckdb_warehouse.execute_readonly(
        """
        SELECT COUNT(*) AS mismatches
        FROM fact_positions
        WHERE ABS((ABS(market_value_usd) * risk_weight_pct / 100.0) - rwa_usd) > 0.02
        """
    )
    assert res_rwa.rows[0]["mismatches"] == 0

    # Verify no orphaned positions
    res_fk = duckdb_warehouse.execute_readonly(
        """
        SELECT COUNT(*) AS orphans
        FROM fact_positions p
        LEFT JOIN dim_account a ON p.account_id = a.account_id
        WHERE a.account_id IS NULL
        """
    )
    assert res_fk.rows[0]["orphans"] == 0


def test_readonly_connections_block_writes(duckdb_warehouse: FSIWarehouse, sqlite_warehouse: FSIWarehouse):
    for wh in (duckdb_warehouse, sqlite_warehouse):
        conn, should_close = wh._open_readonly_connection()
        try:
            with pytest.raises(Exception):
                conn.execute("DELETE FROM dim_legal_entity")
        finally:
            if should_close:
                conn.close()


def test_row_truncation_flag(duckdb_warehouse: FSIWarehouse):
    res = duckdb_warehouse.execute_readonly("SELECT txn_id FROM fact_transactions ORDER BY txn_id", max_rows=10)
    assert res.row_count == 10
    assert res.truncated is True

    res_all = duckdb_warehouse.execute_readonly("SELECT entity_id FROM dim_legal_entity", max_rows=50)
    assert res_all.row_count == 5
    assert res_all.truncated is False


def test_in_memory_warehouse_works():
    wh = FSIWarehouse(backend="sqlite", db_path=":memory:")
    counts = wh.initialize(seed=42)
    assert counts["dim_legal_entity"] == 5
    res = wh.execute_readonly("SELECT entity_id FROM dim_legal_entity ORDER BY entity_id")
    assert res.row_count == 5
    wh.close()
