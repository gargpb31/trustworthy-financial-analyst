"""Shared pytest fixtures for Milestone 1 unit tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tfa.kg import SchemaOntologyRetriever, build_schema_ontology_kg
from tfa.warehouse import FSIWarehouse


@pytest.fixture(scope="session")
def kg_graph():
    return build_schema_ontology_kg()


@pytest.fixture(scope="session")
def kg_retriever(kg_graph):
    return SchemaOntologyRetriever(kg_graph)


@pytest.fixture
def duckdb_warehouse(tmp_path: Path) -> FSIWarehouse:
    db_file = tmp_path / "test_fsi.duckdb"
    wh = FSIWarehouse(backend="duckdb", db_path=db_file)
    wh.initialize(overwrite=True, seed=42)
    return wh


@pytest.fixture
def sqlite_warehouse(tmp_path: Path) -> FSIWarehouse:
    db_file = tmp_path / "test_fsi.sqlite"
    wh = FSIWarehouse(backend="sqlite", db_path=db_file)
    wh.initialize(overwrite=True, seed=42)
    return wh
