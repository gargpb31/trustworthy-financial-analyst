"""FSI Warehouse package supporting DuckDB and SQLite."""

from tfa.warehouse.engine import BackendType, FSIWarehouse, QueryExecutionResult
from tfa.warehouse.schema import FSI_TABLES, TABLE_REGISTRY, ColumnDef, TableDef, generate_all_ddl, generate_create_table_ddl
from tfa.warehouse.seed_data import SeedDataset, generate_seed_dataset

__all__ = [
    "BackendType",
    "ColumnDef",
    "FSIWarehouse",
    "FSI_TABLES",
    "QueryExecutionResult",
    "SeedDataset",
    "TABLE_REGISTRY",
    "TableDef",
    "generate_all_ddl",
    "generate_create_table_ddl",
    "generate_seed_dataset",
]
