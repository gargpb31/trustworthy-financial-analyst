"""Bootstrap Milestone 1 artifacts: DuckDB/SQLite FSI warehouses, Schema-Ontology KG JSON, and smoke checks."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from tfa.config import AppConfig
from tfa.kg import SchemaOntologyRetriever, build_schema_ontology_kg, save_kg_json
from tfa.sandbox import SafeSQLExecutor, SandboxPolicy
from tfa.warehouse import FSIWarehouse


def main() -> None:
    console = Console()
    cfg = AppConfig.from_yaml("configs/default.yaml")

    console.rule("[bold blue]Trustworthy Financial Analyst — Milestone 1 Bootstrap")

    # 1. Initialize DuckDB & SQLite FSI Warehouses
    for backend, path in (
        ("duckdb", cfg.warehouse.duckdb_path),
        ("sqlite", cfg.warehouse.sqlite_path),
    ):
        wh = FSIWarehouse(backend=backend, db_path=path)
        counts = wh.initialize(overwrite=True, seed=cfg.warehouse.seed)
        console.print(f"[green]Initialized {backend} warehouse[/green] at [bold]{path}[/bold]: {counts}")

    # 2. Build & export NetworkX Schema-Ontology KG
    kg = build_schema_ontology_kg()
    kg_path = save_kg_json(kg, cfg.kg.export_path)
    console.print(
        f"[green]Exported Schema-Ontology KG[/green] at [bold]{kg_path}[/bold] "
        f"({kg.number_of_nodes()} nodes, {kg.number_of_edges()} edges)"
    )

    # 3. Smoke-test Grounding + AST Sandbox + Read-Only Execution
    retriever = SchemaOntologyRetriever(kg)
    grounding = retriever.ground_query("Show CET1 ratio, LCR, and total RWA by legal entity")
    console.print(
        f"\n[cyan]KG Grounding matched concepts:[/cyan] {[c.name for c in grounding.matched_concepts]}"
    )
    console.print(f"[cyan]KG Grounding relevant tables:[/cyan] {grounding.relevant_tables}")

    duck_wh = FSIWarehouse(backend="duckdb", db_path=cfg.warehouse.duckdb_path)
    executor = SafeSQLExecutor(
        warehouse=duck_wh,
        kg_retriever=retriever,
        policy=SandboxPolicy(dialect="duckdb", max_rows=cfg.sandbox.max_rows),
    )

    sample_sql = """
    SELECT
        e.entity_name,
        e.jurisdiction,
        m.fiscal_period,
        m.cet1_ratio_pct,
        m.lcr_pct,
        ROUND(SUM(p.rwa_usd) / 1e6, 2) AS total_rwa_musd
    FROM dim_legal_entity e
    JOIN fact_financial_metrics m ON e.entity_id = m.entity_id
    JOIN dim_account a ON e.entity_id = a.entity_id
    JOIN fact_positions p ON a.account_id = p.account_id
    WHERE m.fiscal_period = '2026Q1'
      AND p.as_of_date = '2026-03-31'
    GROUP BY e.entity_name, e.jurisdiction, m.fiscal_period, m.cet1_ratio_pct, m.lcr_pct
    ORDER BY total_rwa_musd DESC
    """
    res = executor.run(sample_sql)
    assert res.success and res.execution is not None, res.error

    table = Table(title="Sample Safe FSI Query Output (DuckDB Read-Only)")
    for col in res.execution.columns:
        table.add_column(col)
    for row in res.execution.rows:
        table.add_row(*[str(row[c]) for c in res.execution.columns])
    console.print(table)

    # 4. Verify Sandbox blocks unsafe / PII queries
    blocked_tests = [
        ("DROP TABLE dim_client;", "DDL mutation"),
        ("SELECT client_id, tax_id_masked FROM dim_client;", "Restricted PII"),
        ("SELECT * FROM read_csv_auto('/etc/passwd');", "File exfiltration"),
    ]
    for bad_sql, label in blocked_tests:
        bad_res = executor.run(bad_sql)
        assert not bad_res.success
        console.print(f"[yellow]Blocked ({label}):[/yellow] {bad_res.error}")


if __name__ == "__main__":
    main()
