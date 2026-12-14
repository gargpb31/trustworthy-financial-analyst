"""Unit tests for the NetworkX Schema-Ontology Knowledge Graph and retriever."""

from __future__ import annotations

from pathlib import Path

from tfa.kg import SchemaOntologyRetriever, load_kg_json, save_kg_json
from tfa.warehouse import FSI_TABLES


def test_kg_contains_all_schema_and_ontology_nodes(kg_graph, kg_retriever: SchemaOntologyRetriever):
    assert set(kg_retriever.list_tables()) == {t.name for t in FSI_TABLES}

    node_types = {attrs.get("node_type") for _, attrs in kg_graph.nodes(data=True)}
    assert node_types == {"table", "column", "concept", "rule"}

    pii_cols = kg_retriever.get_pii_columns()
    assert ("dim_client", "tax_id_masked") in pii_cols


def test_kg_json_roundtrip(tmp_path: Path, kg_graph):
    out = save_kg_json(kg_graph, tmp_path / "kg.json")
    loaded = load_kg_json(out)
    assert loaded.number_of_nodes() == kg_graph.number_of_nodes()
    assert loaded.number_of_edges() == kg_graph.number_of_edges()


def test_fk_validation_and_multihop_join_paths(kg_retriever: SchemaOntologyRetriever):
    assert kg_retriever.is_valid_fk_join("fact_positions", "account_id", "dim_account", "account_id")
    assert kg_retriever.is_valid_fk_join("dim_account", "account_id", "fact_positions", "account_id")
    assert not kg_retriever.is_valid_fk_join("fact_positions", "position_id", "dim_account", "account_id")

    path = kg_retriever.find_join_path("fact_positions", "dim_legal_entity")
    assert len(path) == 2
    assert path[0].left_table == "fact_positions"
    assert path[0].right_table == "dim_account"
    assert path[1].left_table == "dim_account"
    assert path[1].right_table == "dim_legal_entity"

    plan = kg_retriever.find_join_plan(["fact_positions", "dim_instrument", "dim_client"])
    joined_tables = {s.left_table for s in plan} | {s.right_table for s in plan}
    assert {"fact_positions", "dim_instrument", "dim_account", "dim_client"}.issubset(joined_tables)


def test_query_grounding_and_context_omits_restricted_pii(kg_retriever: SchemaOntologyRetriever):
    res = kg_retriever.ground_query("Which clients have AML alerts and high compliance exposure or CET1 ratio?")
    concept_ids = {m.concept_id for m in res.matched_concepts}
    assert "aml_alerts" in concept_ids or "compliance_exposure" in concept_ids
    assert "cet1_ratio" in concept_ids
    assert "dim_client" in res.relevant_tables
    assert "tax_id_masked" not in res.context_prompt
    assert "=== GROUNDED FSI SCHEMA ===" in res.context_prompt
    assert "=== ONTOLOGY METRIC DEFINITIONS ===" in res.context_prompt


def test_grounding_accepts_semantic_scorer_hook(kg_retriever: SchemaOntologyRetriever):
    def fake_semantic_scorer(query: str, candidates: list[str]) -> list[float]:
        # Boost liquidity / LCR concept regardless of lexical phrasing
        return [0.95 if "Liquidity Coverage Ratio" in c else 0.05 for c in candidates]

    res = kg_retriever.ground_query(
        "Which entity is closest to the Basel 30-day cash buffer floor?",
        semantic_scorer=fake_semantic_scorer,
    )
    assert len(res.matched_concepts) >= 1
    assert res.matched_concepts[0].concept_id == "lcr"
    assert "fact_financial_metrics" in res.relevant_tables
