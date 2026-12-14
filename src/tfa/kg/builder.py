"""NetworkX Schema-Ontology Knowledge Graph builder and JSON serializer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
from networkx.readwrite import json_graph

from tfa.kg.ontology import FSI_CONCEPTS, FSI_GOVERNANCE_RULES
from tfa.warehouse.schema import FSI_TABLES


def table_node_id(table_name: str) -> str:
    return f"table::{table_name}"


def column_node_id(table_name: str, column_name: str) -> str:
    return f"col::{table_name}.{column_name}"


def concept_node_id(concept_id: str) -> str:
    return f"concept::{concept_id}"


def rule_node_id(rule_id: str) -> str:
    return f"rule::{rule_id}"


def build_schema_ontology_kg() -> nx.MultiDiGraph:
    """Build the FSI Schema-Ontology Knowledge Graph as a typed NetworkX MultiDiGraph."""
    kg = nx.MultiDiGraph(name="FSI_Schema_Ontology_KG")

    # 1. Table and Column nodes + HAS_COLUMN edges
    for table in FSI_TABLES:
        t_id = table_node_id(table.name)
        kg.add_node(
            t_id,
            node_type="table",
            name=table.name,
            table_type=table.table_type,
            grain=table.grain,
            description=table.description,
            primary_keys=list(table.primary_keys),
        )
        for col in table.columns:
            c_id = column_node_id(table.name, col.name)
            kg.add_node(
                c_id,
                node_type="column",
                table=table.name,
                name=col.name,
                full_name=f"{table.name}.{col.name}",
                data_type=col.data_type,
                nullable=col.nullable,
                primary_key=col.primary_key,
                unique=col.unique,
                unit=col.unit,
                sensitivity=col.sensitivity,
                description=col.description,
                sample_values=list(col.sample_values),
            )
            kg.add_edge(t_id, c_id, edge_type="HAS_COLUMN")

    # 2. Foreign Key & Joinable-With edges
    for table in FSI_TABLES:
        for col_name, target_table, target_col in table.foreign_keys:
            src_col_id = column_node_id(table.name, col_name)
            dst_col_id = column_node_id(target_table, target_col)
            kg.add_edge(
                src_col_id,
                dst_col_id,
                edge_type="FOREIGN_KEY",
                from_table=table.name,
                from_column=col_name,
                to_table=target_table,
                to_column=target_col,
            )
            src_tbl_id = table_node_id(table.name)
            dst_tbl_id = table_node_id(target_table)
            # Bidirectional JOINABLE_WITH metadata for multi-hop join discovery
            kg.add_edge(
                src_tbl_id,
                dst_tbl_id,
                edge_type="JOINABLE_WITH",
                left_table=table.name,
                left_column=col_name,
                right_table=target_table,
                right_column=target_col,
                cardinality="N:1",
            )
            kg.add_edge(
                dst_tbl_id,
                src_tbl_id,
                edge_type="JOINABLE_WITH",
                left_table=target_table,
                left_column=target_col,
                right_table=table.name,
                right_column=col_name,
                cardinality="1:N",
            )

    # 3. Business Concept nodes + MAPS_TO + RELATED_CONCEPT edges
    for concept in FSI_CONCEPTS:
        con_id = concept_node_id(concept.concept_id)
        kg.add_node(
            con_id,
            node_type="concept",
            concept_id=concept.concept_id,
            name=concept.name,
            category=concept.category,
            description=concept.description,
            formula_sql=concept.formula_sql,
            synonyms=list(concept.synonyms),
            regulatory_ref=concept.regulatory_ref,
        )
        for col_ref in concept.mapped_columns:
            tbl, col = col_ref.split(".", 1)
            c_id = column_node_id(tbl, col)
            if c_id in kg:
                kg.add_edge(con_id, c_id, edge_type="MAPS_TO")
        for rel_id in concept.related_concepts:
            kg.add_edge(con_id, concept_node_id(rel_id), edge_type="RELATED_CONCEPT")

    # 4. Governance Rules + GOVERNED_BY edges
    for rule in FSI_GOVERNANCE_RULES:
        r_id = rule_node_id(rule.rule_id)
        kg.add_node(
            r_id,
            node_type="rule",
            rule_id=rule.rule_id,
            name=rule.name,
            severity=rule.severity,
            enforcement=rule.enforcement,
            description=rule.description,
        )
        for col_ref in rule.target_columns:
            tbl, col = col_ref.split(".", 1)
            c_id = column_node_id(tbl, col)
            if c_id in kg:
                kg.add_edge(c_id, r_id, edge_type="GOVERNED_BY")
        for tbl in rule.target_tables:
            t_id = table_node_id(tbl)
            if t_id in kg:
                kg.add_edge(t_id, r_id, edge_type="GOVERNED_BY")

    return kg


def save_kg_json(kg: nx.MultiDiGraph, output_path: str | Path) -> Path:
    """Persist the Knowledge Graph to a deterministic JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = json_graph.node_link_data(kg, edges="links")
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
    return path


def load_kg_json(input_path: str | Path) -> nx.MultiDiGraph:
    """Load a persisted Schema-Ontology Knowledge Graph from JSON."""
    path = Path(input_path)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return json_graph.node_link_graph(data, directed=True, multigraph=True, edges="links")
