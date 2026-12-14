"""Knowledge Graph query, join-path resolution, and schema-ontology grounding."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import networkx as nx

from tfa.kg.builder import column_node_id, concept_node_id, table_node_id


@dataclass(frozen=True)
class JoinStep:
    """Directed FK join edge between two warehouse tables."""

    left_table: str
    left_column: str
    right_table: str
    right_column: str
    cardinality: str

    def to_sql_condition(self) -> str:
        return f"{self.left_table}.{self.left_column} = {self.right_table}.{self.right_column}"


@dataclass(frozen=True)
class GroundedConceptMatch:
    """Matched ontology concept with lexical/semantic score."""

    concept_id: str
    name: str
    score: float
    formula_sql: str
    mapped_tables: tuple[str, ...]
    mapped_columns: tuple[str, ...]
    regulatory_ref: str | None = None


@dataclass(frozen=True)
class GroundingResult:
    """Structured subgraph grounding result for an analyst question."""

    matched_concepts: list[GroundedConceptMatch] = field(default_factory=list)
    relevant_tables: list[str] = field(default_factory=list)
    join_plan: list[JoinStep] = field(default_factory=list)
    governance_warnings: list[str] = field(default_factory=list)
    context_prompt: str = ""


class SchemaOntologyRetriever:
    """Queries the NetworkX Schema-Ontology KG for validation, join paths, and grounding."""

    def __init__(self, kg: nx.MultiDiGraph) -> None:
        self.kg = kg
        self._table_graph = self._build_table_join_graph()

    def _build_table_join_graph(self) -> nx.DiGraph:
        g = nx.DiGraph()
        for node_id, attrs in self.kg.nodes(data=True):
            if attrs.get("node_type") == "table":
                g.add_node(attrs["name"])
        for u, v, attrs in self.kg.edges(data=True):
            if attrs.get("edge_type") == "JOINABLE_WITH":
                g.add_edge(
                    attrs["left_table"],
                    attrs["right_table"],
                    left_column=attrs["left_column"],
                    right_column=attrs["right_column"],
                    cardinality=attrs["cardinality"],
                )
        return g

    def list_tables(self) -> list[str]:
        return sorted(
            attrs["name"]
            for _, attrs in self.kg.nodes(data=True)
            if attrs.get("node_type") == "table"
        )

    def get_table_columns(self, table_name: str) -> dict[str, dict]:
        """Return column metadata dictionary keyed by lowercase column name."""
        t_id = table_node_id(table_name)
        if t_id not in self.kg:
            return {}
        cols: dict[str, dict] = {}
        for _, target_id, attrs in self.kg.out_edges(t_id, data=True):
            if attrs.get("edge_type") == "HAS_COLUMN":
                col_attrs = dict(self.kg.nodes[target_id])
                cols[col_attrs["name"].lower()] = col_attrs
        return cols

    def get_pii_columns(self) -> set[tuple[str, str]]:
        """Return set of (table_name, column_name) pairs governed as restricted_pii."""
        restricted: set[tuple[str, str]] = set()
        for _, attrs in self.kg.nodes(data=True):
            if attrs.get("node_type") == "column" and attrs.get("sensitivity") == "restricted_pii":
                restricted.add((attrs["table"].lower(), attrs["name"].lower()))
        return restricted

    def is_valid_fk_join(self, table_a: str, col_a: str, table_b: str, col_b: str) -> bool:
        """Check whether (table_a.col_a = table_b.col_b) corresponds to a KG FK edge."""
        a_low, ca_low = table_a.lower(), col_a.lower()
        b_low, cb_low = table_b.lower(), col_b.lower()
        if not self._table_graph.has_edge(a_low, b_low):
            return False
        edge_data = self._table_graph.get_edge_data(a_low, b_low)
        return (
            edge_data["left_column"].lower() == ca_low
            and edge_data["right_column"].lower() == cb_low
        )

    def find_join_path(self, source_table: str, target_table: str) -> list[JoinStep]:
        """Find shortest FK join path between two tables."""
        src = source_table.lower()
        dst = target_table.lower()
        if src == dst:
            return []
        if src not in self._table_graph or dst not in self._table_graph:
            raise KeyError(f"Unknown table in join path lookup: {source_table} -> {target_table}")
        path = nx.shortest_path(self._table_graph, source=src, target=dst)
        steps: list[JoinStep] = []
        for u, v in zip(path[:-1], path[1:]):
            edge = self._table_graph.get_edge_data(u, v)
            steps.append(
                JoinStep(
                    left_table=u,
                    left_column=edge["left_column"],
                    right_table=v,
                    right_column=edge["right_column"],
                    cardinality=edge["cardinality"],
                )
            )
        return steps

    def find_join_plan(self, tables: Iterable[str]) -> list[JoinStep]:
        """Connect an arbitrary set of tables using shortest FK paths without duplicates."""
        ordered = []
        seen_tables: set[str] = set()
        for t in tables:
            tl = t.lower()
            if tl not in seen_tables and tl in self._table_graph:
                seen_tables.add(tl)
                ordered.append(tl)
        if len(ordered) <= 1:
            return []

        anchor = ordered[0]
        connected = {anchor}
        steps: list[JoinStep] = []
        seen_edges: set[tuple[str, str, str, str]] = set()

        for target in ordered[1:]:
            if target in connected:
                continue
            # Shortest path from any already-connected table
            best_path: list[JoinStep] | None = None
            for src in sorted(connected):
                candidate = self.find_join_path(src, target)
                if best_path is None or len(candidate) < len(best_path):
                    best_path = candidate
            if best_path:
                for step in best_path:
                    key = (step.left_table, step.left_column, step.right_table, step.right_column)
                    rev = (step.right_table, step.right_column, step.left_table, step.left_column)
                    if key not in seen_edges and rev not in seen_edges:
                        seen_edges.add(key)
                        steps.append(step)
                    connected.add(step.left_table)
                    connected.add(step.right_table)
        return steps

    def ground_query(
        self,
        query_text: str,
        top_k: int = 4,
        semantic_scorer: Callable[[str, list[str]], list[float]] | None = None,
    ) -> GroundingResult:
        """Ground a natural-language financial query to KG concepts, tables, and join paths.

        Supports an optional `semantic_scorer(query, candidate_texts)` hook for Milestone 2
        local HuggingFace sentence-transformers reranking.
        """
        norm_query = query_text.lower()
        query_tokens = set(re.findall(r"[a-z0-9_]+", norm_query))

        concept_nodes = [
            (nid, attrs)
            for nid, attrs in self.kg.nodes(data=True)
            if attrs.get("node_type") == "concept"
        ]

        candidate_texts = [
            f"{attrs['name']}. {attrs['description']} Synonyms: {', '.join(attrs.get('synonyms', []))}"
            for _, attrs in concept_nodes
        ]
        semantic_scores: list[float] | None = (
            semantic_scorer(query_text, candidate_texts) if semantic_scorer else None
        )

        scored_concepts: list[GroundedConceptMatch] = []
        for idx, (nid, attrs) in enumerate(concept_nodes):
            lexical_score = 0.0
            synonyms = [s.lower() for s in attrs.get("synonyms", [])]
            for syn in synonyms:
                if syn in norm_query:
                    lexical_score = max(lexical_score, 0.9 if " " in syn or len(syn) >= 3 else 0.65)
            desc_tokens = set(
                re.findall(
                    r"[a-z0-9_]+",
                    f"{attrs['name']} {attrs['description']} {' '.join(synonyms)}".lower(),
                )
            )
            overlap = len(query_tokens & desc_tokens)
            if overlap > 0:
                lexical_score = max(lexical_score, min(0.85, 0.25 * overlap))

            score = lexical_score
            if semantic_scores is not None:
                score = 0.45 * lexical_score + 0.55 * max(0.0, float(semantic_scores[idx]))

            if score >= 0.25:
                mapped_cols: list[str] = []
                mapped_tbls: set[str] = set()
                for _, col_id, e_attrs in self.kg.out_edges(nid, data=True):
                    if e_attrs.get("edge_type") == "MAPS_TO":
                        c_attrs = self.kg.nodes[col_id]
                        mapped_cols.append(c_attrs["full_name"])
                        mapped_tbls.add(c_attrs["table"])
                scored_concepts.append(
                    GroundedConceptMatch(
                        concept_id=attrs["concept_id"],
                        name=attrs["name"],
                        score=round(score, 4),
                        formula_sql=attrs["formula_sql"],
                        mapped_tables=tuple(sorted(mapped_tbls)),
                        mapped_columns=tuple(mapped_cols),
                        regulatory_ref=attrs.get("regulatory_ref"),
                    )
                )

        scored_concepts.sort(key=lambda m: m.score, reverse=True)
        top_concepts = scored_concepts[:top_k]

        # Also check direct table/column mentions in the query
        relevant_tables: set[str] = set()
        for match in top_concepts:
            relevant_tables.update(match.mapped_tables)

        for _, t_attrs in self.kg.nodes(data=True):
            if t_attrs.get("node_type") != "table":
                continue
            t_name = t_attrs["name"]
            short_name = t_name.replace("dim_", "").replace("fact_", "")
            if t_name in norm_query or any(tok in query_tokens for tok in short_name.split("_") if len(tok) > 3):
                relevant_tables.add(t_name)

        # Include connecting intermediate tables from join plan
        sorted_tables = sorted(relevant_tables)
        join_plan = self.find_join_plan(sorted_tables)
        for step in join_plan:
            relevant_tables.add(step.left_table)
            relevant_tables.add(step.right_table)

        final_tables = sorted(relevant_tables)
        governance_warnings = self._collect_governance_notices(final_tables)
        context_prompt = self.export_grounded_context(
            tables=final_tables,
            concepts=[m.concept_id for m in top_concepts],
        )

        return GroundingResult(
            matched_concepts=top_concepts,
            relevant_tables=final_tables,
            join_plan=join_plan,
            governance_warnings=governance_warnings,
            context_prompt=context_prompt,
        )

    def _collect_governance_notices(self, tables: Iterable[str]) -> list[str]:
        notices: list[str] = []
        seen: set[str] = set()
        for tbl in tables:
            for col_name, col_attrs in self.get_table_columns(tbl).items():
                c_id = column_node_id(tbl, col_attrs["name"])
                for _, r_id, e_attrs in self.kg.out_edges(c_id, data=True):
                    if e_attrs.get("edge_type") == "GOVERNED_BY":
                        r_attrs = self.kg.nodes[r_id]
                        msg = f"[{r_attrs['severity']}] {tbl}.{col_attrs['name']}: {r_attrs['enforcement']}"
                        if msg not in seen:
                            seen.add(msg)
                            notices.append(msg)
        return notices

    def export_grounded_context(
        self,
        tables: Iterable[str],
        concepts: Iterable[str] = (),
    ) -> str:
        """Render a concise, hallucination-resistant schema + ontology context block."""
        lines: list[str] = ["=== GROUNDED FSI SCHEMA ==="]
        table_list = [t for t in tables if table_node_id(t) in self.kg]
        for tbl in table_list:
            t_attrs = self.kg.nodes[table_node_id(tbl)]
            lines.append(f"TABLE {tbl} ({t_attrs['table_type']}): {t_attrs['description']}")
            cols = self.get_table_columns(tbl)
            for col_attrs in cols.values():
                if col_attrs.get("sensitivity") == "restricted_pii":
                    continue
                unit = f" [{col_attrs['unit']}]" if col_attrs.get("unit") else ""
                pk = " PK" if col_attrs.get("primary_key") else ""
                lines.append(
                    f"  - {col_attrs['name']} ({col_attrs['data_type']}{pk}{unit}): {col_attrs['description']}"
                )

        join_plan = self.find_join_plan(table_list)
        if join_plan:
            lines.append("\n=== VERIFIED FK JOIN PATHS ===")
            for step in join_plan:
                lines.append(f"  - {step.to_sql_condition()} ({step.cardinality})")

        concept_list = [c for c in concepts if concept_node_id(c) in self.kg]
        if concept_list:
            lines.append("\n=== ONTOLOGY METRIC DEFINITIONS ===")
            for cid in concept_list:
                c_attrs = self.kg.nodes[concept_node_id(cid)]
                ref = f" | Ref: {c_attrs['regulatory_ref']}" if c_attrs.get("regulatory_ref") else ""
                lines.append(f"  - {c_attrs['name']}: {c_attrs['formula_sql']}{ref}")

        return "\n".join(lines)
