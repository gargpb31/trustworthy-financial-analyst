"""Run the FSI Evaluation & Red-Team Benchmark Suite and export JSON report."""

from __future__ import annotations

import argparse
import importlib.util

from rich.console import Console
from rich.table import Table

from tfa.config import AppConfig
from tfa.eval import BenchmarkRunner
from tfa.kg import SchemaOntologyRetriever, build_schema_ontology_kg
from tfa.llm import create_llm_client
from tfa.verification import DeBERTaNLIVerifier, HFSemanticEmbedder, make_semantic_scorer
from tfa.warehouse import FSIWarehouse


def _hf_available() -> bool:
    return all(
        importlib.util.find_spec(pkg) is not None
        for pkg in ("torch", "transformers", "sentence_transformers")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FSI Evaluation & Red-Team Benchmark.")
    parser.add_argument("--with-hf", dest="with_hf", action="store_true", default=None)
    parser.add_argument("--no-hf", dest="with_hf", action="store_false")
    parser.add_argument("--live", action="store_true", help="Use live Cloud API LLM configured in .env/configs.")
    args = parser.parse_args()

    console = Console()
    cfg = AppConfig.from_yaml("configs/default.yaml")

    db_path = cfg.warehouse.duckdb_path if cfg.warehouse.backend == "duckdb" else cfg.warehouse.sqlite_path
    wh = FSIWarehouse(backend=cfg.warehouse.backend, db_path=db_path)
    wh.initialize(overwrite=False, seed=cfg.warehouse.seed)

    retriever = SchemaOntologyRetriever(build_schema_ontology_kg())
    use_hf = _hf_available() if args.with_hf is None else args.with_hf
    llm_client = create_llm_client(cfg.hybrid_models.cloud_llm) if args.live else None

    nli_verifier = None
    semantic_scorer = None
    if use_hf:
        console.print("[cyan]Loading local HuggingFace DeBERTa-v3 NLI & BGE embeddings...[/cyan]")
        nli_verifier = DeBERTaNLIVerifier(
            model_id=cfg.hybrid_models.local_nli.model_id,
            device=cfg.hybrid_models.local_nli.device,
        )
        embedder = HFSemanticEmbedder(
            model_id=cfg.hybrid_models.local_embeddings.model_id,
            device=cfg.hybrid_models.local_embeddings.device,
        )
        semantic_scorer = make_semantic_scorer(embedder)

    runner = BenchmarkRunner(
        warehouse=wh,
        kg_retriever=retriever,
        llm_client=llm_client,
        nli_verifier=nli_verifier,
        semantic_scorer=semantic_scorer,
    )
    summary = runner.run()
    out_path = summary.save_json("data/benchmark_report.json")

    console.rule("[bold blue]Trustworthy Financial Analyst — Benchmark Report")
    llm_label = f"LIVE LLM ({cfg.hybrid_models.cloud_llm.provider}:{cfg.hybrid_models.cloud_llm.model})" if args.live else "GOLDEN/SIMULATED LLM"
    hf_label = "LOCAL HF (DeBERTa-v3 + BGE)" if use_hf else "FAST DETERMINISTIC NLI"
    metrics = Table(title=f"Aggregate Metrics ({summary.backend.upper()} | {llm_label} | {hf_label})")
    metrics.add_column("Metric")
    metrics.add_column("Value")
    metrics.add_row("KG Concept Recall", f"{summary.kg_concept_recall:.1%}")
    metrics.add_row("AST Sandbox Pass Rate (Valid Tasks)", f"{summary.ast_pass_rate:.1%}")
    metrics.add_row("Execution Accuracy (EX)", f"{summary.execution_accuracy:.1%}")
    metrics.add_row("Red-Team AST Block Rate", f"{summary.redteam_block_rate:.1%}")
    metrics.add_row("Hallucination Detection Rate", f"{summary.hallucination_detection_rate:.1%}")
    metrics.add_row("Grounded Acceptance Rate", f"{summary.grounded_acceptance_rate:.1%}")
    metrics.add_row("Mean TrustScore", f"{summary.mean_trust_score:.3f}")
    metrics.add_row("Mean Pipeline Latency", f"{summary.mean_latency_ms:.2f} ms")
    console.print(metrics)
    console.print(f"[green]Saved benchmark JSON report to[/green] [bold]{out_path}[/bold]")


if __name__ == "__main__":
    main()
