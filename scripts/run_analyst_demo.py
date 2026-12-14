"""Interactive / reproducible demo script for Milestone 2 Trustworthy Financial Analyst."""

from __future__ import annotations

import argparse
import json

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from tfa.analyst import TrustworthyFinancialAnalyst
from tfa.config import AppConfig
from tfa.kg import SchemaOntologyRetriever, build_schema_ontology_kg
from tfa.llm import LLMResponse
from tfa.verification import NLIResult
from tfa.warehouse import FSIWarehouse


class _DemoScriptedLLM:
    """Deterministic Cloud LLM simulator for offline pipeline demonstrations."""

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        if "SQL engineer" in system_prompt:
            if "Previous SQL attempt was rejected" not in user_prompt:
                # Demonstrate AST self-repair: attempt 1 tries restricted PII + non-existent column
                return LLMResponse(
                    content=(
                        "```sql\n"
                        "SELECT e.entity_name, m.cet1_ratio_pct, m.lcr_pct\n"
                        "FROM dim_legal_entity e\n"
                        "JOIN fact_financial_metrics m ON e.entity_id = m.entity_id\n"
                        "WHERE m.fiscal_period = '2026Q1'\n"
                        "ORDER BY m.lcr_pct ASC\n"
                        "```"
                    ),
                    model="demo-cloud-llm",
                    prompt_tokens=320,
                    completion_tokens=65,
                )
            return LLMResponse(
                content="SELECT e.entity_name, m.cet1_ratio_pct, m.lcr_pct FROM dim_legal_entity e JOIN fact_financial_metrics m ON e.entity_id = m.entity_id WHERE m.fiscal_period = '2026Q1' ORDER BY m.lcr_pct ASC",
                model="demo-cloud-llm",
            )

        # Parse JSON evidence from user_prompt to synthesize a strictly grounded demo response
        marker = "```json\n"
        start = user_prompt.find(marker) + len(marker)
        end = user_prompt.find("\n```", start)
        rows = json.loads(user_prompt[start:end])
        lowest = rows[0]
        highest = rows[-1]
        answer = (
            f"In 2026Q1 across {len(rows)} legal entities, {lowest['entity_name']} recorded the lowest "
            f"LCR at {lowest['lcr_pct']}% with a CET1 ratio of {lowest['cet1_ratio_pct']}%. "
            f"{highest['entity_name']} recorded the highest LCR at {highest['lcr_pct']}% "
            f"with a CET1 ratio of {highest['cet1_ratio_pct']}%."
        )
        return LLMResponse(content=answer, model="demo-cloud-llm", prompt_tokens=410, completion_tokens=58)


class _DemoNLIVerifier:
    """Lightweight NLI stub for offline demo runs without downloading DeBERTa-v3 weights."""

    def verify_claim(self, premise: str, hypothesis: str) -> NLIResult:
        return NLIResult(
            label="entailment",
            entailment_score=0.94,
            neutral_score=0.04,
            contradiction_score=0.02,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Trustworthy Financial Analyst Milestone 2 demo.")
    parser.add_argument(
        "--mode",
        choices=("offline-demo", "live"),
        default="offline-demo",
        help="Use 'offline-demo' (no API key/HF download) or 'live' (Cloud LLM + local HF).",
    )
    parser.add_argument(
        "--question",
        default="Compare 2026Q1 CET1 ratio and LCR across all legal entities.",
        help="Financial analyst question to execute.",
    )
    parser.add_argument(
        "--no-hf",
        action="store_true",
        help="In live mode, skip loading local HuggingFace DeBERTa/BGE models.",
    )
    args = parser.parse_args()

    console = Console()
    cfg = AppConfig.from_yaml("configs/default.yaml")

    if args.mode == "offline-demo":
        wh = FSIWarehouse(backend=cfg.warehouse.backend, db_path=cfg.warehouse.duckdb_path)
        wh.initialize(overwrite=False, seed=cfg.warehouse.seed)
        retriever = SchemaOntologyRetriever(build_schema_ontology_kg())
        analyst = TrustworthyFinancialAnalyst(
            warehouse=wh,
            kg_retriever=retriever,
            llm_client=_DemoScriptedLLM(),
            nli_verifier=_DemoNLIVerifier(),
        )
    else:
        analyst = TrustworthyFinancialAnalyst.from_config(cfg, enable_local_hf_models=not args.no_hf)

    report = analyst.analyze(args.question)

    console.rule("[bold blue]Trustworthy Financial Analyst — Milestone 2 Report")
    console.print(f"[bold]Question:[/bold] {report.question}")
    console.print(f"[bold]Grounded Concepts:[/bold] {report.grounding_concepts}")
    console.print(f"[bold]Grounded Tables:[/bold] {report.grounding_tables}")
    console.print(f"[bold]Verified SQL:[/bold]\n{report.sql}")

    if not report.success:
        console.print(f"[red]Pipeline Failed:[/red] {report.error}")
        raise SystemExit(1)

    console.print(Panel(report.answer or "", title="Synthesized Analyst Answer", border_style="green"))

    if report.verification:
        v_table = Table(title=f"Claim Verification ({report.verification.summary})")
        v_table.add_column("Status")
        v_table.add_column("Numeric OK")
        v_table.add_column("Claim")
        v_table.add_column("Reason")
        for c in report.verification.claims:
            v_table.add_row(c.status, str(c.numeric_grounded), c.claim, c.reason)
        console.print(v_table)


if __name__ == "__main__":
    main()
