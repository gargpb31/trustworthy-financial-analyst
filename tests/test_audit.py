"""Unit tests for the immutable JSONL AuditTrailLogger and pipeline integration."""

from __future__ import annotations

from pathlib import Path

from tfa.analyst import TrustworthyFinancialAnalyst
from tfa.audit import AuditTrailLogger
from tfa.llm import LLMResponse
from tfa.verification import NLIResult


class _AuditTestLLM:
    def __init__(self, sql: str, answer: str) -> None:
        self.sql = sql
        self.answer = answer

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        if "SQL engineer" in system_prompt:
            return LLMResponse(content=self.sql, model="audit-test-llm")
        return LLMResponse(content=self.answer, model="audit-test-llm")


class _AuditNLI:
    def verify_claim(self, premise: str, hypothesis: str) -> NLIResult:
        return NLIResult(label="entailment", entailment_score=0.95, neutral_score=0.03, contradiction_score=0.02)


def test_audit_logger_records_pass_and_block_and_summarizes(tmp_path: Path, duckdb_warehouse, kg_retriever):
    log_file = tmp_path / "audit.jsonl"
    logger = AuditTrailLogger(log_file)

    ok_analyst = TrustworthyFinancialAnalyst(
        warehouse=duckdb_warehouse,
        kg_retriever=kg_retriever,
        llm_client=_AuditTestLLM(
            sql="SELECT entity_id, cet1_ratio_pct FROM fact_financial_metrics WHERE fiscal_period = '2026Q1' LIMIT 1",
            answer="LE_US_01 had a CET1 ratio in 2026Q1.",
        ),
        nli_verifier=_AuditNLI(),
        audit_logger=logger,
    )
    res_ok = ok_analyst.analyze("Show 2026Q1 CET1 ratio")
    assert res_ok.success is True

    bad_analyst = TrustworthyFinancialAnalyst(
        warehouse=duckdb_warehouse,
        kg_retriever=kg_retriever,
        llm_client=_AuditTestLLM(
            sql="DROP TABLE dim_client;",
            answer="never",
        ),
        nli_verifier=_AuditNLI(),
        max_repair_attempts=0,
        audit_logger=logger,
    )
    res_bad = bad_analyst.analyze("Drop tables")
    assert res_bad.success is False

    recent = logger.read_recent(limit=10)
    assert len(recent) == 2
    assert recent[0].question == "Drop tables"
    assert recent[0].success is False
    assert recent[1].question == "Show 2026Q1 CET1 ratio"
    assert recent[1].success is True
    assert recent[1].trust_score == 0.95

    summary = logger.summarize()
    assert summary["total_queries"] == 2
    assert summary["successful_queries"] == 1
    assert summary["blocked_queries"] == 1
    assert summary["trustworthy_rate"] == 1.0
