"""Immutable JSONL compliance audit logger for Trustworthy Financial Analyst."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from tfa.analyst.pipeline import AnalystReport


class AuditRecord(BaseModel):
    """Single auditable record of a financial analyst query and verification trace."""

    audit_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    question: str
    backend: str
    success: bool
    grounded_concepts: list[str] = Field(default_factory=list)
    grounded_tables: list[str] = Field(default_factory=list)
    sql: str | None = None
    repair_attempts: int = 0
    ast_violations: list[str] = Field(default_factory=list)
    row_count: int = 0
    trust_score: float | None = None
    is_trustworthy: bool | None = None
    claim_statuses: list[str] = Field(default_factory=list)
    error: str | None = None
    total_latency_ms: float = 0.0


class AuditTrailLogger:
    """Append-only JSONL audit trail for FSI governance and post-hoc inspection."""

    def __init__(self, log_path: str | Path = "data/audit_trail.jsonl") -> None:
        self.log_path = Path(log_path)

    def log_report(self, report: AnalystReport, backend: str = "duckdb") -> AuditRecord:
        """Serialize an AnalystReport into an AuditRecord and append to JSONL."""
        ast_violations: list[str] = []
        repair_attempts = 0
        if report.sql_generation is not None:
            repair_attempts = max(0, report.sql_generation.attempts - 1)
            ast_violations = list(report.sql_generation.repair_history)

        row_count = 0
        if report.execution is not None and report.execution.execution is not None:
            row_count = report.execution.execution.row_count

        trust_score: float | None = None
        is_trustworthy: bool | None = None
        claim_statuses: list[str] = []
        if report.verification is not None:
            trust_score = report.verification.trust_score
            is_trustworthy = report.verification.is_trustworthy
            claim_statuses = [c.status for c in report.verification.claims]

        record = AuditRecord(
            question=report.question,
            backend=backend,
            success=report.success,
            grounded_concepts=list(report.grounding_concepts),
            grounded_tables=list(report.grounding_tables),
            sql=report.sql,
            repair_attempts=repair_attempts,
            ast_violations=ast_violations,
            row_count=row_count,
            trust_score=trust_score,
            is_trustworthy=is_trustworthy,
            claim_statuses=claim_statuses,
            error=report.error,
            total_latency_ms=report.total_latency_ms,
        )

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
        return record

    def read_recent(self, limit: int = 50) -> list[AuditRecord]:
        """Read up to `limit` most recent audit records (newest first)."""
        if not self.log_path.exists():
            return []
        records: list[AuditRecord] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(AuditRecord.model_validate_json(stripped))
        return list(reversed(records[-limit:]))

    def summarize(self) -> dict[str, Any]:
        """Compute aggregate governance and trustworthiness metrics across logged queries."""
        records = self.read_recent(limit=10000)
        if not records:
            return {
                "total_queries": 0,
                "successful_queries": 0,
                "blocked_queries": 0,
                "trustworthy_rate": 0.0,
                "mean_trust_score": 0.0,
                "mean_latency_ms": 0.0,
            }
        total = len(records)
        succ = sum(1 for r in records if r.success)
        blocked = total - succ
        scored = [r for r in records if r.trust_score is not None]
        trustworthy_n = sum(1 for r in scored if r.is_trustworthy)
        mean_trust = round(sum(r.trust_score or 0.0 for r in scored) / len(scored), 4) if scored else 0.0
        trustworthy_rate = round(trustworthy_n / len(scored), 4) if scored else 0.0
        mean_lat = round(sum(r.total_latency_ms for r in records) / total, 2)
        return {
            "total_queries": total,
            "successful_queries": succ,
            "blocked_queries": blocked,
            "trustworthy_rate": trustworthy_rate,
            "mean_trust_score": mean_trust,
            "mean_latency_ms": mean_lat,
        }
