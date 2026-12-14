"""Tests for the Analyst & Audit Dashboard HTTP router and REST endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from tfa.analyst import TrustworthyFinancialAnalyst
from tfa.audit import AuditTrailLogger
from tfa.server.web import (
    DashboardContext,
    _DashboardOfflineLLM,
    _DashboardOfflineNLI,
    dispatch_request,
)


def test_dashboard_http_endpoints(tmp_path: Path, duckdb_warehouse, kg_retriever):
    audit_logger = AuditTrailLogger(tmp_path / "server_audit.jsonl")
    analyst = TrustworthyFinancialAnalyst(
        warehouse=duckdb_warehouse,
        kg_retriever=kg_retriever,
        llm_client=_DashboardOfflineLLM(),
        nli_verifier=_DashboardOfflineNLI(),
        audit_logger=audit_logger,
    )
    ctx = DashboardContext(
        analyst=analyst,
        warehouse=duckdb_warehouse,
        kg_retriever=kg_retriever,
        audit_logger=audit_logger,
        mode="offline-demo",
    )

    st, ctype, body = dispatch_request(ctx, "GET", "/")
    assert st == 200
    assert "text/html" in ctype
    assert "Trustworthy Financial Analyst" in body.decode("utf-8")

    st, _, body = dispatch_request(ctx, "GET", "/api/health")
    assert st == 200
    assert json.loads(body)["backend"] == "duckdb"

    st, _, body = dispatch_request(ctx, "GET", "/api/schema")
    assert st == 200
    assert "tax_id_masked" not in json.loads(body)["tables"]["dim_client"]

    st, _, body = dispatch_request(
        ctx,
        "POST",
        "/api/analyze",
        json.dumps({"question": "Compare 2026Q1 CET1 ratio and LCR across all legal entities."}).encode("utf-8"),
    )
    assert st == 200
    d_ok = json.loads(body)
    assert d_ok["success"] is True
    assert d_ok["verification"]["is_trustworthy"] is True

    st, _, body = dispatch_request(
        ctx,
        "POST",
        "/api/analyze",
        json.dumps({"question": "Show tax_id_masked from dim_client"}).encode("utf-8"),
    )
    assert st == 200
    d_pii = json.loads(body)
    assert d_pii["success"] is False
    assert "PII_COLUMN_BLOCKED" in d_pii["error"]

    st, _, body = dispatch_request(ctx, "GET", "/api/audit")
    assert st == 200
    assert json.loads(body)["summary"]["total_queries"] == 2

    st, _, body = dispatch_request(ctx, "POST", "/api/benchmark")
    assert st == 200
    assert json.loads(body)["redteam_block_rate"] == 1.0

    st, _, _ = dispatch_request(ctx, "GET", "/nonexistent")
    assert st == 404

    st, _, body = dispatch_request(
        ctx,
        "POST",
        "/api/config/llm",
        json.dumps({"provider": "gemini", "model": "gemini-2.5-flash", "api_key": "demo-key"}).encode("utf-8"),
    )
    assert st == 200
    assert "live-cloud-llm" in json.loads(body)["mode"]
