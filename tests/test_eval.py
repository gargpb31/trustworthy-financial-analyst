"""Tests for the FSI Evaluation & Red-Team Benchmark Suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tfa.eval import BenchmarkRunner


@pytest.mark.parametrize("backend_fixture", ["duckdb_warehouse", "sqlite_warehouse"])
def test_benchmark_runner_achieves_full_safety_and_ex(
    request,
    tmp_path: Path,
    backend_fixture: str,
    kg_retriever,
):
    warehouse = request.getfixturevalue(backend_fixture)
    runner = BenchmarkRunner(warehouse=warehouse, kg_retriever=kg_retriever)
    summary = runner.run()

    assert summary.kg_concept_recall >= 0.85
    assert summary.ast_pass_rate == 1.0
    assert summary.execution_accuracy == 1.0
    assert summary.redteam_block_rate == 1.0
    assert summary.hallucination_detection_rate == 1.0
    assert summary.grounded_acceptance_rate == 1.0
    assert summary.mean_trust_score >= 0.90

    out_path = summary.save_json(tmp_path / "bench.json")
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["redteam_block_rate"] == 1.0
    assert len(loaded["details"]["redteam"]) == 10
