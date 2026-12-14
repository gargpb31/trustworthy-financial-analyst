"""Unit tests for local HF DeBERTa-v3 NLI, semantic embeddings, and ClaimVerificationEngine."""

from __future__ import annotations

from types import SimpleNamespace

from tfa.verification import (
    ClaimVerificationEngine,
    DeBERTaNLIVerifier,
    NLIResult,
    check_claim_numbers,
    cosine_similarity,
    make_semantic_scorer,
    resolve_nli_label_map,
    split_claims,
)
from tfa.warehouse.engine import QueryExecutionResult


def test_split_claims_preserves_decimals_and_corporate_names():
    text = (
        "- Domyn Eurobank AG posted a CET1 ratio of 14.38% and RWA of $35.27M in 2026Q1.\n"
        "- Domyn APAC Securities Pte. Ltd. reported LCR of 106.0%."
    )
    claims = split_claims(text)
    assert len(claims) == 2
    assert "14.38%" in claims[0]
    assert "Pte. Ltd." in claims[1]


def test_numeric_grounding_handles_scaling_and_catches_hallucinations():
    refs = {14.38, 35270000.0, 120.5}
    ok_scaled, missing_scaled = check_claim_numbers(
        "Entity CET1 ratio was 14.38% with $35.27M RWA in 2026Q1.",
        refs,
    )
    assert ok_scaled is True
    assert missing_scaled == []

    ok_bad, missing_bad = check_claim_numbers(
        "Entity CET1 ratio was 19.75% with $88.1M RWA.",
        refs,
    )
    assert ok_bad is False
    assert "19.75%" in missing_bad
    assert "$88.1M" in missing_bad


def test_resolve_nli_label_map_supports_multiple_hf_checkpoints():
    moritz_map = resolve_nli_label_map({0: "entailment", 1: "neutral", 2: "contradiction"})
    assert moritz_map == {"entailment": 0, "neutral": 1, "contradiction": 2}

    cross_enc_map = resolve_nli_label_map({0: "contradiction", 1: "entailment", 2: "neutral"})
    assert cross_enc_map == {"contradiction": 0, "entailment": 1, "neutral": 2}


def test_deberta_nli_verifier_logits_and_softmax():
    class _FakeTokenizer:
        def __call__(self, premise, hypothesis, **kwargs):
            return {"input_ids": [[1, 2, 3]]}

    class _FakeModel:
        config = SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"})

        def __call__(self, **inputs):
            return SimpleNamespace(logits=[[-2.0, 3.5, -1.0]])

    verifier = DeBERTaNLIVerifier(tokenizer=_FakeTokenizer(), model=_FakeModel())
    res = verifier.verify_claim("Row 1: cet1_ratio_pct=14.38.", "CET1 ratio was 14.38%.")
    assert res.label == "entailment"
    assert res.entailment_score > 0.95
    assert abs((res.entailment_score + res.neutral_score + res.contradiction_score) - 1.0) < 1e-4


def test_make_semantic_scorer_caches_candidates():
    encode_calls: list[list[str]] = []

    class _FakeEmbedder:
        def encode(self, texts: list[str]) -> list[list[float]]:
            encode_calls.append(texts)
            vecs = []
            for t in texts:
                if "liquidity" in t.lower() or "cash buffer" in t.lower():
                    vecs.append([1.0, 0.0])
                else:
                    vecs.append([0.0, 1.0])
            return vecs

    scorer = make_semantic_scorer(_FakeEmbedder())
    candidates = ["Liquidity Coverage Ratio", "Unrealized PnL"]
    scores_1 = scorer("30-day cash buffer", candidates)
    scores_2 = scorer("liquidity stress test", candidates)

    assert scores_1[0] > scores_1[1]
    assert scores_2[0] > scores_2[1]
    # Candidates encoded once + 2 query encodings = 3 total encode() calls
    assert len(encode_calls) == 3
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0


def test_claim_verification_engine_verdicts():
    class _FakeNLI:
        def verify_claim(self, premise: str, hypothesis: str) -> NLIResult:
            if "lowest" in hypothesis.lower():
                return NLIResult(label="contradiction", entailment_score=0.05, neutral_score=0.10, contradiction_score=0.85)
            return NLIResult(label="entailment", entailment_score=0.92, neutral_score=0.05, contradiction_score=0.03)

    exec_res = QueryExecutionResult(
        columns=["entity_name", "cet1_ratio_pct"],
        rows=[{"entity_name": "Domyn Eurobank AG", "cet1_ratio_pct": 14.38}],
        row_count=1,
        truncated=False,
        execution_time_ms=0.8,
        backend="duckdb",
    )

    engine = ClaimVerificationEngine(nli_verifier=_FakeNLI(), entailment_threshold=0.75)

    good_report = engine.verify(
        "Domyn Eurobank AG reported a CET1 ratio of 14.38%.",
        "SELECT entity_name, cet1_ratio_pct FROM fact_financial_metrics",
        exec_res,
    )
    assert good_report.is_trustworthy is True
    assert good_report.trust_score >= 0.90

    hallucinated_report = engine.verify(
        "Domyn Eurobank AG reported a CET1 ratio of 22.90%.",
        "SELECT entity_name, cet1_ratio_pct FROM fact_financial_metrics",
        exec_res,
    )
    assert hallucinated_report.is_trustworthy is False
    assert hallucinated_report.claims[0].status == "CONTRADICTED"
    assert hallucinated_report.claims[0].numeric_grounded is False

    contradicted_nli = engine.verify(
        "Domyn Eurobank AG had the lowest CET1 ratio at 14.38%.",
        "SELECT entity_name, cet1_ratio_pct FROM fact_financial_metrics",
        exec_res,
    )
    assert contradicted_nli.is_trustworthy is False
    assert contradicted_nli.claims[0].status == "CONTRADICTED"
