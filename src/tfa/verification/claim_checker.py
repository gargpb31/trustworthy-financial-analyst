"""Dual-layer claim verification: deterministic numeric grounding + local DeBERTa-v3 NLI."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Literal

from tfa.verification.base import NLIResult, NLIVerifier
from tfa.warehouse.engine import QueryExecutionResult


ClaimStatus = Literal["SUPPORTED", "UNVERIFIED", "CONTRADICTED"]

# Matches currency/numeric/percentage tokens like $35.27M, 14.38%, -1,250.50, 12.62 billion
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([+-]?\$?\d[\d,]*(?:\.\d+)?)"
    r"\s*(%|percent|pct|k|m|mm|mn|million|b|bn|billion|t|trillion)?"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

# Tokens like 2026Q1, 2026-03-31, LE_US_01, ACC_001, 99% VaR
_DATE_OR_QUARTER_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{4}Q[1-4]\b", re.IGNORECASE)
_ABBREV_PROTECTION_RE = re.compile(
    r"\b(Inc|Ltd|Pte|Corp|Co|AG|GmbH|LP|LLC|PLC|No|vs|e\.g|i\.e|N\.V|S\.A|B\.V)\.",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClaimVerdict:
    """Verification outcome for a single atomic claim extracted from the LLM answer."""

    claim: str
    status: ClaimStatus
    numeric_grounded: bool
    ungrounded_numbers: list[str] = field(default_factory=list)
    nli_result: NLIResult | None = None
    reason: str = ""


@dataclass(frozen=True)
class VerificationReport:
    """Aggregate trustworthiness assessment for an analyst response."""

    is_trustworthy: bool
    trust_score: float
    claims: list[ClaimVerdict] = field(default_factory=list)
    nli_enabled: bool = False
    evidence_premise: str = ""
    summary: str = ""


def split_claims(answer_text: str) -> list[str]:
    """Split an analyst response into atomic declarative sentences without breaking decimals or Ltd./Inc."""
    if not answer_text or not answer_text.strip():
        return []

    raw_lines = [line.strip() for line in answer_text.splitlines() if line.strip()]
    claims: list[str] = []
    for line in raw_lines:
        cleaned = re.sub(r"^[-*•]\s+|^\d+[.)]\s+", "", line).strip()
        if not cleaned:
            continue
        # Protect common corporate abbreviations before splitting on sentence punctuation
        protected = _ABBREV_PROTECTION_RE.sub(r"\1<DOT>", cleaned)
        parts = re.split(r"(?<!\d)(?<=[.!?])\s+(?=[A-Z0-9$])", protected)
        for part in parts:
            restored = part.replace("<DOT>", ".").strip()
            if restored:
                claims.append(restored)
    return claims


_ACRONYM_MAP: dict[str, str] = {
    "cet1": "CET1",
    "lcr": "LCR",
    "rwa": "RWA",
    "aum": "AUM",
    "pnl": "PnL",
    "var": "VaR",
    "aml": "AML",
    "kyc": "KYC",
    "npl": "NPL",
    "roe": "ROE",
    "ebitda": "EBITDA",
    "usd": "USD",
    "musd": "million USD",
}


def _humanize_column_value(col: str, val: object) -> str:
    """Format a SQL column-value pair into natural English for DeBERTa-v3 NLI."""
    low = col.lower()
    is_pct = low.endswith("_pct")
    is_musd = low.endswith("_musd")
    is_usd = low.endswith("_usd") and not is_musd

    clean = low
    for suffix in ("_pct", "_musd", "_usd"):
        if clean.endswith(suffix):
            clean = clean[: -len(suffix)]
            break

    words = [_ACRONYM_MAP.get(tok, tok) for tok in clean.split("_") if tok]
    label = " ".join(words)

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if is_pct:
            val_str = f"{val}%"
        elif is_musd:
            val_str = f"${val}M"
        elif is_usd:
            if abs(val) >= 1_000_000:
                val_str = f"${val:,.2f} (${val / 1_000_000:.2f}M)"
            else:
                val_str = f"${val:,.2f}"
        else:
            val_str = str(val)
    else:
        val_str = str(val)

    return f"{label} is {val_str}"


def build_evidence_premise(
    executed_sql: str,
    execution: QueryExecutionResult,
    max_rows: int = 25,
) -> str:
    """Build a natural-language premise string from the executed warehouse query results."""
    if execution.row_count == 0:
        return (
            f"The SQL query `{executed_sql}` executed against the {execution.backend} warehouse "
            "and returned 0 matching rows."
        )

    row_lines: list[str] = []
    for idx, row in enumerate(execution.rows[:max_rows], start=1):
        pairs = ", ".join(_humanize_column_value(col, val) for col, val in row.items())
        row_lines.append(f"Row {idx}: {pairs}.")
    return (
        f"The query returned {execution.row_count} records. "
        + " ".join(row_lines)
    )


def _extract_warehouse_reference_numbers(
    executed_sql: str,
    execution: QueryExecutionResult,
    extra_context_numbers: set[float] | None = None,
) -> set[float]:
    """Collect all valid reference numbers from warehouse rows, SQL literals, and context."""
    refs: set[float] = set(extra_context_numbers or ())

    for row in execution.rows:
        for val in row.values():
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float)):
                refs.add(float(val))
                refs.add(abs(float(val)))
            elif isinstance(val, str):
                for m in _NUMERIC_TOKEN_RE.finditer(val):
                    try:
                        num = float(m.group(1).replace("$", "").replace(",", ""))
                        refs.add(num)
                    except ValueError:
                        pass

    # Numbers present in the SQL query itself (e.g., threshold 100, 99, fiscal year, LIMIT)
    for m in _NUMERIC_TOKEN_RE.finditer(executed_sql):
        try:
            refs.add(float(m.group(1).replace("$", "").replace(",", "")))
        except ValueError:
            pass

    return refs


def _number_matches_any(candidate: float, refs: set[float]) -> bool:
    for ref in refs:
        if math.isclose(candidate, ref, rel_tol=0.015, abs_tol=0.02):
            return True
    return False


def check_claim_numbers(
    claim: str,
    reference_numbers: set[float],
    allowed_literal_strings: set[str] | None = None,
) -> tuple[bool, list[str]]:
    """Verify every numeric figure in a claim appears in the warehouse evidence."""
    # Strip dates/quarters (e.g., 2026-03-31, 2026Q1) so they aren't misread as metric values
    scrubbed = _DATE_OR_QUARTER_RE.sub(" ", claim)
    # Also strip known concept identifiers like 99% VaR / 1-day / Basel III if present
    scrubbed = re.sub(r"\b1-day\b|\b99%\s*VaR\b|\bTier\s*1\b", " ", scrubbed, flags=re.IGNORECASE)

    ungrounded: list[str] = []
    scale_map = {
        "k": 1e3,
        "m": 1e6,
        "mm": 1e6,
        "mn": 1e6,
        "million": 1e6,
        "b": 1e9,
        "bn": 1e9,
        "billion": 1e9,
        "t": 1e12,
        "trillion": 1e12,
    }

    for match in _NUMERIC_TOKEN_RE.finditer(scrubbed):
        raw_num = match.group(1).replace("$", "").replace(",", "")
        suffix = (match.group(2) or "").lower()
        token_str = match.group(0).strip()

        if allowed_literal_strings and token_str in allowed_literal_strings:
            continue

        try:
            base_val = float(raw_num)
        except ValueError:
            continue

        candidates = [base_val, abs(base_val)]
        if suffix in scale_map:
            candidates.append(base_val * scale_map[suffix])
            candidates.append(abs(base_val) * scale_map[suffix])

        if not any(_number_matches_any(c, reference_numbers) for c in candidates):
            ungrounded.append(token_str)

    return len(ungrounded) == 0, ungrounded


class ClaimVerificationEngine:
    """Verifies synthesized FSI analyst claims via numeric grounding and optional DeBERTa-v3 NLI."""

    def __init__(
        self,
        nli_verifier: NLIVerifier | None = None,
        entailment_threshold: float = 0.70,
    ) -> None:
        self.nli_verifier = nli_verifier
        self.entailment_threshold = entailment_threshold

    def verify(
        self,
        answer_text: str,
        executed_sql: str,
        execution: QueryExecutionResult,
        extra_context_numbers: set[float] | None = None,
    ) -> VerificationReport:
        """Audit every claim in `answer_text` against executed warehouse rows."""
        claims = split_claims(answer_text)
        premise = build_evidence_premise(executed_sql, execution)

        if not claims:
            return VerificationReport(
                is_trustworthy=False,
                trust_score=0.0,
                claims=[],
                nli_enabled=self.nli_verifier is not None,
                evidence_premise=premise,
                summary="No verifiable claims found in synthesized answer.",
            )

        ref_numbers = _extract_warehouse_reference_numbers(
            executed_sql=executed_sql,
            execution=execution,
            extra_context_numbers=extra_context_numbers,
        )
        # Allow row count itself (e.g., "Returned 5 entities")
        ref_numbers.add(float(execution.row_count))

        verdicts: list[ClaimVerdict] = []
        claim_scores: list[float] = []

        for claim in claims:
            num_ok, ungrounded = check_claim_numbers(claim, ref_numbers)
            nli_res = (
                self.nli_verifier.verify_claim(premise=premise, hypothesis=claim)
                if self.nli_verifier is not None
                else None
            )

            if not num_ok:
                status: ClaimStatus = "CONTRADICTED"
                reason = f"Ungrounded numeric figures not found in query results: {ungrounded}"
                score = 0.0
            elif nli_res is not None:
                if nli_res.label == "contradiction":
                    status = "CONTRADICTED"
                    reason = (
                        f"DeBERTa-v3 NLI contradicted claim "
                        f"(contradiction={nli_res.contradiction_score:.3f})."
                    )
                    score = 0.0
                elif nli_res.label == "entailment" and nli_res.entailment_score >= self.entailment_threshold:
                    status = "SUPPORTED"
                    reason = (
                        f"Numeric grounding passed & NLI entailed "
                        f"(entailment={nli_res.entailment_score:.3f})."
                    )
                    score = nli_res.entailment_score
                else:
                    status = "UNVERIFIED"
                    reason = (
                        f"Numeric grounding passed but NLI did not reach threshold "
                        f"(label={nli_res.label}, entailment={nli_res.entailment_score:.3f})."
                    )
                    score = 0.5 * nli_res.entailment_score
            else:
                status = "SUPPORTED"
                reason = "Numeric grounding passed (local NLI model disabled/not loaded)."
                score = 0.85

            verdicts.append(
                ClaimVerdict(
                    claim=claim,
                    status=status,
                    numeric_grounded=num_ok,
                    ungrounded_numbers=ungrounded,
                    nli_result=nli_res,
                    reason=reason,
                )
            )
            claim_scores.append(score)

        trust_score = round(sum(claim_scores) / len(claim_scores), 4)
        has_contradiction = any(v.status == "CONTRADICTED" for v in verdicts)
        all_supported = all(v.status == "SUPPORTED" for v in verdicts)
        is_trustworthy = all_supported and not has_contradiction

        supported_n = sum(1 for v in verdicts if v.status == "SUPPORTED")
        contradicted_n = sum(1 for v in verdicts if v.status == "CONTRADICTED")
        unverified_n = sum(1 for v in verdicts if v.status == "UNVERIFIED")
        summary = (
            f"Verified {len(verdicts)} claims: {supported_n} SUPPORTED, "
            f"{unverified_n} UNVERIFIED, {contradicted_n} CONTRADICTED "
            f"(TrustScore={trust_score:.2f})."
        )

        return VerificationReport(
            is_trustworthy=is_trustworthy,
            trust_score=trust_score,
            claims=verdicts,
            nli_enabled=self.nli_verifier is not None,
            evidence_premise=premise,
            summary=summary,
        )
