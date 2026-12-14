"""Evidence-grounded FSI narrative answer synthesizer."""

from __future__ import annotations

import json
from dataclasses import dataclass

from tfa.kg.retriever import GroundingResult
from tfa.llm.base import CloudLLMClient
from tfa.warehouse.engine import QueryExecutionResult


@dataclass(frozen=True)
class SynthesisResult:
    """Synthesized analyst answer with token accounting."""

    answer: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class AnswerSynthesizer:
    """Synthesizes concise, verifiable FSI explanations strictly from executed query rows."""

    def __init__(self, llm_client: CloudLLMClient, max_evidence_rows: int = 30) -> None:
        self.llm_client = llm_client
        self.max_evidence_rows = max_evidence_rows

    def synthesize(
        self,
        question: str,
        grounding: GroundingResult,
        executed_sql: str,
        execution: QueryExecutionResult,
    ) -> SynthesisResult:
        """Draft a grounded executive FSI answer from bounded warehouse query results."""
        system_prompt = (
            "You are a Trustworthy Financial Analyst for institutional banking & compliance.\n"
            "CRITICAL GROUNDING RULES:\n"
            "1. State ONLY facts, entity names, and numbers directly observed in the Query Results JSON.\n"
            "2. Do NOT extrapolate, estimate, or invent any figures not present in the rows.\n"
            "3. Write concise, declarative sentences so each claim can be verified by NLI and numeric audit.\n"
            "4. If the query returned 0 rows, state explicitly that no matching records were found."
        )

        preview_rows = execution.rows[: self.max_evidence_rows]
        evidence_payload = json.dumps(preview_rows, indent=2, default=str)

        concept_notes = "\n".join(
            f"- {c.name}: {c.formula_sql}" + (f" ({c.regulatory_ref})" if c.regulatory_ref else "")
            for c in grounding.matched_concepts
        )

        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Executed Verified SQL:\n```sql\n{executed_sql}\n```\n\n"
            f"Query Results ({execution.row_count} rows, truncated={execution.truncated}):\n"
            f"```json\n{evidence_payload}\n```\n"
        )
        if concept_notes:
            user_prompt += f"\nOntology Definitions:\n{concept_notes}\n"

        resp = self.llm_client.generate(system_prompt=system_prompt, user_prompt=user_prompt)
        return SynthesisResult(
            answer=resp.content,
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )
