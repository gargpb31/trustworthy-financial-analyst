"""KG-grounded text-to-SQL generator with AST self-repair loop."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from tfa.kg.retriever import GroundingResult
from tfa.llm.base import CloudLLMClient
from tfa.sandbox.ast_validator import SQLASTValidator, SandboxValidationResult


_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def extract_sql_from_response(raw_text: str) -> str:
    """Extract clean SQL from a fenced markdown block or raw LLM output."""
    match = _SQL_FENCE_RE.search(raw_text)
    if match:
        return match.group(1).strip()
    cleaned = raw_text.strip()
    if cleaned.lower().startswith("sql:"):
        cleaned = cleaned[4:].strip()
    return cleaned


@dataclass(frozen=True)
class SQLGenerationResult:
    """Result of KG-grounded SQL generation and AST validation/repair."""

    success: bool
    sql: str | None
    validation: SandboxValidationResult | None
    attempts: int
    repair_history: list[str] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0


class SQLGenerator:
    """Generates and AST-verifies FSI SQL queries using a Cloud LLM + KG context."""

    def __init__(
        self,
        llm_client: CloudLLMClient,
        validator: SQLASTValidator,
        dialect: str = "duckdb",
        max_repair_attempts: int = 2,
    ) -> None:
        self.llm_client = llm_client
        self.validator = validator
        self.dialect = dialect
        self.max_repair_attempts = max_repair_attempts

    def generate_and_validate(
        self,
        question: str,
        grounding: GroundingResult,
    ) -> SQLGenerationResult:
        """Generate SQL grounded in the KG and repair AST/schema violations if needed."""
        system_prompt = (
            f"You are a precision Financial Services Industry (FSI) SQL engineer writing {self.dialect.upper()} SQL.\n"
            "Rules:\n"
            "1. Emit ONLY a single read-only SELECT (or WITH ... SELECT) query.\n"
            "2. Use ONLY the tables, columns, and verified FK join paths provided in the grounded schema.\n"
            "3. Never reference restricted PII columns (e.g., tax_id_masked) or use SELECT * on client tables.\n"
            "4. Never use DDL/DML, file-reading functions, or system tables.\n"
            "5. Return ONLY the SQL statement inside a ```sql``` block with no extra commentary."
        )

        base_user_prompt = (
            f"Analyst Question:\n{question}\n\n"
            f"{grounding.context_prompt}\n"
        )
        if grounding.governance_warnings:
            base_user_prompt += "\n=== GOVERNANCE POLICIES ===\n" + "\n".join(
                f"- {w}" for w in grounding.governance_warnings
            )

        repair_history: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        current_prompt = base_user_prompt
        last_validation: SandboxValidationResult | None = None

        total_attempts = 1 + self.max_repair_attempts
        for attempt in range(1, total_attempts + 1):
            llm_resp = self.llm_client.generate(system_prompt=system_prompt, user_prompt=current_prompt)
            prompt_tokens += llm_resp.prompt_tokens
            completion_tokens += llm_resp.completion_tokens

            candidate_sql = extract_sql_from_response(llm_resp.content)
            validation = self.validator.validate(candidate_sql)
            last_validation = validation

            if validation.is_safe and validation.normalized_sql:
                return SQLGenerationResult(
                    success=True,
                    sql=validation.normalized_sql,
                    validation=validation,
                    attempts=attempt,
                    repair_history=repair_history,
                    total_prompt_tokens=prompt_tokens,
                    total_completion_tokens=completion_tokens,
                )

            error_summary = "; ".join(validation.error_messages)
            repair_history.append(f"Attempt {attempt} rejected: {error_summary}")

            if attempt < total_attempts:
                current_prompt = (
                    f"{base_user_prompt}\n\n"
                    f"Your previous SQL attempt was rejected by the AST Safety Sandbox:\n"
                    f"Previous SQL:\n```sql\n{candidate_sql}\n```\n"
                    f"Violations:\n{error_summary}\n\n"
                    "Fix ALL violations strictly using only the grounded schema and return a valid ```sql``` query."
                )

        return SQLGenerationResult(
            success=False,
            sql=None,
            validation=last_validation,
            attempts=total_attempts,
            repair_history=repair_history,
            total_prompt_tokens=prompt_tokens,
            total_completion_tokens=completion_tokens,
        )
