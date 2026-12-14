"""Safe SQL execution pipeline combining sqlglot AST verification and read-only warehouse execution."""

from __future__ import annotations

from dataclasses import dataclass, field

from tfa.kg.retriever import SchemaOntologyRetriever
from tfa.sandbox.ast_validator import SQLASTValidator, SandboxValidationResult
from tfa.sandbox.policies import SandboxPolicy
from tfa.warehouse.engine import FSIWarehouse, QueryExecutionResult


@dataclass(frozen=True)
class SafeQueryResult:
    """Combined AST validation + read-only execution outcome."""

    success: bool
    validation: SandboxValidationResult
    execution: QueryExecutionResult | None = None
    error: str | None = None
    audit_metadata: dict[str, object] = field(default_factory=dict)


class SafeSQLExecutor:
    """Validates SQL with SQLASTValidator and executes only safe normalized queries read-only."""

    def __init__(
        self,
        warehouse: FSIWarehouse,
        kg_retriever: SchemaOntologyRetriever,
        policy: SandboxPolicy | None = None,
    ) -> None:
        effective_policy = policy or SandboxPolicy(dialect=warehouse.backend)
        if effective_policy.dialect != warehouse.backend:
            effective_policy = SandboxPolicy(
                dialect=warehouse.backend,
                max_rows=effective_policy.max_rows,
                max_joins=effective_policy.max_joins,
                max_ctes=effective_policy.max_ctes,
                max_subquery_depth=effective_policy.max_subquery_depth,
                block_select_star=effective_policy.block_select_star,
                block_pii_columns=effective_policy.block_pii_columns,
                require_known_schema=effective_policy.require_known_schema,
                require_fk_joins=effective_policy.require_fk_joins,
            )
        self.warehouse = warehouse
        self.policy = effective_policy
        self.validator = SQLASTValidator(kg_retriever=kg_retriever, policy=self.policy)

    def run(self, sql: str) -> SafeQueryResult:
        """Validate SQL via AST sandbox; if safe, execute against read-only FSI warehouse."""
        validation = self.validator.validate(sql)
        if not validation.is_safe or not validation.normalized_sql:
            return SafeQueryResult(
                success=False,
                validation=validation,
                execution=None,
                error="; ".join(validation.error_messages) or "SQL failed sandbox validation.",
                audit_metadata={
                    "backend": self.warehouse.backend,
                    "blocked_codes": [v.code for v in validation.violations],
                },
            )

        try:
            exec_res = self.warehouse.execute_readonly(
                validation.normalized_sql,
                max_rows=self.policy.max_rows,
            )
            return SafeQueryResult(
                success=True,
                validation=validation,
                execution=exec_res,
                audit_metadata={
                    "backend": self.warehouse.backend,
                    "tables": validation.referenced_tables,
                    "columns": validation.referenced_columns,
                    "applied_limit": validation.applied_limit,
                    "execution_time_ms": exec_res.execution_time_ms,
                },
            )
        except Exception as exc:
            return SafeQueryResult(
                success=False,
                validation=validation,
                execution=None,
                error=f"Read-only execution failed: {exc}",
                audit_metadata={"backend": self.warehouse.backend},
            )
