"""End-to-end Hybrid Trustworthy Financial Analyst orchestrator."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from tfa.audit import AuditTrailLogger
from tfa.config import AppConfig
from tfa.kg import SchemaOntologyRetriever, build_schema_ontology_kg
from tfa.llm import (
    AnswerSynthesizer,
    CloudLLMClient,
    OpenAICompatibleLLMClient,
    SQLGenerationResult,
    SQLGenerator,
)
from tfa.sandbox import SQLASTValidator, SafeQueryResult, SafeSQLExecutor, SandboxPolicy
from tfa.verification import (
    ClaimVerificationEngine,
    DeBERTaNLIVerifier,
    HFSemanticEmbedder,
    NLIVerifier,
    VerificationReport,
    make_semantic_scorer,
)
from tfa.warehouse import FSIWarehouse


@dataclass(frozen=True)
class AnalystReport:
    """Complete auditable trace and verified answer for a financial analyst query."""

    success: bool
    question: str
    answer: str | None
    sql: str | None
    grounding_concepts: list[str] = field(default_factory=list)
    grounding_tables: list[str] = field(default_factory=list)
    sql_generation: SQLGenerationResult | None = None
    execution: SafeQueryResult | None = None
    verification: VerificationReport | None = None
    error: str | None = None
    total_latency_ms: float = 0.0


class TrustworthyFinancialAnalyst:
    """Hybrid orchestrator: KG Grounding -> Cloud SQL Gen -> AST Sandbox -> Read-Only Exec -> NLI/Numeric Verify."""

    def __init__(
        self,
        warehouse: FSIWarehouse,
        kg_retriever: SchemaOntologyRetriever,
        llm_client: CloudLLMClient,
        nli_verifier: NLIVerifier | None = None,
        semantic_scorer: Callable[[str, list[str]], list[float]] | None = None,
        sandbox_policy: SandboxPolicy | None = None,
        max_repair_attempts: int = 2,
        entailment_threshold: float = 0.70,
        audit_logger: AuditTrailLogger | None = None,
    ) -> None:
        self.warehouse = warehouse
        self.kg_retriever = kg_retriever
        self.semantic_scorer = semantic_scorer
        self.audit_logger = audit_logger

        effective_policy = sandbox_policy or SandboxPolicy(dialect=warehouse.backend)
        self.validator = SQLASTValidator(kg_retriever=kg_retriever, policy=effective_policy)
        self.executor = SafeSQLExecutor(
            warehouse=warehouse,
            kg_retriever=kg_retriever,
            policy=effective_policy,
        )
        self.sql_generator = SQLGenerator(
            llm_client=llm_client,
            validator=self.validator,
            dialect=effective_policy.dialect,
            max_repair_attempts=max_repair_attempts,
        )
        self.synthesizer = AnswerSynthesizer(llm_client=llm_client)
        self.claim_verifier = ClaimVerificationEngine(
            nli_verifier=nli_verifier,
            entailment_threshold=entailment_threshold,
        )

    @classmethod
    def from_config(
        cls,
        cfg: AppConfig,
        llm_client: CloudLLMClient | None = None,
        enable_local_hf_models: bool = True,
    ) -> TrustworthyFinancialAnalyst:
        """Instantiate the full hybrid stack from AppConfig."""
        db_path = (
            cfg.warehouse.duckdb_path
            if cfg.warehouse.backend == "duckdb"
            else cfg.warehouse.sqlite_path
        )
        warehouse = FSIWarehouse(backend=cfg.warehouse.backend, db_path=db_path)
        warehouse.initialize(overwrite=False, seed=cfg.warehouse.seed)

        kg = build_schema_ontology_kg()
        retriever = SchemaOntologyRetriever(kg)

        client: CloudLLMClient = llm_client or OpenAICompatibleLLMClient(
            model=cfg.hybrid_models.cloud_llm.model,
            temperature=cfg.hybrid_models.cloud_llm.temperature,
            max_tokens=cfg.hybrid_models.cloud_llm.max_tokens,
        )

        policy = SandboxPolicy(
            dialect=cfg.warehouse.backend,
            max_rows=cfg.sandbox.max_rows,
            max_joins=cfg.sandbox.max_joins,
            max_ctes=cfg.sandbox.max_ctes,
            max_subquery_depth=cfg.sandbox.max_subquery_depth,
            block_select_star=cfg.sandbox.block_select_star,
            block_pii_columns=cfg.sandbox.block_pii_columns,
            require_known_schema=cfg.sandbox.require_known_schema,
            require_fk_joins=cfg.sandbox.require_fk_joins,
        )

        nli_verifier: NLIVerifier | None = None
        semantic_scorer: Callable[[str, list[str]], list[float]] | None = None
        if enable_local_hf_models:
            nli_verifier = DeBERTaNLIVerifier(
                model_id=cfg.hybrid_models.local_nli.model_id,
                device=cfg.hybrid_models.local_nli.device,
            )
            embedder = HFSemanticEmbedder(
                model_id=cfg.hybrid_models.local_embeddings.model_id,
                device=cfg.hybrid_models.local_embeddings.device,
            )
            semantic_scorer = make_semantic_scorer(embedder)

        audit_logger = AuditTrailLogger(cfg.audit.log_path) if cfg.audit.enabled else None

        return cls(
            warehouse=warehouse,
            kg_retriever=retriever,
            llm_client=client,
            nli_verifier=nli_verifier,
            semantic_scorer=semantic_scorer,
            sandbox_policy=policy,
            entailment_threshold=cfg.hybrid_models.local_nli.entailment_threshold,
            audit_logger=audit_logger,
        )

    def _finalize(self, report: AnalystReport) -> AnalystReport:
        if self.audit_logger is not None:
            self.audit_logger.log_report(report, backend=self.warehouse.backend)
        return report

    def analyze(self, question: str) -> AnalystReport:
        """Run the full verifiable text-to-SQL and claim verification pipeline."""
        start = time.perf_counter()

        # 1. Ground question against Schema-Ontology KG
        grounding = self.kg_retriever.ground_query(
            question,
            semantic_scorer=self.semantic_scorer,
        )
        concept_names = [c.name for c in grounding.matched_concepts]

        # Fallback if a very broad question matched no specific concept
        if not grounding.relevant_tables:
            grounding = self.kg_retriever.ground_query(
                f"{question} dim_legal_entity dim_client dim_account fact_positions fact_financial_metrics",
                semantic_scorer=None,
            )

        # 2. Generate SQL + AST validation/repair loop
        sql_gen = self.sql_generator.generate_and_validate(question=question, grounding=grounding)
        if not sql_gen.success or not sql_gen.sql:
            elapsed = round((time.perf_counter() - start) * 1000.0, 2)
            return self._finalize(
                AnalystReport(
                    success=False,
                    question=question,
                    answer=None,
                    sql=None,
                    grounding_concepts=concept_names,
                    grounding_tables=grounding.relevant_tables,
                    sql_generation=sql_gen,
                    error=(
                        "SQL generation failed AST safety verification: "
                        + ("; ".join(sql_gen.repair_history) or "Unknown validation error")
                    ),
                    total_latency_ms=elapsed,
                )
            )

        # 3. Execute safely in read-only warehouse
        exec_res = self.executor.run(sql_gen.sql)
        if not exec_res.success or exec_res.execution is None:
            elapsed = round((time.perf_counter() - start) * 1000.0, 2)
            return self._finalize(
                AnalystReport(
                    success=False,
                    question=question,
                    answer=None,
                    sql=sql_gen.sql,
                    grounding_concepts=concept_names,
                    grounding_tables=grounding.relevant_tables,
                    sql_generation=sql_gen,
                    execution=exec_res,
                    error=exec_res.error or "Warehouse execution failed.",
                    total_latency_ms=elapsed,
                )
            )

        # 4. Synthesize grounded answer from bounded warehouse rows
        synth = self.synthesizer.synthesize(
            question=question,
            grounding=grounding,
            executed_sql=sql_gen.sql,
            execution=exec_res.execution,
        )

        # 5. Verify claims (numeric grounding + local DeBERTa-v3 NLI)
        verification = self.claim_verifier.verify(
            answer_text=synth.answer,
            executed_sql=sql_gen.sql,
            execution=exec_res.execution,
        )

        elapsed = round((time.perf_counter() - start) * 1000.0, 2)
        return self._finalize(
            AnalystReport(
                success=True,
                question=question,
                answer=synth.answer,
                sql=sql_gen.sql,
                grounding_concepts=concept_names,
                grounding_tables=grounding.relevant_tables,
                sql_generation=sql_gen,
                execution=exec_res,
                verification=verification,
                total_latency_ms=elapsed,
            )
        )
