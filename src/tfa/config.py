"""Configuration loader for the Hybrid Trustworthy Financial Analyst stack."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class WarehouseConfig(BaseModel):
    """Configuration for the local DuckDB / SQLite FSI warehouse."""

    backend: Literal["duckdb", "sqlite"] = "duckdb"
    duckdb_path: str = "data/fsi_warehouse.duckdb"
    sqlite_path: str = "data/fsi_warehouse.sqlite"
    seed: int = 42


class KGConfig(BaseModel):
    """Configuration for the NetworkX Schema-Ontology Knowledge Graph."""

    export_path: str = "data/fsi_schema_ontology_kg.json"
    max_join_hops: int = 4


class SandboxConfig(BaseModel):
    """Configuration for the sqlglot AST safety sandbox."""

    dialect: Literal["duckdb", "sqlite"] = "duckdb"
    max_rows: int = Field(default=500, ge=1, le=10000)
    max_joins: int = Field(default=6, ge=0, le=20)
    max_ctes: int = Field(default=5, ge=0, le=20)
    max_subquery_depth: int = Field(default=4, ge=1, le=15)
    block_select_star: bool = False
    block_pii_columns: bool = True
    require_known_schema: bool = True
    require_fk_joins: bool = False
    query_timeout_ms: int = Field(default=5000, ge=100, le=60000)


class CloudLLMConfig(BaseModel):
    """Cloud API LLM configuration (used in Milestone 2+)."""

    provider: str = "openai_compatible"
    model: str = "gpt-4o-mini"
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1500


class LocalNLIConfig(BaseModel):
    """Local HuggingFace DeBERTa-v3 NLI verifier configuration (Milestone 2+)."""

    model_id: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    entailment_threshold: float = 0.75
    device: str = "cpu"


class LocalEmbeddingsConfig(BaseModel):
    """Local HuggingFace sentence-transformers embedding configuration (Milestone 2+)."""

    model_id: str = "BAAI/bge-small-en-v1.5"
    similarity_threshold: float = 0.45
    device: str = "cpu"


class HybridModelsConfig(BaseModel):
    """Hybrid inference stack configuration."""

    cloud_llm: CloudLLMConfig = Field(default_factory=CloudLLMConfig)
    local_nli: LocalNLIConfig = Field(default_factory=LocalNLIConfig)
    local_embeddings: LocalEmbeddingsConfig = Field(default_factory=LocalEmbeddingsConfig)


class AuditConfig(BaseModel):
    """Configuration for FSI compliance audit trail logging."""

    log_path: str = "data/audit_trail.jsonl"
    enabled: bool = True


class AppConfig(BaseSettings):
    """Top-level application configuration supporting YAML + TFA_* env overrides."""

    model_config = SettingsConfigDict(
        env_prefix="TFA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    warehouse: WarehouseConfig = Field(default_factory=WarehouseConfig)
    kg: KGConfig = Field(default_factory=KGConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    hybrid_models: HybridModelsConfig = Field(default_factory=HybridModelsConfig)

    # Optional flat env overrides for convenience (matching .env.example)
    db_backend: Literal["duckdb", "sqlite"] | None = None
    db_path: str | None = None
    sandbox_max_rows: int | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    nli_model: str | None = None
    embedding_model: str | None = None
    hf_device: str | None = None

    @classmethod
    def from_yaml(cls, config_path: str | Path = "configs/default.yaml") -> AppConfig:
        """Load configuration from a YAML file and apply environment overrides."""
        from dotenv import load_dotenv

        load_dotenv(override=False)
        path = Path(config_path)
        raw: dict = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}

        cfg = cls(
            warehouse=WarehouseConfig(**(raw.get("warehouse") or {})),
            kg=KGConfig(**(raw.get("kg") or {})),
            sandbox=SandboxConfig(**(raw.get("sandbox") or {})),
            audit=AuditConfig(**(raw.get("audit") or {})),
            hybrid_models=HybridModelsConfig(**(raw.get("hybrid_models") or {})),
        )
        if cfg.db_backend is not None:
            cfg.warehouse.backend = cfg.db_backend
            cfg.sandbox.dialect = cfg.db_backend
        if cfg.db_path is not None:
            if cfg.warehouse.backend == "duckdb":
                cfg.warehouse.duckdb_path = cfg.db_path
            else:
                cfg.warehouse.sqlite_path = cfg.db_path
        if cfg.sandbox_max_rows is not None:
            cfg.sandbox.max_rows = cfg.sandbox_max_rows
        if cfg.llm_provider is not None:
            cfg.hybrid_models.cloud_llm.provider = cfg.llm_provider
        if cfg.llm_model is not None:
            cfg.hybrid_models.cloud_llm.model = cfg.llm_model
        if cfg.llm_base_url is not None:
            cfg.hybrid_models.cloud_llm.base_url = cfg.llm_base_url
        if cfg.llm_api_key is not None:
            cfg.hybrid_models.cloud_llm.api_key = cfg.llm_api_key
        if cfg.nli_model is not None:
            cfg.hybrid_models.local_nli.model_id = cfg.nli_model
        if cfg.embedding_model is not None:
            cfg.hybrid_models.local_embeddings.model_id = cfg.embedding_model
        if cfg.hf_device is not None:
            cfg.hybrid_models.local_nli.device = cfg.hf_device
            cfg.hybrid_models.local_embeddings.device = cfg.hf_device
        return cfg
