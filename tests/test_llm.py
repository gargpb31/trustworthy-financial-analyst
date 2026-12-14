"""Unit tests for Cloud API LLM client, KG-grounded SQL generator, and answer synthesizer."""

from __future__ import annotations

import json

import httpx
import pytest

from tfa.config import AppConfig, CloudLLMConfig
from tfa.llm import (
    AnthropicLLMClient,
    AnswerSynthesizer,
    GeminiLLMClient,
    LLMClientError,
    LLMResponse,
    OpenAICompatibleLLMClient,
    SQLGenerator,
    create_llm_client,
    extract_sql_from_response,
)
from tfa.sandbox import SQLASTValidator, SandboxPolicy
from tfa.warehouse.engine import QueryExecutionResult


class _SequenceLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append((system_prompt, user_prompt))
        text = self._responses.pop(0)
        return LLMResponse(content=text, model="mock-gpt", prompt_tokens=100, completion_tokens=25)


def test_extract_sql_from_response():
    assert extract_sql_from_response("```sql\nSELECT 1;\n```") == "SELECT 1;"
    assert extract_sql_from_response("```\nSELECT 2\n```") == "SELECT 2"
    assert extract_sql_from_response("SQL: SELECT 3") == "SELECT 3"


def test_openai_compatible_client_with_mock_transport():
    captured_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "gpt-4o-mini"
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": "SELECT entity_id FROM dim_legal_entity"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            },
        )

    client = OpenAICompatibleLLMClient(
        model="gpt-4o-mini",
        api_key="test-key",
        base_url="https://mock.api/v1",
        transport=httpx.MockTransport(handler),
    )
    resp = client.generate("sys", "usr")
    assert resp.content == "SELECT entity_id FROM dim_legal_entity"
    assert resp.prompt_tokens == 50
    assert resp.completion_tokens == 12
    assert captured_headers["authorization"] == "Bearer test-key"


def test_openai_compatible_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("TFA_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    client = OpenAICompatibleLLMClient(api_key="")
    with pytest.raises(LLMClientError):
        client.generate("sys", "usr")


def test_anthropic_and_gemini_clients_with_mock_transport():
    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "ant-key"
        return httpx.Response(
            200,
            json={
                "model": "claude-3-5-sonnet-latest",
                "content": [{"type": "text", "text": "SELECT entity_id FROM dim_legal_entity"}],
                "usage": {"input_tokens": 40, "output_tokens": 10},
            },
        )

    ant = AnthropicLLMClient(api_key="ant-key", transport=httpx.MockTransport(anthropic_handler))
    res_a = ant.generate("sys", "usr")
    assert res_a.content == "SELECT entity_id FROM dim_legal_entity"
    assert res_a.prompt_tokens == 40

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "gem-key"
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "SELECT client_id FROM dim_client"}]}}],
                "usageMetadata": {"promptTokenCount": 35, "candidatesTokenCount": 8},
            },
        )

    gem = GeminiLLMClient(api_key="gem-key", transport=httpx.MockTransport(gemini_handler))
    res_g = gem.generate("sys", "usr")
    assert res_g.content == "SELECT client_id FROM dim_client"
    assert res_g.prompt_tokens == 35


def test_create_llm_client_and_app_config_env_overrides(monkeypatch):
    monkeypatch.setenv("TFA_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("TFA_LLM_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("TFA_LLM_API_KEY", "test-gem-key")
    cfg = AppConfig.from_yaml("configs/default.yaml")
    assert cfg.hybrid_models.cloud_llm.provider == "gemini"
    assert cfg.hybrid_models.cloud_llm.model == "gemini-2.5-flash"

    client = create_llm_client(cfg.hybrid_models.cloud_llm)
    assert isinstance(client, GeminiLLMClient)
    assert isinstance(create_llm_client(CloudLLMConfig(provider="anthropic", api_key="k")), AnthropicLLMClient)
    assert isinstance(create_llm_client(CloudLLMConfig(provider="openai_compatible", api_key="k")), OpenAICompatibleLLMClient)


def test_sql_generator_self_repairs_ast_and_pii_violations(kg_retriever):
    grounding = kg_retriever.ground_query("Show CET1 ratio by legal entity")
    validator = SQLASTValidator(kg_retriever, SandboxPolicy(dialect="duckdb", max_rows=100))

    # Attempt 1 tries restricted PII column; Attempt 2 repairs to valid query
    llm = _SequenceLLM(
        [
            "```sql\nSELECT client_id, tax_id_masked FROM dim_client\n```",
            "```sql\nSELECT e.entity_name, m.cet1_ratio_pct FROM dim_legal_entity e JOIN fact_financial_metrics m ON e.entity_id = m.entity_id\n```",
        ]
    )
    generator = SQLGenerator(llm_client=llm, validator=validator, dialect="duckdb", max_repair_attempts=2)
    res = generator.generate_and_validate("Show CET1 ratio by legal entity", grounding)

    assert res.success is True
    assert res.attempts == 2
    assert len(res.repair_history) == 1
    assert "PII_COLUMN_BLOCKED" in res.repair_history[0]
    assert "LIMIT 100" in (res.sql or "")
    assert res.total_prompt_tokens == 200


def test_sql_generator_fails_after_max_repairs(kg_retriever):
    grounding = kg_retriever.ground_query("Show CET1 ratio")
    validator = SQLASTValidator(kg_retriever, SandboxPolicy(dialect="duckdb"))
    llm = _SequenceLLM(["DROP TABLE dim_client;", "DROP TABLE dim_account;"])
    generator = SQLGenerator(llm_client=llm, validator=validator, dialect="duckdb", max_repair_attempts=1)

    res = generator.generate_and_validate("Delete data", grounding)
    assert res.success is False
    assert res.sql is None
    assert res.attempts == 2
    assert len(res.repair_history) == 2


def test_answer_synthesizer_includes_rows_and_sql(kg_retriever):
    grounding = kg_retriever.ground_query("Show CET1 ratio")
    llm = _SequenceLLM(["Domyn Eurobank AG reported a CET1 ratio of 14.38% in 2026Q1."])
    synth = AnswerSynthesizer(llm_client=llm)

    exec_res = QueryExecutionResult(
        columns=["entity_name", "fiscal_period", "cet1_ratio_pct"],
        rows=[{"entity_name": "Domyn Eurobank AG", "fiscal_period": "2026Q1", "cet1_ratio_pct": 14.38}],
        row_count=1,
        truncated=False,
        execution_time_ms=1.2,
        backend="duckdb",
    )
    out = synth.synthesize("What is CET1?", grounding, "SELECT ...", exec_res)
    assert "14.38%" in out.answer
    assert "Domyn Eurobank AG" in llm.calls[0][1]
