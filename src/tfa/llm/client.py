"""Cloud API LLM clients (OpenAI-compatible, Anthropic, Gemini) using httpx."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import httpx

from tfa.llm.base import CloudLLMClient, LLMResponse

if TYPE_CHECKING:
    from tfa.config import CloudLLMConfig


class LLMClientError(RuntimeError):
    """Raised when a Cloud API LLM request fails or is misconfigured."""


def resolve_cloud_api_key(provider: str, explicit_key: str | None = None) -> str:
    """Resolve an API key from explicit config or standard environment variables."""
    if explicit_key is not None:
        return explicit_key.strip()
    tfa_key = os.getenv("TFA_LLM_API_KEY", "").strip()
    if tfa_key:
        return tfa_key

    norm = provider.strip().lower()
    env_candidates = {
        "openai": ("OPENAI_API_KEY",),
        "openai_compatible": ("OPENAI_API_KEY", "OPENROUTER_API_KEY"),
        "openrouter": ("OPENROUTER_API_KEY", "OPENAI_API_KEY"),
        "anthropic": ("ANTHROPIC_API_KEY",),
        "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    }.get(norm, ("OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"))

    for env_name in env_candidates:
        val = os.getenv(env_name, "").strip()
        if val:
            return val
    return ""


class OpenAICompatibleLLMClient:
    """HTTP client for OpenAI-compatible chat completion APIs (OpenAI, OpenRouter, vLLM, Gemini-compat)."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1500,
        timeout_seconds: float = 45.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.api_key = resolve_cloud_api_key("openai_compatible", api_key)
        default_base = (
            "https://openrouter.ai/api/v1"
            if os.getenv("OPENROUTER_API_KEY") and not os.getenv("OPENAI_API_KEY")
            else "https://api.openai.com/v1"
        )
        self.base_url = (base_url or os.getenv("TFA_LLM_BASE_URL") or default_base).rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Send a chat completion request and return structured LLMResponse."""
        if not self.api_key:
            raise LLMClientError(
                "Missing Cloud LLM API key. Set TFA_LLM_API_KEY (or OPENAI_API_KEY) in .env."
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise LLMClientError(f"Cloud LLM HTTP error calling {url}: {exc}") from exc
        except ValueError as exc:
            raise LLMClientError(f"Cloud LLM returned invalid JSON: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMClientError(f"Cloud LLM response contained no choices: {data}")

        content = (choices[0].get("message") or {}).get("content", "")
        usage = data.get("usage") or {}
        return LLMResponse(
            content=str(content).strip(),
            model=str(data.get("model") or self.model),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            metadata={"provider": "openai_compatible", "base_url": self.base_url},
        )


class AnthropicLLMClient:
    """HTTP client for Anthropic Messages API (/v1/messages)."""

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-latest",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1500,
        timeout_seconds: float = 45.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.api_key = resolve_cloud_api_key("anthropic", api_key)
        self.base_url = (base_url or "https://api.anthropic.com/v1").rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        if not self.api_key:
            raise LLMClientError(
                "Missing Anthropic API key. Set TFA_LLM_API_KEY or ANTHROPIC_API_KEY in .env."
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "system": system_prompt,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/messages"

        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise LLMClientError(f"Anthropic HTTP error calling {url}: {exc}") from exc
        except ValueError as exc:
            raise LLMClientError(f"Anthropic returned invalid JSON: {exc}") from exc

        blocks = data.get("content") or []
        text_parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
        usage = data.get("usage") or {}
        return LLMResponse(
            content="\n".join(text_parts).strip(),
            model=str(data.get("model") or self.model),
            prompt_tokens=int(usage.get("input_tokens", 0)),
            completion_tokens=int(usage.get("output_tokens", 0)),
            metadata={"provider": "anthropic", "base_url": self.base_url},
        )


class GeminiLLMClient:
    """HTTP client for Google Gemini Developer API (generateContent)."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1500,
        timeout_seconds: float = 45.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.api_key = resolve_cloud_api_key("gemini", api_key)
        self.base_url = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        if not self.api_key:
            raise LLMClientError(
                "Missing Gemini API key. Set TFA_LLM_API_KEY or GEMINI_API_KEY in .env."
            )

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/models/{self.model}:generateContent"

        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise LLMClientError(f"Gemini HTTP error calling {url}: {exc}") from exc
        except ValueError as exc:
            raise LLMClientError(f"Gemini returned invalid JSON: {exc}") from exc

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMClientError(f"Gemini response contained no candidates: {data}")
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        text = "\n".join(p.get("text", "") for p in parts if "text" in p)
        usage = data.get("usageMetadata") or {}
        return LLMResponse(
            content=text.strip(),
            model=self.model,
            prompt_tokens=int(usage.get("promptTokenCount", 0)),
            completion_tokens=int(usage.get("candidatesTokenCount", 0)),
            metadata={"provider": "gemini", "base_url": self.base_url},
        )


def create_llm_client(cfg: CloudLLMConfig) -> CloudLLMClient:
    """Instantiate the configured Cloud API LLM client."""
    provider = cfg.provider.strip().lower()
    if provider == "anthropic":
        return AnthropicLLMClient(
            model=cfg.model,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )
    if provider == "gemini":
        return GeminiLLMClient(
            model=cfg.model,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
        )
    return OpenAICompatibleLLMClient(
        model=cfg.model,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
    )
