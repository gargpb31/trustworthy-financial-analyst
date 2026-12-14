"""OpenAI-compatible Cloud API LLM client using httpx."""

from __future__ import annotations

import os
from typing import Any

import httpx

from tfa.llm.base import LLMResponse


class LLMClientError(RuntimeError):
    """Raised when a Cloud API LLM request fails or is misconfigured."""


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
        self.api_key = api_key if api_key is not None else os.getenv("TFA_LLM_API_KEY", "")
        self.base_url = (
            base_url or os.getenv("TFA_LLM_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Send a chat completion request and return structured LLMResponse."""
        if not self.api_key:
            raise LLMClientError(
                "Missing Cloud LLM API key. Set TFA_LLM_API_KEY in your environment or .env file."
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
