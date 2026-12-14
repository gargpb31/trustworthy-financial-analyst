"""Protocol and data structures for Cloud API LLM providers (Milestone 2+)."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field


class LLMResponse(BaseModel):
    """Structured response returned by a cloud LLM client."""

    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    metadata: dict[str, str] = Field(default_factory=dict)


class CloudLLMClient(Protocol):
    """Protocol for Cloud API LLM providers (OpenAI-compatible, Anthropic, Gemini)."""

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a completion given system and user prompts."""
        ...
