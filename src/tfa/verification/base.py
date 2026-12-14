"""Protocols for local HuggingFace DeBERTa-v3 NLI and sentence-transformers (Milestone 2+)."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel


class NLIResult(BaseModel):
    """Entailment verification result from a local NLI model."""

    label: Literal["entailment", "neutral", "contradiction"]
    entailment_score: float
    neutral_score: float
    contradiction_score: float


class NLIVerifier(Protocol):
    """Protocol for local HuggingFace DeBERTa-v3 claim-vs-evidence verification."""

    def verify_claim(self, premise: str, hypothesis: str) -> NLIResult:
        """Score whether the database/KG premise entails the analyst claim."""
        ...


class SemanticEmbedder(Protocol):
    """Protocol for local HuggingFace sentence-transformers schema/concept embeddings."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into dense L2-normalized embedding vectors."""
        ...
