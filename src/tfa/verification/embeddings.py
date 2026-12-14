"""Local HuggingFace sentence-transformers semantic embedder and KG scorer."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from tfa.verification.base import SemanticEmbedder


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two dense vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class HFSemanticEmbedder:
    """Lazy-loaded local HuggingFace sentence-transformers encoder."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-small-en-v1.5",
        device: str = "cpu",
        normalize_embeddings: bool = True,
        model: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self._model = model

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for local semantic grounding. "
                "Install with: pip install -e '.[hybrid-ml]'"
            ) from exc
        self._model = SentenceTransformer(self.model_id, device=self.device)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into dense float vectors."""
        if not texts:
            return []
        model = self._ensure_loaded()
        vectors = model.encode(
            texts,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        return [list(map(float, row)) for row in vectors]


def make_semantic_scorer(
    embedder: SemanticEmbedder,
) -> Callable[[str, list[str]], list[float]]:
    """Build a cached semantic_scorer callable compatible with SchemaOntologyRetriever.ground_query."""
    cache: dict[tuple[str, ...], list[list[float]]] = {}

    def _score(query: str, candidates: list[str]) -> list[float]:
        if not candidates:
            return []
        key = tuple(candidates)
        if key not in cache:
            cache[key] = embedder.encode(candidates)
        cand_vecs = cache[key]
        query_vec = embedder.encode([query])[0]
        return [max(0.0, cosine_similarity(query_vec, cv)) for cv in cand_vecs]

    return _score
