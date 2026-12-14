"""Local HuggingFace NLI, semantic embeddings, and claim verification engine."""

from tfa.verification.base import NLIResult, NLIVerifier, SemanticEmbedder
from tfa.verification.claim_checker import (
    ClaimStatus,
    ClaimVerdict,
    ClaimVerificationEngine,
    VerificationReport,
    build_evidence_premise,
    check_claim_numbers,
    split_claims,
)
from tfa.verification.embeddings import HFSemanticEmbedder, cosine_similarity, make_semantic_scorer
from tfa.verification.nli import DeBERTaNLIVerifier, resolve_nli_label_map

__all__ = [
    "ClaimStatus",
    "ClaimVerdict",
    "ClaimVerificationEngine",
    "DeBERTaNLIVerifier",
    "HFSemanticEmbedder",
    "NLIResult",
    "NLIVerifier",
    "SemanticEmbedder",
    "VerificationReport",
    "build_evidence_premise",
    "check_claim_numbers",
    "cosine_similarity",
    "make_semantic_scorer",
    "resolve_nli_label_map",
    "split_claims",
]
