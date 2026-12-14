"""Local HuggingFace DeBERTa-v3 Natural Language Inference (NLI) claim verifier."""

from __future__ import annotations

from typing import Any, Literal

from tfa.verification.base import NLIResult


NLI_LABEL = Literal["entailment", "neutral", "contradiction"]


def _softmax(logits: list[float]) -> list[float]:
    import math

    max_l = max(logits)
    exps = [math.exp(x - max_l) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def resolve_nli_label_map(id2label: dict[int | str, str]) -> dict[NLI_LABEL, int]:
    """Map model output indices to canonical NLI labels dynamically."""
    mapping: dict[NLI_LABEL, int] = {}
    for raw_idx, raw_label in id2label.items():
        idx = int(raw_idx)
        norm = raw_label.strip().lower()
        if "entail" in norm:
            mapping["entailment"] = idx
        elif "contradict" in norm:
            mapping["contradiction"] = idx
        elif "neutral" in norm:
            mapping["neutral"] = idx
    if set(mapping.keys()) != {"entailment", "neutral", "contradiction"}:
        raise ValueError(f"Unable to map id2label to NLI labels: {id2label}")
    return mapping


class DeBERTaNLIVerifier:
    """Local HuggingFace DeBERTa-v3 NLI verifier for premise-vs-claim scoring."""

    def __init__(
        self,
        model_id: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        device: str = "cpu",
        max_length: int = 512,
        tokenizer: Any | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.max_length = max_length
        self._tokenizer = tokenizer
        self._model = model
        self._label_map: dict[NLI_LABEL, int] | None = (
            resolve_nli_label_map(model.config.id2label) if model is not None else None
        )

    def _ensure_loaded(self) -> tuple[Any, Any, dict[NLI_LABEL, int]]:
        if self._tokenizer is not None and self._model is not None and self._label_map is not None:
            return self._tokenizer, self._model, self._label_map

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "transformers and torch are required for local DeBERTa-v3 NLI verification. "
                "Install with: pip install -e '.[hybrid-ml]'"
            ) from exc

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        self._model.to(self.device)
        self._model.eval()
        self._label_map = resolve_nli_label_map(self._model.config.id2label)
        self._torch = torch
        return self._tokenizer, self._model, self._label_map

    def verify_claim(self, premise: str, hypothesis: str) -> NLIResult:
        """Score whether the database evidence premise entails the hypothesis claim."""
        tokenizer, model, label_map = self._ensure_loaded()
        inputs = tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        torch_mod = getattr(self, "_torch", None)
        if torch_mod is not None:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch_mod.no_grad():
                outputs = model(**inputs)
        else:
            outputs = model(**inputs)

        raw_logits = outputs.logits[0]
        logits_list = (
            raw_logits.tolist() if hasattr(raw_logits, "tolist") else list(map(float, raw_logits))
        )
        probs = _softmax([float(x) for x in logits_list])

        ent = round(probs[label_map["entailment"]], 6)
        neu = round(probs[label_map["neutral"]], 6)
        con = round(probs[label_map["contradiction"]], 6)

        best_label: NLI_LABEL = max(
            (("entailment", ent), ("neutral", neu), ("contradiction", con)),
            key=lambda item: item[1],
        )[0]

        return NLIResult(
            label=best_label,
            entailment_score=ent,
            neutral_score=neu,
            contradiction_score=con,
        )
