"""GLTR baseline (gpt2-large).

Returns the fraction of tokens that fall in the top-K predicted bucket of the
backbone LM. High top-10 hit rate → AI-like.
"""
from __future__ import annotations

import re

import os

_USE_LM = os.environ.get("USE_DETECTOR_MODELS", "0") == "1"

if _USE_LM:
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        _HAS_TORCH = True
    except Exception:  # pragma: no cover
        torch = None  # type: ignore
        _HAS_TORCH = False
else:
    torch = None  # type: ignore
    _HAS_TORCH = False


BACKBONE = "gpt2-large"


def _fallback(text: str) -> float:
    # Cheap proxy: ratio of common stopwords + bigram repetition
    words = [w.lower() for w in re.findall(r"\b\w+\b", text)]
    if len(words) < 30:
        return 0.5
    common = {
        "the", "and", "of", "to", "in", "a", "is", "it", "that", "this",
        "for", "as", "with", "you", "your", "we", "our", "they",
    }
    common_ratio = sum(1 for w in words if w in common) / len(words)
    bigrams = list(zip(words, words[1:]))
    distinct_bi = len(set(bigrams)) / max(1, len(bigrams))
    score = 0.3 + 0.6 * common_ratio + 0.2 * (1 - distinct_bi)
    return max(0.0, min(1.0, score))


class GLTR:
    name = "gltr"

    def __init__(self) -> None:
        self._loaded = False
        self._model = None
        self._tok = None

    def _load(self) -> bool:
        if self._loaded:
            return self._model is not None
        if not _HAS_TORCH:
            self._loaded = True
            return False
        try:
            self._tok = AutoTokenizer.from_pretrained(BACKBONE)
            self._model = AutoModelForCausalLM.from_pretrained(BACKBONE).eval()
        except Exception:
            self._model = None
        self._loaded = True
        return self._model is not None

    def score(self, text: str) -> float:
        if not self._load():
            return _fallback(text)
        with torch.no_grad():  # type: ignore[union-attr]
            ids = self._tok(text[:3000], return_tensors="pt").input_ids  # type: ignore[union-attr]
            if ids.shape[1] < 5:
                return 0.5
            logits = self._model(ids).logits  # type: ignore[union-attr]
            top10 = torch.topk(logits[:, :-1, :], k=10, dim=-1).indices  # type: ignore[union-attr]
            tgt = ids[:, 1:].unsqueeze(-1)
            hits = (top10 == tgt).any(dim=-1).float().mean().item()
        # >0.7 hit ratio is strongly AI; <0.4 is human-ish
        return float(max(0.0, min(1.0, (hits - 0.35) / 0.45)))
