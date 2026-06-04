"""Fast-DetectGPT (gpt-neo-2.7b backbone).

Approximates Bao et al. 2024: conditional probability curvature with a
sampling-free shortcut. Falls back to a heuristic when weights are unavailable.
"""
from __future__ import annotations

import math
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


BACKBONE = "EleutherAI/gpt-neo-2.7B"


def _fallback(text: str) -> float:
    """Cheap proxy: average word length plus AI-cliche density."""
    words = re.findall(r"\b\w+\b", text)
    if len(words) < 30:
        return 0.5
    avg_len = sum(len(w) for w in words) / len(words)
    # AI prose tends to use a higher density of nominalisations / abstract
    # nouns. Use a crude proxy: words ending in -tion, -ity, -ment, -ness.
    abstract = sum(
        1
        for w in words
        if w.lower().endswith(("tion", "ity", "ment", "ness"))
    )
    abstract_ratio = abstract / len(words)
    score = 0.4 + 0.4 * min(1.0, abstract_ratio / 0.08) + 0.05 * (avg_len - 4.5)
    return max(0.0, min(1.0, score))


class FastDetectGPT:
    name = "fast_detectgpt"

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
            self._model = AutoModelForCausalLM.from_pretrained(
                BACKBONE, torch_dtype=torch.float16
            ).eval()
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
            log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)  # type: ignore[union-attr]
            tgt = ids[:, 1:]
            tok_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            mu = float(tok_lp.mean().item())
            sigma = float(tok_lp.std().item()) or 1e-6
            # Curvature proxy
            curvature = (mu - (-3.5)) / sigma
        # Map curvature → probability via sigmoid
        return float(1.0 / (1.0 + math.exp(-1.5 * curvature)))
