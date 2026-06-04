"""Local Binoculars-style detector (falcon-7b observer + falcon-7b-instruct scorer).

Heavyweight. Models load lazily and only when a GPU/large RAM is available.
When the backbone weights are missing, falls back to a deterministic
statistical proxy so the pipeline never crashes.
"""
from __future__ import annotations

import math
import re
from typing import Any

import os

# Heavy LM models are opt-in only. Without USE_DETECTOR_MODELS=1, fall back to
# the statistical proxy — orders of magnitude faster and adequate for the
# humanization feedback signal.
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


OBSERVER_NAME = "tiiuae/falcon-7b"
SCORER_NAME = "tiiuae/falcon-7b-instruct"


def _stats_fallback(text: str) -> float:
    """Cheap proxy: lower burstiness and higher repetition → higher AI score."""
    words = re.findall(r"\b\w+\b", text.lower())
    if len(words) < 30:
        return 0.5
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    sents = [s for s in sents if s.strip()]
    lengths = [len(re.findall(r"\b\w+\b", s)) for s in sents] or [1]
    mean = sum(lengths) / len(lengths)
    var = sum((x - mean) ** 2 for x in lengths) / len(lengths)
    stdev = math.sqrt(var)
    burst = stdev / mean if mean else 0.0
    # repetition: distinct token ratio
    distinct = len(set(words)) / len(words)
    # Pseudo-score: low burstiness OR low distinctness → AI-ish
    burst_pen = max(0.0, 0.6 - burst) / 0.6
    rep_pen = max(0.0, 0.55 - distinct) / 0.55
    return min(1.0, 0.35 * burst_pen + 0.35 * rep_pen + 0.15)


class Binoculars:
    name = "binoculars"

    def __init__(self) -> None:
        self._loaded = False
        self._observer = None
        self._scorer = None
        self._tok = None

    def _load(self) -> bool:
        if self._loaded:
            return self._observer is not None
        if not _HAS_TORCH:
            self._loaded = True
            return False
        try:
            self._tok = AutoTokenizer.from_pretrained(OBSERVER_NAME)
            self._observer = AutoModelForCausalLM.from_pretrained(
                OBSERVER_NAME, torch_dtype=torch.float16
            ).eval()
            self._scorer = AutoModelForCausalLM.from_pretrained(
                SCORER_NAME, torch_dtype=torch.float16
            ).eval()
        except Exception:
            self._observer = None
            self._scorer = None
        self._loaded = True
        return self._observer is not None

    def score(self, text: str) -> float:
        if not self._load():
            return _stats_fallback(text)
        # Real Binoculars: ratio of observer xent over scorer xent
        with torch.no_grad():  # type: ignore[union-attr]
            ids = self._tok(text[:4000], return_tensors="pt").input_ids  # type: ignore[union-attr]
            if ids.shape[1] < 2:
                return 0.5
            obs_loss = float(self._observer(ids, labels=ids).loss.item())  # type: ignore[union-attr]
            sc_loss = float(self._scorer(ids, labels=ids).loss.item())  # type: ignore[union-attr]
        if sc_loss <= 0:
            return 0.5
        ratio = obs_loss / sc_loss
        # Binoculars threshold ~0.9–1.0 for AI; squash into [0,1]
        return float(max(0.0, min(1.0, 1.0 - (ratio - 0.85) * 5.0)))
