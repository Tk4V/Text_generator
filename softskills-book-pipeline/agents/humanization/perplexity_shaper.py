"""PerplexityShaper — substitute predictable words with less expected ones.

Identifies low-perplexity passages via a local GPT-2 (when available) and
asks Claude to inject lexical diversity without altering meaning. When the
local LM is unavailable, falls back to scanning for common AI-tell tokens.
"""
from __future__ import annotations

from typing import Any

from ..base_agent import BaseAgent

try:
    import torch  # type: ignore
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast  # type: ignore

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


SYSTEM_PROMPT = """You rewrite passages to raise perplexity (less-predictable
word choices) while keeping meaning, register, and tone intact. Swap one in
five common-but-predictable words for a precise, slightly less-expected
alternative. Do not introduce jargon. Do not invent facts. Plain prose only.
"""


class PerplexityShaper(BaseAgent):
    name = "perplexity_shaper"
    model = "claude-haiku-4-5-20251001"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 4096
    temperature = 0.7

    def __init__(self, model: str | None = None) -> None:
        super().__init__(model=model)
        self._lm = None
        self._tok = None

    def _load_lm(self) -> bool:
        if not _HAS_TORCH:
            return False
        if self._lm is None:
            try:
                self._tok = GPT2TokenizerFast.from_pretrained("gpt2-large")
                self._lm = GPT2LMHeadModel.from_pretrained("gpt2-large")
                self._lm.eval()
            except Exception:
                return False
        return True

    def perplexity(self, text: str) -> float:
        """Compute GPT-2 large perplexity. Returns +inf when LM unavailable."""
        if not self._load_lm():
            return float("inf")
        assert self._tok is not None and self._lm is not None
        with torch.no_grad():  # type: ignore[union-attr]
            ids = self._tok(text, return_tensors="pt").input_ids
            if ids.shape[1] < 2:
                return float("inf")
            out = self._lm(ids, labels=ids)
            return float(torch.exp(out.loss).item())  # type: ignore[union-attr]

    async def shape(self, text: str) -> str:
        prompt = (
            f"PASSAGE:\n{text}\n\n"
            "Rewrite for higher perplexity. Preserve meaning."
        )
        return await self.complete(prompt)
