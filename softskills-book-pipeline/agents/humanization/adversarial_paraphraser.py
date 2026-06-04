"""AdversarialParaphraser — sentence-level rewriting against a local detector.

Reference: Cheng et al., NeurIPS 2025.

For each sentence:
1. Generate K paraphrased variants via Claude.
2. Score each with the supplied detector (callable returning a 0..1 AI score).
3. Replace the original with the variant that minimises detector score.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any, Callable, Awaitable

from ..base_agent import BaseAgent


SYSTEM_PROMPT = """You are an adversarial paraphraser. Given a single sentence,
produce K alternative phrasings that preserve meaning but vary structure,
rhythm, word choice, and register. Each variant must be one sentence.

Output: one variant per line, K lines total. No numbering, no quotes, no
commentary.
"""


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\(])")


class AdversarialParaphraser(BaseAgent):
    name = "adversarial_paraphraser"
    model = "claude-sonnet-4-6"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 1024
    temperature = 0.95

    async def variants(self, sentence: str, k: int = 5) -> list[str]:
        prompt = f"Sentence:\n{sentence}\n\nProduce {k} variants. One per line."
        text = await self.complete(prompt, max_tokens=512)
        out = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return out[:k] or [sentence]

    async def humanize(
        self,
        text: str,
        score_fn: Callable[[str], Awaitable[float]] | Callable[[str], float],
        k: int = 5,
        max_concurrency: int = 4,
    ) -> str:
        sentences = [s for s in SENT_SPLIT.split(text.strip()) if s.strip()]
        sem = asyncio.Semaphore(max_concurrency)

        async def best(sent: str) -> str:
            async with sem:
                vs = await self.variants(sent, k=k)
                cands = [sent, *vs]
                scores = []
                for c in cands:
                    s = score_fn(c)
                    if asyncio.iscoroutine(s):
                        s = await s
                    scores.append(s)
                idx = min(range(len(cands)), key=lambda i: scores[i])
                return cands[idx]

        rewritten = await asyncio.gather(*(best(s) for s in sentences))
        return " ".join(rewritten)
