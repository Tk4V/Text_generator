"""BurstinessInjector — mechanically vary sentence-length distribution."""
from __future__ import annotations

from typing import Any

from ..base_agent import BaseAgent


SYSTEM_PROMPT = """You rewrite paragraphs to inject sentence-length variance
(burstiness target 0.5-0.7). Break long compound sentences in places; combine
strings of short statements; introduce sentence fragments where natural;
preserve meaning exactly. Plain prose only, no Markdown, no commentary.
"""


class BurstinessInjector(BaseAgent):
    name = "burstiness_injector"
    model = "claude-haiku-4-5-20251001"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 4096
    temperature = 0.7

    async def inject(self, paragraph: str, target_burstiness: float = 0.6) -> str:
        prompt = (
            f"Target burstiness ratio (stdev / mean sentence length): "
            f"~{target_burstiness:.2f}.\n\n"
            f"PARAGRAPH:\n{paragraph}\n\n"
            "Rewrite. Vary sentence lengths. Preserve meaning."
        )
        return await self.complete(prompt)
