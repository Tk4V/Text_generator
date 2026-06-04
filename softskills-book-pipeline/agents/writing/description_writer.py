"""DescriptionWriter — short scene-setting prose for case studies."""
from __future__ import annotations

from typing import Any

from ..base_agent import BaseAgent


SYSTEM_PROMPT = """You write tight scene-setting passages for case studies in a
non-fiction soft-skills book. One or two paragraphs that ground the reader in
the setting: where we are, who is there, the atmosphere. Use sensory variety
(sound, light, energy of the room) — not only visual. No Markdown.
"""


class DescriptionWriter(BaseAgent):
    name = "description_writer"
    model = "claude-haiku-4-5-20251001"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 768
    temperature = 0.8

    async def describe(self, context: dict[str, Any], moment: str) -> str:
        prompt = (
            f"Setting: {context.get('name','')} — {context.get('description','')}\n"
            f"Recurring details: {context.get('recurring_details','')}\n"
            f"Moment to capture: {moment}\n\n"
            "Write 1-2 paragraphs."
        )
        return await self.complete(prompt)
