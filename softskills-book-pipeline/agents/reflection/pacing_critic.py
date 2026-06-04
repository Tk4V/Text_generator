"""PacingCritic — information-density check for non-fiction."""
from __future__ import annotations

from typing import Any

from ..base_agent import BaseAgent, extract_json


SYSTEM_PROMPT = """You critique pacing and information density in a non-fiction
soft-skills chapter. Flag:
- Sections that dump theory without breathing space (need example or anecdote)
- Missing examples between concepts
- A concept introduced but never reinforced later in the chapter
- Sections wildly off the target word count
- Long stretches of abstraction with no concrete anchor

Output STRICT JSON:
{
  "pacing_score": <float 0..1, where 1 is ideal>,
  "issues": [
    {"location": "<section name or paragraph hint>",
     "type": "theory_dump|missing_example|unreinforced_concept|length_off|abstract_drift",
     "severity": "critical|major|minor",
     "description": "<sentence>",
     "suggested_fix": "<sentence>"}
  ],
  "summary": "<one paragraph>"
}
"""


class PacingCritic(BaseAgent):
    name = "pacing_critic"
    model = "claude-haiku-4-5-20251001"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 6000
    temperature = 0.3

    async def critique(self, *, chapter_id: int, chapter_text: str, outline: dict[str, Any]) -> dict[str, Any]:
        prompt = (
            f"OUTLINE (with target word counts):\n{outline}\n\n"
            f"CHAPTER {chapter_id} DRAFT:\n{chapter_text[:30000]}\n\n"
            "Critique pacing now. JSON only."
        )
        text = await self.complete(prompt)
        return extract_json(text)
