"""LogicChecker — argumentative coherence audit for a chapter."""
from __future__ import annotations

from typing import Any

from ..base_agent import BaseAgent, extract_json


SYSTEM_PROMPT = """You audit argumentative coherence in a non-fiction
soft-skills chapter. Verify that:
- Claims are supported by cited research or logical reasoning.
- Methodology steps follow logically — no missing prerequisites.
- The case study actually illustrates the chapter's central concept.
- Each exercise develops the targeted skill (not a generic platitude).
- The chapter summary reflects what the chapter taught.

Output STRICT JSON:
{
  "logic_score": <float 0..1>,
  "issues": [
    {"type": "unsupported_claim|missing_prerequisite|case_mismatch|weak_exercise|summary_drift",
     "severity": "critical|major|minor",
     "location": "<section name>",
     "description": "<sentence>",
     "suggested_fix": "<sentence>"}
  ],
  "summary": "<one paragraph>"
}
"""


class LogicChecker(BaseAgent):
    name = "logic_checker"
    model = "claude-sonnet-4-6"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 6000
    temperature = 0.3

    async def check(self, *, chapter_id: int, chapter_text: str, factsheet: dict[str, Any]) -> dict[str, Any]:
        prompt = (
            f"FACTSHEET FOR CHAPTER {chapter_id}:\n{factsheet}\n\n"
            f"CHAPTER {chapter_id} DRAFT:\n{chapter_text[:30000]}\n\n"
            "Check argumentative coherence. JSON only."
        )
        text = await self.complete(prompt)
        return extract_json(text)
