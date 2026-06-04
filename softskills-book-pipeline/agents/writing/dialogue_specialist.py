"""DialogueSpecialist — writes case-study dialogues."""
from __future__ import annotations

import json
from typing import Any

from ..base_agent import BaseAgent


SYSTEM_PROMPT = """You write naturalistic dialogue for case studies in a
non-fiction soft-skills book. Each speaker has a profile (communication style,
speech patterns). Honor those patterns.

Rules:
- Natural English: contractions, interruptions, hesitations, half-finished
  thoughts where realistic.
- No theatrical stage directions; one or two parentheticals is fine.
- Format: SpeakerName: "utterance" — one per line.
- No Markdown, no commentary.
- Length: as requested.
"""


class DialogueSpecialist(BaseAgent):
    name = "dialogue_specialist"
    model = "claude-sonnet-4-6"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 2048
    temperature = 0.85

    async def write_dialogue(
        self,
        *,
        scenario: str,
        speakers: list[dict[str, Any]],
        target_lines: int = 14,
    ) -> str:
        prompt = (
            f"Scenario:\n{scenario}\n\n"
            f"Speakers:\n{json.dumps(speakers, indent=2, ensure_ascii=False)}\n\n"
            f"Write ~{target_lines} lines of dialogue capturing the moment. "
            "Honor each speaker's patterns."
        )
        return await self.complete(prompt)
