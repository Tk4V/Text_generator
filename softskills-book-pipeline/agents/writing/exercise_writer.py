"""ExerciseWriter — designs 3-5 practical exercises per chapter."""
from __future__ import annotations

import json
from typing import Any

from ..base_agent import BaseAgent, extract_json


SYSTEM_PROMPT = """You design practical, doable exercises for a non-fiction
soft-skills book. Each exercise must be specific, actionable, and tied to the
chapter's skill — not vague advice.

Output STRICT JSON: an array of 3-5 exercises. Each exercise has:
- title
- purpose (one sentence — the skill being built)
- time_required (e.g. "10-15 minutes")
- materials_needed (list of strings; empty list is fine)
- instructions (numbered steps as a list of strings)
- expected_outcome (1-2 sentences)
- debrief_questions (3-5 strings)
- difficulty ("starter" | "intermediate" | "advanced")

No commentary outside JSON.
"""


class ExerciseWriter(BaseAgent):
    name = "exercise_writer"
    model = "claude-sonnet-4-6"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 3072
    temperature = 0.7

    async def write_exercises(
        self,
        *,
        chapter_id: int,
        chapter_title: str,
        key_concepts: list[str],
        methodology_summary: str = "",
    ) -> list[dict[str, Any]]:
        prompt = (
            f"Chapter {chapter_id}: {chapter_title}\n"
            f"Key concepts: {', '.join(key_concepts)}\n"
            f"Methodology summary: {methodology_summary or '(see chapter context)'}\n\n"
            "Produce 3-5 exercises now as a JSON array."
        )
        text = await self.complete(prompt)
        exercises = extract_json(text)
        if not isinstance(exercises, list):
            raise ValueError("Expected JSON array of exercises")
        return exercises

    @staticmethod
    def render_as_prose(exercises: list[dict[str, Any]]) -> str:
        """Render exercises as plain prose suitable for inclusion in chapter draft."""
        lines = []
        for i, ex in enumerate(exercises, 1):
            lines.append(f"Exercise {i}: {ex.get('title','')}")
            lines.append("")
            lines.append(f"Purpose. {ex.get('purpose','')}")
            lines.append(f"Time required. {ex.get('time_required','')}")
            mats = ex.get("materials_needed") or []
            if mats:
                lines.append(f"Materials. {', '.join(mats)}.")
            lines.append("")
            lines.append("Instructions:")
            for j, step in enumerate(ex.get("instructions") or [], 1):
                lines.append(f"  {j}. {step}")
            lines.append("")
            lines.append(f"Expected outcome. {ex.get('expected_outcome','')}")
            qs = ex.get("debrief_questions") or []
            if qs:
                lines.append("Debrief questions:")
                for q in qs:
                    lines.append(f"  - {q}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"
