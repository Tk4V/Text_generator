"""StylometricMimic — tone-shift text toward a target author profile.

Optional. Only applied when `style_anchors/<author>.json` exists.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..base_agent import BaseAgent


SYSTEM_PROMPT = """You rewrite passages to mimic a target author's stylometric
profile while preserving meaning, facts, and structure. The target profile
gives you sentence-length tendencies, lexical favorites, rhetorical habits,
and overall tonal cues.

Hard rules:
- Do not invent facts. Do not add claims absent from the source.
- Match cadence and register, not surface vocabulary alone.
- Output the rewritten passage only. No commentary.
"""


class StylometricMimic(BaseAgent):
    name = "stylometric_mimic"
    model = "claude-opus-4-7"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 4096
    temperature = 0.7

    async def mimic(self, text: str, anchor_profile: dict[str, Any]) -> str:
        prompt = (
            f"TARGET AUTHOR PROFILE:\n{json.dumps(anchor_profile, ensure_ascii=False)}\n\n"
            f"PASSAGE:\n{text}\n\n"
            "Rewrite the passage in this author's voice. Preserve facts."
        )
        return await self.complete(prompt)

    @staticmethod
    def load_anchor(path: str | Path) -> dict[str, Any] | None:
        p = Path(path)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))
