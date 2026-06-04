"""ContinuityAuditor — flags inconsistencies across chapters."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..base_agent import BaseAgent, extract_json
from storage.db import get_conn


SYSTEM_PROMPT = """You audit continuity for a non-fiction book. You receive
the case-study people bible (recurring characters), the contexts bible
(recurring settings), and the draft text of one chapter. Flag every place the
chapter contradicts the bibles: wrong occupation, wrong age, mis-named setting,
mis-attributed quote, etc.

Output STRICT JSON:
{
  "chapter_id": <int>,
  "flags": [
    {"severity": "critical|major|minor",
     "description": "<what is inconsistent>",
     "suggested_fix": "<concrete fix>"}
  ],
  "summary": "<one-paragraph overall assessment>"
}
"""


class ContinuityAuditor(BaseAgent):
    name = "continuity_auditor"
    model = "claude-opus-4-7"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 8000
    temperature = 0.3

    async def audit(
        self,
        *,
        chapter_id: int,
        chapter_text: str,
        db_path: str | Path,
    ) -> dict[str, Any]:
        with get_conn(db_path) as conn:
            people = [dict(r) for r in conn.execute("SELECT * FROM case_study_people").fetchall()]
            contexts = [dict(r) for r in conn.execute("SELECT * FROM contexts").fetchall()]
        prompt = (
            f"CASE STUDY PEOPLE BIBLE:\n{json.dumps(people, ensure_ascii=False)[:8000]}\n\n"
            f"CONTEXTS BIBLE:\n{json.dumps(contexts, ensure_ascii=False)[:4000]}\n\n"
            f"CHAPTER {chapter_id} DRAFT:\n{chapter_text[:30000]}\n\n"
            "Audit continuity now. Output the JSON."
        )
        text = await self.complete(prompt)
        result = extract_json(text)
        # Persist
        with get_conn(db_path) as conn:
            for flag in result.get("flags", []):
                conn.execute(
                    """INSERT INTO continuity_flags
                    (chapter_id, severity, description, suggested_fix)
                    VALUES (?, ?, ?, ?)""",
                    (
                        chapter_id,
                        flag.get("severity", "minor"),
                        flag.get("description", ""),
                        flag.get("suggested_fix", ""),
                    ),
                )
        return result
