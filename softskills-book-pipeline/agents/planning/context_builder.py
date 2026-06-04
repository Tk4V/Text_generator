"""ContextBuilder — recurring settings used in case studies."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..base_agent import BaseAgent, extract_json
from storage.db import get_conn, init_db


SYSTEM_PROMPT = """You design recurring settings/contexts for a non-fiction
soft-skills book. Produce 10-12 contexts (offices, meeting rooms, remote-team
configurations, client environments, family/relationship settings) used as
backdrops in case studies across 30 chapters.

Each context has:
- id (snake_case unique)
- name
- description (3-4 sentences — physical and atmospheric specifics)
- team_dynamics (2-3 sentences on the recurring interpersonal mood)
- recurring_details (concrete sensory or routine details to reuse)
- used_in_chapters (list of chapter ids 1-30)

Output STRICT JSON array only. No commentary.
"""


class ContextBuilder(BaseAgent):
    name = "context_builder"
    model = "claude-haiku-4-5-20251001"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 8000
    temperature = 0.6

    async def build(self, db_path: str | Path, count: int = 11) -> list[dict[str, Any]]:
        prompt = (
            f"Produce a JSON array of exactly {count} contexts. Cover startup, "
            "enterprise, remote, in-person, cross-cultural, and personal "
            "relationship settings. Each context should be reusable in at "
            "least 3 chapters."
        )
        text = await self.complete(prompt)
        contexts = extract_json(text)
        if not isinstance(contexts, list):
            raise ValueError("Expected JSON array of contexts")
        init_db(db_path)
        self._persist(contexts, db_path)
        return contexts

    @staticmethod
    def _persist(contexts: list[dict[str, Any]], db_path: str | Path) -> None:
        with get_conn(db_path) as conn:
            for c in contexts:
                conn.execute(
                    """INSERT OR REPLACE INTO contexts
                    (id, name, description, team_dynamics, recurring_details,
                     used_in_chapters)
                    VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        c["id"],
                        c["name"],
                        c.get("description", ""),
                        c.get("team_dynamics", ""),
                        c.get("recurring_details", ""),
                        json.dumps(c.get("used_in_chapters", [])),
                    ),
                )

    @staticmethod
    def get_contexts_for_chapter(db_path: str | Path, chapter_id: int) -> list[dict[str, Any]]:
        with get_conn(db_path) as conn:
            rows = conn.execute("SELECT * FROM contexts").fetchall()
        out = []
        for row in rows:
            chapters = json.loads(row["used_in_chapters"] or "[]")
            if chapter_id in chapters:
                out.append(dict(row))
        return out
