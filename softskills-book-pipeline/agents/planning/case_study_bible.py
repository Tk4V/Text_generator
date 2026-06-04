"""CaseStudyBible — creates 15-20 recurring example people."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from ..base_agent import BaseAgent, extract_json
from storage.db import get_conn, init_db


SYSTEM_PROMPT = """You design recurring case-study people for a non-fiction
soft-skills book. Generate 15-20 people that will appear across 30 chapters as
example characters in case studies and dialogues.

Each person needs to feel real: a specific occupation, age, personality, a
distinctive communication style, a recurring challenge they grow through, and
concrete speech patterns (sentence rhythm, filler words, signature phrases).

Spread them across industries, ages, seniorities, and cultural backgrounds to
support the book's range (workplace, leadership, cross-cultural, personal).

Output STRICT JSON: an array of objects with keys:
- id (snake_case unique, e.g. "maria_team_lead")
- name
- age (int)
- occupation
- personality_description (2-3 sentences)
- communication_style (1-2 sentences)
- recurring_challenge (1-2 sentences)
- speech_patterns (1-2 sentences with concrete tics)
- appears_in_chapters (list of chapter ids 1-30, spanning the book)

Only output the JSON array. No commentary.
"""


VOICE_PROMPT = """Generate 5-10 sample sentences spoken by this person, in their
authentic voice. Plain text, one sentence per line. No commentary."""


class CaseStudyBible(BaseAgent):
    name = "case_study_bible"
    model = "claude-sonnet-4-6"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 16000
    temperature = 0.7

    async def build(self, db_path: str | Path, count: int = 16) -> list[dict[str, Any]]:
        prompt = (
            f"Produce a JSON array of exactly {count} people for the book "
            "'Developing Soft Skills: A Practical Methodology for Better "
            "Communication'. Distribute their appears_in_chapters so each "
            "chapter 1-30 is covered by at least 2-3 people."
        )
        text = await self.complete(prompt)
        people = extract_json(text)
        if not isinstance(people, list):
            raise ValueError("Expected JSON array of people")
        init_db(db_path)
        self._persist(people, db_path)
        return people

    @staticmethod
    def _persist(people: list[dict[str, Any]], db_path: str | Path) -> None:
        with get_conn(db_path) as conn:
            for p in people:
                conn.execute(
                    """INSERT OR REPLACE INTO case_study_people
                    (id, name, age, occupation, personality_description,
                     communication_style, recurring_challenge, speech_patterns,
                     appears_in_chapters)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        p["id"],
                        p["name"],
                        int(p.get("age") or 0),
                        p.get("occupation", ""),
                        p.get("personality_description", ""),
                        p.get("communication_style", ""),
                        p.get("recurring_challenge", ""),
                        p.get("speech_patterns", ""),
                        json.dumps(p.get("appears_in_chapters", [])),
                    ),
                )

    @staticmethod
    def get_people_for_chapter(db_path: str | Path, chapter_id: int) -> list[dict[str, Any]]:
        with get_conn(db_path) as conn:
            rows = conn.execute("SELECT * FROM case_study_people").fetchall()
        out = []
        for row in rows:
            chapters = json.loads(row["appears_in_chapters"] or "[]")
            if chapter_id in chapters:
                out.append(dict(row))
        return out

    async def get_person_voice(self, person: dict[str, Any]) -> list[str]:
        prompt = (
            f"Person profile:\n{json.dumps(person, indent=2, ensure_ascii=False)}\n\n"
            + VOICE_PROMPT
        )
        text = await self.complete(prompt, max_tokens=512, temperature=0.8)
        return [line.strip("- ").strip() for line in text.splitlines() if line.strip()]
