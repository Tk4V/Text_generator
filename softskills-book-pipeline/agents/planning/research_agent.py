"""ResearchAgent — produces one factsheet per chapter, with verifiable citations.

Web tools are optional: when available, the agent calls them; when not, it
returns claims with `verified: false` so a human can confirm later.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..base_agent import BaseAgent, extract_json


SYSTEM_PROMPT = """You are a research assistant for a non-fiction soft-skills
book. For each chapter you are given the title and key_concepts. Produce a
factsheet with 6-10 well-attributed claims to back the chapter.

Each fact entry has:
- claim: one-sentence factual statement that can support the chapter
- citation: author(s), publication or journal, year, and a stable reference
  (DOI, ISBN, or URL) if known
- verified: true ONLY if you are confident the citation is real and findable.
  If you are not sure — verified must be false. Do not fabricate.
- relevance: which chapter concept(s) it supports

Prefer canonical, well-known sources: Goleman, Dweck, Kahneman, Cialdini,
Pennebaker, Brackett, Grant, Cuddy, Heen & Stone, Fisher & Ury, Hofstede,
Hall, Mehrabian, Pinker, Csikszentmihalyi — and primary studies you are
confident exist.

Output STRICT JSON:
{
  "chapter_id": <int>,
  "title": "<string>",
  "facts": [ ... ],
  "unverified_count": <int>,
  "notes_for_writer": "<string>"
}

No commentary outside JSON.
"""


class ResearchAgent(BaseAgent):
    name = "research_agent"
    model = "claude-sonnet-4-6"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 6000
    temperature = 0.3

    async def build_factsheet(
        self,
        chapter_spec: dict[str, Any],
        output_dir: str | Path,
    ) -> dict[str, Any]:
        prompt = (
            f"Chapter spec:\n{json.dumps(chapter_spec, indent=2)}\n\n"
            "Produce the factsheet JSON now."
        )
        text = await self.complete(prompt)
        sheet = extract_json(text)
        sheet["unverified_count"] = sum(
            1 for f in sheet.get("facts", []) if not f.get("verified")
        )
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / f"chapter_{chapter_spec['id']}.json"
        out.write_text(json.dumps(sheet, indent=2, ensure_ascii=False), encoding="utf-8")
        return sheet
