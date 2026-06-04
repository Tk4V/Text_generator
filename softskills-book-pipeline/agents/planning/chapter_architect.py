"""ChapterArchitect — expands each chapter into a section-by-section plan."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..base_agent import BaseAgent, extract_json


SYSTEM_PROMPT = """You are the Chapter Architect for a 500-page non-fiction book
on soft-skills methodology. Your job is to expand a single chapter spec into a
section-by-section JSON plan suitable for downstream writers.

For each chapter you receive: id, title, target_words, key_concepts, and the
required section template (hook, concept_introduction, research_evidence,
methodology, case_study, exercises, common_pitfalls, measurement,
chapter_summary).

Output STRICT JSON with this shape:
{
  "chapter_id": <int>,
  "title": "<string>",
  "sections": [
    {"type": "<section_type>", "target_words": <int>, "content_brief": "<string>"}
  ],
  "case_study_assignments": ["person_id_1", ...],
  "research_facts_needed": ["...", "..."],
  "cross_references": [{"chapter": <int>, "reason": "<string>"}]
}

Constraints:
- Section target_words must roughly sum to the chapter target_words (±10%).
- content_brief is one or two sentences guiding the writer.
- research_facts_needed lists specific verifiable claims to back the chapter.
- Use plain ASCII, no Markdown, no commentary outside the JSON.
"""


class ChapterArchitect(BaseAgent):
    name = "chapter_architect"
    model = "claude-opus-4-7"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 6000
    temperature = 0.4

    async def build_outline(
        self,
        chapter_spec: dict[str, Any],
        chapter_template: dict[str, Any],
        cache_blocks: list[str] | None = None,
    ) -> dict[str, Any]:
        prompt = (
            "CHAPTER SPEC:\n"
            f"{json.dumps(chapter_spec, indent=2)}\n\n"
            "REQUIRED SECTION TEMPLATE:\n"
            f"{json.dumps(chapter_template, indent=2)}\n\n"
            "Produce the JSON plan now."
        )
        response = await self.complete(prompt, cache_blocks=cache_blocks)
        plan = extract_json(response)
        plan.setdefault("chapter_id", chapter_spec["id"])
        plan.setdefault("title", chapter_spec["title"])
        return plan

    @staticmethod
    def save(plan: dict[str, Any], drafts_dir: str | Path) -> Path:
        drafts_dir = Path(drafts_dir)
        drafts_dir.mkdir(parents=True, exist_ok=True)
        out = drafts_dir / f"chapter_{plan['chapter_id']}_outline.json"
        out.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        return out
