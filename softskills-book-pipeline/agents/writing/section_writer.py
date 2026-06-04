"""SectionWriter — main prose generator. Multiple instances run in parallel."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..base_agent import BaseAgent


SYSTEM_PROMPT = """You are a section writer for a non-fiction soft-skills book.
You write clean, warm, expert prose. You do NOT use Markdown syntax inside the
body — just plain paragraphs separated by blank lines.

Hard rules:
- Never use any of the forbidden phrases supplied.
- Match the voice tone, sentence-length distribution, and vocabulary register
  given to you.
- Use concrete examples, named people from the case-study bible, and the
  research facts supplied. Do not invent citations.
- No section headings inside the prose. The orchestrator will add them.
- Avoid AI-typical structures: tricolons in series, "not X, but Y" overuse,
  parallel-construction abuse, opening with "In today's world...".
- Use contractions, occasional sentence fragments for rhythm, vary cadence.
- Vary sentence length aggressively. Some short. Some long, with an
  embedded clause that wanders before it resolves.
"""


PROMPT_TEMPLATE = """You are writing Section {section_idx} of Chapter {chapter_id}: {section_type}.

CONTEXT YOU MUST RESPECT:
- Chapter title: {chapter_title}
- Previous chapters summary: {prev_summary}
- This section's role in chapter: {section_purpose}
- Key concepts to cover: {key_concepts}
- Connections to other chapters: {cross_references}

CASE STUDY PEOPLE TO USE:
{person_voice_samples}

CONTEXT / SETTING:
{context_details}

RESEARCH FACTS (do not fabricate beyond these):
{research_facts}

STYLE CONSTRAINTS:
- Tone: {voice_tone}
- Sentence length mean ~ {len_mean}, stdev ~ {len_stdev}
- DO NOT USE: {forbidden_phrases}
- Recently overused, avoid for this section: {top_overused}

LENGTH: {target_word_count} words (±10%).

Write the section now. Plain prose only, no section headers, no Markdown.
"""


class SectionWriter(BaseAgent):
    name = "section_writer"
    model = "claude-sonnet-4-6"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 4096
    temperature = 0.85

    async def write_section(
        self,
        *,
        chapter_id: int,
        chapter_title: str,
        section_idx: int,
        section: dict[str, Any],
        prev_summary: str,
        case_people: list[dict[str, Any]],
        contexts: list[dict[str, Any]],
        research_facts: list[dict[str, Any]],
        style_profile: dict[str, Any],
        forbidden_phrases: list[str],
        top_overused: list[str],
        cross_references: list[dict[str, Any]] | None = None,
        cache_blocks: list[str] | None = None,
    ) -> str:
        person_samples = "\n".join(
            f"- {p['name']} ({p.get('occupation','')}): {p.get('communication_style','')} "
            f"// speech: {p.get('speech_patterns','')}"
            for p in case_people
        ) or "(none assigned)"
        context_text = "\n".join(
            f"- {c['name']}: {c.get('description','')}" for c in contexts
        ) or "(none assigned)"
        facts_text = "\n".join(
            f"- {f.get('claim','')}  [{f.get('citation','')}]"
            f"{' (UNVERIFIED)' if not f.get('verified') else ''}"
            for f in research_facts
        ) or "(no facts supplied)"

        prompt = PROMPT_TEMPLATE.format(
            section_idx=section_idx,
            chapter_id=chapter_id,
            section_type=section.get("type", "section"),
            chapter_title=chapter_title,
            prev_summary=prev_summary or "(no prior chapters)",
            section_purpose=section.get("content_brief", ""),
            key_concepts=", ".join(section.get("key_concepts", []))
            or "(see chapter outline)",
            cross_references=json.dumps(cross_references or [], ensure_ascii=False),
            person_voice_samples=person_samples,
            context_details=context_text,
            research_facts=facts_text,
            voice_tone=style_profile.get("voice_tone", "warm expert practical"),
            len_mean=style_profile.get("sentence_length_mean", 17),
            len_stdev=style_profile.get("sentence_length_stdev", 9),
            forbidden_phrases=", ".join(forbidden_phrases[:60]),
            top_overused=", ".join(top_overused[:20]) if top_overused else "(none)",
            target_word_count=section.get("target_words", 600),
        )
        return await self.complete(prompt, cache_blocks=cache_blocks, max_tokens=6144)

    @staticmethod
    def save_section(
        text: str,
        drafts_dir: str | Path,
        chapter_id: int,
        section_idx: int,
        section_type: str,
    ) -> Path:
        chapter_dir = Path(drafts_dir) / f"chapter_{chapter_id}"
        chapter_dir.mkdir(parents=True, exist_ok=True)
        out = chapter_dir / f"section_{section_idx:02d}_{section_type}.md"
        out.write_text(text.strip() + "\n", encoding="utf-8")
        return out
