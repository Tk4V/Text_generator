"""StyleVoice — generates style profile and forbidden phrase list."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..base_agent import BaseAgent, extract_json


SYSTEM_PROMPT = """You define the prose style for a non-fiction soft-skills book.
Aim for a warm, expert, practical voice — neither academic dryness nor self-help
cheerleading. The voice belongs to a thoughtful practitioner who has done the
work.

Output STRICT JSON with these fields:
{
  "voice_tone": "<one paragraph>",
  "sentence_length_mean": <int 14-22>,
  "sentence_length_stdev": <int 6-12>,
  "vocabulary_register": "<string>",
  "punctuation_patterns": "<string>",
  "paragraph_length_target": "<string>",
  "rhetorical_devices_allowed": ["...", "..."],
  "rhetorical_devices_avoided": ["...", "..."],
  "forbidden_phrases": ["...", ...]   // at least 50 entries
}

forbidden_phrases must include classic AI-tells: "delve into", "it's important
to note", "furthermore", "moreover", "navigating the complexities", "in today's
fast-paced world", "tapestry of", "underscores the importance", "leveraging
synergies", "in the realm of", "ever-evolving landscape", plus 40 more drawn
from your own analysis. No commentary outside the JSON.
"""


class StyleVoice(BaseAgent):
    name = "style_voice"
    model = "claude-opus-4-7"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 8000
    temperature = 0.4

    async def build(
        self,
        output_path: str | Path,
        seed_forbidden_path: str | Path | None = None,
    ) -> dict[str, Any]:
        seed = ""
        if seed_forbidden_path and Path(seed_forbidden_path).exists():
            seed = Path(seed_forbidden_path).read_text(encoding="utf-8")
        prompt = (
            "Produce the style profile JSON now. Include at least 50 forbidden "
            "phrases.\n\nSeed list of AI-typical phrases already known (extend, "
            f"do not contradict):\n{seed}"
        )
        text = await self.complete(prompt)
        profile = extract_json(text)
        # Merge seed phrases
        seed_phrases = [line.strip() for line in seed.splitlines() if line.strip()]
        all_phrases = list({*profile.get("forbidden_phrases", []), *seed_phrases})
        profile["forbidden_phrases"] = sorted(all_phrases)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return profile
