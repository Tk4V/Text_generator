"""StyleAuditor — statistical and pattern analysis on chapter prose."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ..base_agent import BaseAgent, extract_json


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\(])")
WORD = re.compile(r"\b\w+\b")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text.strip()) if s.strip()]


def _words(text: str) -> list[str]:
    return WORD.findall(text)


def burstiness(text: str) -> float:
    """Burstiness = stdev(sent_len) / mean(sent_len). Human ~0.5-0.7."""
    sents = _sentences(text)
    lengths = [len(_words(s)) for s in sents if s]
    if len(lengths) < 5:
        return 0.0
    mean = sum(lengths) / len(lengths)
    if mean <= 0:
        return 0.0
    var = sum((x - mean) ** 2 for x in lengths) / len(lengths)
    return math.sqrt(var) / mean


def sentence_stats(text: str) -> dict[str, float]:
    sents = _sentences(text)
    lengths = [len(_words(s)) for s in sents]
    if not lengths:
        return {"count": 0, "mean": 0.0, "stdev": 0.0, "burstiness": 0.0}
    mean = sum(lengths) / len(lengths)
    var = sum((x - mean) ** 2 for x in lengths) / max(1, len(lengths))
    stdev = math.sqrt(var)
    return {
        "count": len(lengths),
        "mean": mean,
        "stdev": stdev,
        "burstiness": stdev / mean if mean else 0.0,
    }


def ngram_overlap(text: str, used_ngrams: dict[str, int], n: int = 4) -> tuple[float, list[str]]:
    words = [w.lower() for w in _words(text)]
    if len(words) < n:
        return 0.0, []
    grams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0.0, []
    overlap = [g for g in grams if used_ngrams.get(g, 0) > 0]
    return len(overlap) / len(grams), overlap[:20]


def forbidden_hits(text: str, phrases: list[str]) -> list[str]:
    low = text.lower()
    return [p for p in phrases if p.lower() in low]


def detect_ai_structures(text: str) -> dict[str, int]:
    """Crude heuristics for AI-typical structures."""
    low = text.lower()
    tricolons = len(re.findall(r"\b\w+,\s+\w+,\s+and\s+\w+\b", low))
    not_x_but_y = len(re.findall(r"\bnot\s+\w+[,;]?\s+but\s+\w+", low))
    parallel_open = len(re.findall(r"(?m)^(?:we|you|the)\s+\w+\s+", low))
    return {
        "tricolons": tricolons,
        "not_x_but_y": not_x_but_y,
        "parallel_opens": parallel_open,
    }


SYSTEM_PROMPT = """You audit prose style for a non-fiction soft-skills book.
You receive statistical metrics and the chapter draft. Identify the worst 5-15
passages requiring rewrite, naming a concrete reason and a suggested fix.

Output STRICT JSON:
{
  "overall_assessment": "<one paragraph>",
  "flagged_passages": [
    {"snippet": "<short quote>",
     "reason": "<string>",
     "suggested_fix": "<string>"}
  ],
  "phrases_to_add_to_forbidden": ["...", ...]
}
"""


class StyleAuditor(BaseAgent):
    name = "style_auditor"
    model = "claude-sonnet-4-6"
    system_prompt = SYSTEM_PROMPT
    max_tokens = 8000
    temperature = 0.3

    async def audit(
        self,
        *,
        chapter_id: int,
        chapter_text: str,
        style_profile: dict[str, Any],
        used_ngrams: dict[str, int],
        forbidden_phrases: list[str],
        used_ngrams_path: str | Path | None = None,
    ) -> dict[str, Any]:
        stats = sentence_stats(chapter_text)
        burst = stats["burstiness"]
        overlap, overlapping = ngram_overlap(chapter_text, used_ngrams)
        ai_structs = detect_ai_structures(chapter_text)
        hits = forbidden_hits(chapter_text, forbidden_phrases)

        prompt = (
            f"STATS:\n{json.dumps(stats, indent=2)}\n"
            f"Burstiness target 0.5-0.7. Observed: {burst:.3f}\n"
            f"AI-structure heuristics: {ai_structs}\n"
            f"4-gram overlap with prior chapters: {overlap:.3f}\n"
            f"Sample overlapping n-grams: {overlapping[:10]}\n"
            f"Forbidden phrases used: {hits}\n\n"
            f"Style target: mean {style_profile.get('sentence_length_mean','?')}, "
            f"stdev {style_profile.get('sentence_length_stdev','?')}\n\n"
            f"CHAPTER {chapter_id} DRAFT (truncated):\n{chapter_text[:25000]}\n\n"
            "Audit now. JSON only."
        )
        text = await self.complete(prompt)
        result = extract_json(text)
        # Merge in our computed metrics
        result["metrics"] = {
            **stats,
            "ngram_overlap_4": overlap,
            "ai_structures": ai_structs,
            "forbidden_hits": hits,
        }
        # Update used_ngrams index
        words = [w.lower() for w in _words(chapter_text)]
        for i in range(len(words) - 4 + 1):
            g = " ".join(words[i : i + 4])
            used_ngrams[g] = used_ngrams.get(g, 0) + 1
        if used_ngrams_path:
            Path(used_ngrams_path).parent.mkdir(parents=True, exist_ok=True)
            Path(used_ngrams_path).write_text(
                json.dumps(used_ngrams, ensure_ascii=False), encoding="utf-8"
            )
        return result
