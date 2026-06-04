"""Final assembler — converts chapter Markdown drafts to a clean .txt deliverable.

Conversion rules:
1. Strip all Markdown syntax (#, *, _, backticks, link syntax).
2. Part headings → ALL CAPS, surrounded by blank lines.
3. Chapter headings → "Chapter N: Title" in Title Case, surrounded by blank
   lines.
4. Section breaks → single blank line, no markers.
5. Lists → numbered text or comma-separated prose.
6. Emphasis stripped; preserved as quote marks only if essential.
7. Preserve paragraph structure (double newlines between paragraphs).
8. UTF-8, Unix line endings.
"""
from __future__ import annotations

import re
import json
from pathlib import Path
from typing import Any


# Compiled patterns ----------------------------------------------------------
RE_ATX_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$", re.MULTILINE)
RE_FENCED_CODE = re.compile(r"```[a-zA-Z]*\n.*?```", re.DOTALL)
RE_INLINE_CODE = re.compile(r"`([^`]+)`")
RE_BOLD = re.compile(r"\*\*([^*\n]+)\*\*|__([^_\n]+)__")
RE_ITAL = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)|(?<!_)_([^_\n]+)_(?!_)")
RE_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
RE_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
RE_BLOCKQUOTE = re.compile(r"^\s*>\s?", re.MULTILINE)
RE_HR = re.compile(r"^\s*[-*_]{3,}\s*$", re.MULTILINE)
RE_LIST_BULLET = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
RE_LIST_NUM = re.compile(r"^\s*\d+\.\s+", re.MULTILINE)
RE_MULTI_BLANK = re.compile(r"\n{3,}")
RE_TRAILING_WS = re.compile(r"[ \t]+$", re.MULTILINE)


def strip_markdown(text: str) -> str:
    text = RE_FENCED_CODE.sub(lambda m: m.group(0).strip("`").strip(), text)
    text = RE_IMAGE.sub("", text)
    text = RE_LINK.sub(r"\1", text)
    text = RE_BOLD.sub(lambda m: m.group(1) or m.group(2), text)
    text = RE_ITAL.sub(lambda m: m.group(1) or m.group(2), text)
    text = RE_INLINE_CODE.sub(r"\1", text)
    text = RE_BLOCKQUOTE.sub("", text)
    text = RE_HR.sub("", text)
    # Convert headings to plain lines (orchestrator will add its own headers)
    text = RE_ATX_HEADING.sub(lambda m: m.group(1).strip(), text)
    # Convert bullets to "- " then to comma-prose by paragraph; simplest:
    # keep them as plain sentences prefixed by "- " removed.
    text = RE_LIST_BULLET.sub("", text)
    # Numbered lists: preserve "1. " style
    # (do nothing — already plain numbering)
    text = RE_TRAILING_WS.sub("", text)
    text = RE_MULTI_BLANK.sub("\n\n", text)
    return text.strip()


def title_case(s: str) -> str:
    small = {"a", "an", "the", "and", "or", "but", "for", "nor", "on", "at",
             "to", "from", "by", "of", "in", "with", "as", "is", "vs", "vs."}
    words = s.split()
    out = []
    for i, w in enumerate(words):
        lw = w.lower()
        if 0 < i < len(words) - 1 and lw in small:
            out.append(lw)
        else:
            out.append(w[:1].upper() + w[1:] if w else w)
    return " ".join(out)


class FinalAssembler:
    def __init__(
        self,
        book_outline: dict[str, Any],
        drafts_dir: str | Path,
        out_txt: str | Path,
        out_md: str | Path,
        *,
        sections_only: bool = False,
    ) -> None:
        self.outline = book_outline
        self.drafts_dir = Path(drafts_dir)
        self.out_txt = Path(out_txt)
        self.out_md = Path(out_md)
        # When True, ignore humanized chapter_N.md and assemble from the
        # original per-section drafts. Used for the "clean" deliverable.
        self.sections_only = sections_only

    # ------------------------------------------------------------------
    def _load_chapter_md(self, chapter_id: int) -> str:
        """Concatenate either a single chapter_N.md or section_*.md files."""
        if not self.sections_only:
            single = self.drafts_dir / f"chapter_{chapter_id}.md"
            if single.exists():
                return single.read_text(encoding="utf-8")
        chap_dir = self.drafts_dir / f"chapter_{chapter_id}"
        if not chap_dir.exists():
            return ""
        sections = sorted(chap_dir.glob("section_*.md"))
        return "\n\n".join(p.read_text(encoding="utf-8") for p in sections)

    # ------------------------------------------------------------------
    def assemble(self) -> tuple[Path, Path]:
        book = self.outline.get("book", {})
        parts = self.outline.get("parts", [])
        chapter_specs = {c["id"]: c for c in self.outline.get("chapters", [])}

        part_names = {
            1: "ONE", 2: "TWO", 3: "THREE", 4: "FOUR", 5: "FIVE",
            6: "SIX", 7: "SEVEN", 8: "EIGHT", 9: "NINE", 10: "TEN",
        }

        title = book.get("title", "Book").strip()
        lines_txt: list[str] = [title.upper(), "", ""]
        lines_md: list[str] = [f"# {title}", ""]

        for part in parts:
            pid = part.get("id")
            pname = part.get("name", "").strip()
            label = f"PART {part_names.get(pid, str(pid))}: {pname.upper()}"
            lines_txt.extend(["", label, "", ""])
            lines_md.extend(["", f"## Part {pid}: {pname}", ""])

            for cid in part.get("chapters", []):
                spec = chapter_specs.get(cid, {"title": f"Chapter {cid}"})
                ctitle = title_case(spec.get("title", f"Chapter {cid}").strip())
                head = f"Chapter {cid}: {ctitle}"
                lines_txt.extend(["", head, ""])
                lines_md.extend(["", f"### {head}", ""])

                raw = self._load_chapter_md(cid)
                cleaned = strip_markdown(raw) if raw else "[chapter not generated yet]"
                lines_txt.append(cleaned)
                lines_txt.append("")
                lines_md.append(raw or "[chapter not generated yet]")
                lines_md.append("")

        txt_body = "\n".join(lines_txt).rstrip() + "\n"
        # Normalise: collapse 3+ blank lines down to 2 (preserves the
        # part-heading "double break" that uses two blank lines)
        txt_body = re.sub(r"\n{4,}", "\n\n\n", txt_body)

        self.out_txt.parent.mkdir(parents=True, exist_ok=True)
        self.out_txt.write_text(txt_body, encoding="utf-8", newline="\n")
        self.out_md.parent.mkdir(parents=True, exist_ok=True)
        self.out_md.write_text("\n".join(lines_md), encoding="utf-8")
        return self.out_txt, self.out_md

    # ------------------------------------------------------------------
    def write_report(self, report: dict[str, Any], out_path: str | Path) -> Path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path
