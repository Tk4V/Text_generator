"""EditorInChief — master coordinator for the book-generation pipeline.

State machine: PLANNING -> DRAFTING -> REFLECTION -> HUMANIZATION ->
DETECTOR_LOOP -> ASSEMBLY -> DONE.

Each stage is idempotent: if its outputs exist on disk, it is skipped. So a
crashed run resumes from the next missing artifact.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import yaml

from agents.planning.chapter_architect import ChapterArchitect
from agents.planning.case_study_bible import CaseStudyBible
from agents.planning.context_builder import ContextBuilder
from agents.planning.style_voice import StyleVoice
from agents.planning.research_agent import ResearchAgent
from agents.writing.section_writer import SectionWriter
from agents.writing.exercise_writer import ExerciseWriter
from agents.reflection.continuity_auditor import ContinuityAuditor
from agents.reflection.pacing_critic import PacingCritic
from agents.reflection.style_auditor import StyleAuditor
from agents.reflection.logic_checker import LogicChecker
from agents.humanization.adversarial_paraphraser import AdversarialParaphraser
from agents.humanization.burstiness_injector import BurstinessInjector
from agents.humanization.perplexity_shaper import PerplexityShaper
from agents.humanization.stylometric_mimic import StylometricMimic
from detectors import run_all_detectors, Binoculars
from storage.db import init_db

from .pipeline_state import (
    ChapterStatus,
    PipelineState,
    PipelineStateStore,
    Stage,
)
from .final_assembler import FinalAssembler
from .cost_tracker import CostTracker, BudgetExceededError


class EditorInChief:
    def __init__(
        self,
        config_path: str | Path = "config.yaml",
        *,
        chapters_override: int | None = None,
        words_per_chapter_override: int | None = None,
        total_words_override: int | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        outline_path = Path(self.config["project"]["outline_file"])
        self.outline = yaml.safe_load(outline_path.read_text(encoding="utf-8"))
        self._apply_size_overrides(
            chapters_override=chapters_override,
            words_per_chapter_override=words_per_chapter_override,
            total_words_override=total_words_override,
        )
        self.paths = self.config.get("paths", {})

        self.drafts_dir = Path(self.paths.get("drafts_dir", "output/drafts"))
        self.factsheets_dir = Path(self.paths.get("factsheets_dir", "storage/factsheets"))
        self.style_anchors_dir = Path(self.paths.get("style_anchors_dir", "storage/style_anchors"))
        self.db_path = Path(self.paths.get("db_path", "storage/continuity.db"))
        self.logs_dir = Path(self.paths.get("logs_dir", "logs"))
        self.final_txt = Path(self.paths.get("final_txt", "output/final.txt"))
        self.final_md = Path(self.paths.get("final_md", "output/final_with_metadata.md"))
        self.report_json = Path(self.paths.get("report_json", "output/report.json"))
        self.state_path = Path(self.paths.get("state_file", "output/pipeline_state.json"))
        self.forbidden_path = Path(self.paths.get("forbidden_phrases", "forbidden_phrases.txt"))
        self.used_ngrams_path = Path(self.paths.get("used_ngrams", "storage/used_ngrams.json"))
        self.style_profile_path = self.style_anchors_dir / "style_profile.json"

        for p in [self.drafts_dir, self.factsheets_dir, self.style_anchors_dir,
                  self.logs_dir, self.final_txt.parent]:
            p.mkdir(parents=True, exist_ok=True)

        init_db(self.db_path)

        self.store = PipelineStateStore(self.state_path)
        self.state = self.store.load()

        models = self.config.get("models", {})
        self.chapter_architect = ChapterArchitect(model=models.get("chapter_architect"))
        self.case_study_bible = CaseStudyBible(model=models.get("case_study_bible"))
        self.context_builder = ContextBuilder(model=models.get("context_builder"))
        self.style_voice = StyleVoice(model=models.get("style_voice"))
        self.research_agent = ResearchAgent(model=models.get("research_agent"))
        self.section_writer = SectionWriter(model=models.get("section_writer"))
        self.exercise_writer = ExerciseWriter(model=models.get("exercise_writer"))
        self.continuity_auditor = ContinuityAuditor(model=models.get("continuity_auditor"))
        self.pacing_critic = PacingCritic(model=models.get("pacing_critic"))
        self.style_auditor = StyleAuditor(model=models.get("style_auditor"))
        self.logic_checker = LogicChecker(model=models.get("logic_checker"))
        self.paraphraser = AdversarialParaphraser(model=models.get("adversarial_paraphraser"))
        self.burst = BurstinessInjector(model=models.get("burstiness_injector"))
        self.perplexity = PerplexityShaper(model=models.get("perplexity_shaper"))
        self.mimic = StylometricMimic(model=models.get("stylometric_mimic"))

        self.parallelism = int(self.config["generation"].get("parallelism", 4))
        self.detector_threshold = float(self.config["generation"].get("detector_threshold", 0.30))
        self.max_rewrites = int(self.config["generation"].get("max_rewrites_per_chapter", 1))
        self.reflection_passes = int(self.config["generation"].get("reflection_passes", 1))
        self.paraphraser_k_humanize = int(
            self.config["generation"].get("paraphraser_k_humanize", 3)
        )
        self.paraphraser_k_detector = int(
            self.config["generation"].get("paraphraser_k_detector", 4)
        )
        self.enable_perplexity = bool(
            self.config["generation"].get("enable_perplexity_shaper", False)
        )
        self.paragraph_concurrency = int(
            self.config["generation"].get("paragraph_concurrency", 4)
        )
        self.chapter_concurrency = int(
            self.config["generation"].get("chapter_concurrency", 1)
        )

        budget_cfg = self.config.get("budget", {}) or {}
        budget_usd = float(budget_cfg.get("total_usd", 160.0))
        cost_path = Path(budget_cfg.get("state_file", "output/cost.json"))
        self.cost_tracker = CostTracker.init(budget_usd, cost_path)
        print(
            f"[budget] cap=${budget_usd:.2f}; "
            f"already spent=${self.cost_tracker.total.cost_usd:.4f} "
            f"({self.cost_tracker.total.calls} prior calls)"
        )

    # =====================================================================
    # Size overrides
    # =====================================================================
    def _apply_size_overrides(
        self,
        *,
        chapters_override: int | None,
        words_per_chapter_override: int | None,
        total_words_override: int | None,
    ) -> None:
        chapters = self.outline.get("chapters", []) or []

        if chapters_override is not None:
            if chapters_override <= 0:
                raise ValueError("--chapters must be a positive integer")
            if chapters_override <= len(chapters):
                chapters = chapters[:chapters_override]
            else:
                template_titles = [
                    "Extended Practice", "Advanced Application", "Field Notes",
                    "Case Reflections", "Edge Cases", "Synthesis",
                    "Deeper Dive", "Lived Examples", "Workshops",
                ]
                base_words = chapters[-1]["target_words"] if chapters else 5000
                for i in range(len(chapters) + 1, chapters_override + 1):
                    chapters.append({
                        "id": i,
                        "title": f"{template_titles[(i - 1) % len(template_titles)]} (Part {i})",
                        "target_words": base_words,
                        "key_concepts": ["application", "practice", "reflection"],
                    })
            self.outline["chapters"] = chapters
            self.outline.setdefault("parts", [])
            self.outline["parts"] = [{
                "id": 1,
                "name": "All Chapters",
                "chapters": [c["id"] for c in chapters],
            }]
            self.config.setdefault("project", {})["target_chapters"] = chapters_override

        if words_per_chapter_override is not None:
            if words_per_chapter_override <= 0:
                raise ValueError("--words-per-chapter must be a positive integer")
            for c in chapters:
                c["target_words"] = words_per_chapter_override
            self.config.setdefault("project", {})["target_word_count"] = (
                words_per_chapter_override * len(chapters)
            )

        if total_words_override is not None:
            if total_words_override <= 0:
                raise ValueError("--total-words must be a positive integer")
            self.config.setdefault("project", {})["target_word_count"] = total_words_override
            if words_per_chapter_override is None and chapters:
                per = max(1, total_words_override // len(chapters))
                for c in chapters:
                    c["target_words"] = per

        self.outline["chapters"] = chapters
        if "book" in self.outline:
            total = sum(c.get("target_words", 0) for c in chapters)
            self.outline["book"]["target_word_count"] = total or self.outline["book"].get(
                "target_word_count", 0
            )

    # =====================================================================
    # Helpers
    # =====================================================================
    def _chapter_specs(self) -> list[dict[str, Any]]:
        return self.outline.get("chapters", [])

    def _chapter_template(self) -> dict[str, Any]:
        return self.outline.get("chapter_template", {})

    def _ensure_chapter_status(self, cid: int, title: str) -> ChapterStatus:
        if cid not in self.state.chapters:
            self.state.chapters[cid] = ChapterStatus(chapter_id=cid, title=title)
        return self.state.chapters[cid]

    def _persist(self) -> None:
        self.store.save(self.state)

    def _forbidden_phrases(self) -> list[str]:
        if not self.forbidden_path.exists():
            return []
        return [
            ln.strip()
            for ln in self.forbidden_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        ]

    def _style_profile(self) -> dict[str, Any]:
        if self.style_profile_path.exists():
            return json.loads(self.style_profile_path.read_text(encoding="utf-8"))
        return {
            "voice_tone": "warm, expert, practical",
            "sentence_length_mean": 17,
            "sentence_length_stdev": 9,
            "forbidden_phrases": self._forbidden_phrases(),
        }

    def _load_used_ngrams(self) -> dict[str, int]:
        if self.used_ngrams_path.exists():
            try:
                return json.loads(self.used_ngrams_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    # =====================================================================
    # Stage 1 — Planning
    # =====================================================================
    async def run_planning(self) -> None:
        print("[planning] start")
        # Style voice
        if not self.style_profile_path.exists():
            print("[planning] building style profile")
            await self.style_voice.build(self.style_profile_path, self.forbidden_path)
            self.state.style_profile_built = True
            self._persist()

        # Case study bible
        if not self.state.case_study_bible_built:
            print("[planning] building case-study bible")
            await self.case_study_bible.build(self.db_path)
            self.state.case_study_bible_built = True
            self._persist()

        # Contexts
        if not self.state.context_bible_built:
            print("[planning] building contexts bible")
            await self.context_builder.build(self.db_path)
            self.state.context_bible_built = True
            self._persist()

        # Chapter outlines + factsheets in parallel
        specs = self._chapter_specs()
        template = self._chapter_template()
        sem = asyncio.Semaphore(self.parallelism)

        async def plan_chapter(spec: dict[str, Any]) -> None:
            cid = spec["id"]
            status = self._ensure_chapter_status(cid, spec["title"])
            outline_path = self.drafts_dir / f"chapter_{cid}_outline.json"
            factsheet_path = self.factsheets_dir / f"chapter_{cid}.json"
            async with sem:
                if not outline_path.exists():
                    plan = await self.chapter_architect.build_outline(spec, template)
                    self.chapter_architect.save(plan, self.drafts_dir)
                if not factsheet_path.exists():
                    await self.research_agent.build_factsheet(spec, self.factsheets_dir)
                status.outlined = True

        await asyncio.gather(*(plan_chapter(s) for s in specs))
        self.state.research_completed = True
        self.state.stage = Stage.DRAFTING
        self._persist()
        print("[planning] done")

    # =====================================================================
    # Stage 2 — Drafting
    # =====================================================================
    async def _draft_chapter(self, spec: dict[str, Any], prev_summary: str) -> None:
        cid = spec["id"]
        chap_dir = self.drafts_dir / f"chapter_{cid}"
        chap_dir.mkdir(parents=True, exist_ok=True)
        outline_path = self.drafts_dir / f"chapter_{cid}_outline.json"
        plan = json.loads(outline_path.read_text(encoding="utf-8"))
        factsheet_path = self.factsheets_dir / f"chapter_{cid}.json"
        factsheet = json.loads(factsheet_path.read_text(encoding="utf-8")) if factsheet_path.exists() else {}

        case_people = CaseStudyBible.get_people_for_chapter(self.db_path, cid)
        contexts = ContextBuilder.get_contexts_for_chapter(self.db_path, cid)
        style_profile = self._style_profile()
        forbidden = self._forbidden_phrases()
        facts = factsheet.get("facts", [])

        # Cache outline + style + bibles
        cache_blocks = [
            json.dumps({"style": style_profile, "people": case_people, "contexts": contexts},
                       ensure_ascii=False)[:50000],
        ]

        sections = plan.get("sections", [])
        section_writes: list[tuple[int, dict[str, Any]]] = []
        for i, sec in enumerate(sections, 1):
            existing = list(chap_dir.glob(f"section_{i:02d}_*.md"))
            if existing:
                continue
            section_writes.append((i, sec))

        if not section_writes:
            print(f"[draft] chapter {cid}: already complete")
            return

        sem = asyncio.Semaphore(self.parallelism)

        async def write_one(idx: int, sec: dict[str, Any]) -> None:
            async with sem:
                if sec.get("type") == "exercises":
                    exercises = await self.exercise_writer.write_exercises(
                        chapter_id=cid,
                        chapter_title=spec["title"],
                        key_concepts=spec.get("key_concepts", []),
                        methodology_summary="",
                    )
                    text = self.exercise_writer.render_as_prose(exercises)
                else:
                    text = await self.section_writer.write_section(
                        chapter_id=cid,
                        chapter_title=spec["title"],
                        section_idx=idx,
                        section=sec,
                        prev_summary=prev_summary,
                        case_people=case_people,
                        contexts=contexts,
                        research_facts=facts,
                        style_profile=style_profile,
                        forbidden_phrases=forbidden,
                        top_overused=[],
                        cross_references=plan.get("cross_references", []),
                        cache_blocks=cache_blocks,
                    )
                self.section_writer.save_section(
                    text, self.drafts_dir, cid, idx, sec.get("type", "section")
                )

        await asyncio.gather(*(write_one(i, s) for i, s in section_writes))
        status = self._ensure_chapter_status(cid, spec["title"])
        status.drafted = True
        self._persist()
        print(f"[draft] chapter {cid}: drafted")

    async def run_drafting(self) -> None:
        print("[draft] start")
        prev_summary = ""
        for spec in self._chapter_specs():
            await self._draft_chapter(spec, prev_summary)
            # Update running summary (very compact)
            prev_summary = f"Through chapter {spec['id']}: covered {', '.join(spec.get('key_concepts',[])[:3])}."
        self.state.stage = Stage.REFLECTION
        self._persist()
        print("[draft] done")

    # =====================================================================
    # Stage 3 — Reflection
    # =====================================================================
    def _read_chapter_text(self, cid: int) -> str:
        chap_dir = self.drafts_dir / f"chapter_{cid}"
        if not chap_dir.exists():
            single = self.drafts_dir / f"chapter_{cid}.md"
            return single.read_text(encoding="utf-8") if single.exists() else ""
        return "\n\n".join(p.read_text(encoding="utf-8") for p in sorted(chap_dir.glob("section_*.md")))

    def _write_chapter_text(self, cid: int, text: str) -> None:
        single = self.drafts_dir / f"chapter_{cid}.md"
        single.write_text(text, encoding="utf-8")

    async def run_reflection(self) -> None:
        print("[reflect] start")
        style_profile = self._style_profile()
        used_ngrams = self._load_used_ngrams()
        forbidden = self._forbidden_phrases()
        for spec in self._chapter_specs():
            cid = spec["id"]
            reflection_path = self.drafts_dir / f"chapter_{cid}_reflection.json"
            if reflection_path.exists():
                print(f"[reflect] chapter {cid}: already done")
                continue
            text = self._read_chapter_text(cid)
            if not text.strip():
                continue
            outline_path = self.drafts_dir / f"chapter_{cid}_outline.json"
            plan = json.loads(outline_path.read_text(encoding="utf-8"))
            factsheet_path = self.factsheets_dir / f"chapter_{cid}.json"
            factsheet = json.loads(factsheet_path.read_text(encoding="utf-8")) if factsheet_path.exists() else {}

            # return_exceptions=True so one bad critic doesn't break the others
            results = await asyncio.gather(
                self.continuity_auditor.audit(
                    chapter_id=cid, chapter_text=text, db_path=self.db_path
                ),
                self.pacing_critic.critique(
                    chapter_id=cid, chapter_text=text, outline=plan
                ),
                self.style_auditor.audit(
                    chapter_id=cid, chapter_text=text, style_profile=style_profile,
                    used_ngrams=used_ngrams, forbidden_phrases=forbidden,
                    used_ngrams_path=self.used_ngrams_path,
                ),
                self.logic_checker.check(
                    chapter_id=cid, chapter_text=text, factsheet=factsheet
                ),
                return_exceptions=True,
            )
            keys = ["continuity", "pacing", "style", "logic"]
            report: dict[str, Any] = {}
            for key, res in zip(keys, results):
                if isinstance(res, Exception):
                    if isinstance(res, BudgetExceededError):
                        raise res
                    report[key] = {"error": f"{type(res).__name__}: {res}"}
                    print(f"[reflect] chapter {cid} {key}: ERROR {res}")
                else:
                    report[key] = res
            reflection_path.write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            status = self._ensure_chapter_status(cid, spec["title"])
            status.reflected = True
            self._persist()
            print(f"[reflect] chapter {cid}")
        self.state.stage = Stage.HUMANIZATION
        self._persist()
        print("[reflect] done")

    # =====================================================================
    # Stage 4 — Humanization
    # =====================================================================
    async def _humanize_one_chapter(self, spec: dict[str, Any]) -> None:
        cid = spec["id"]
        # Idempotency: if the merged humanized file already exists, skip.
        single = self.drafts_dir / f"chapter_{cid}.md"
        if single.exists():
            print(f"[human] chapter {cid}: already humanized")
            return
        # Read from per-section drafts (since chapter_{cid}.md doesn't exist).
        text = self._read_chapter_text(cid)
        if not text.strip():
            print(f"[human] chapter {cid}: no draft text, skipping")
            return
        paragraphs = [p for p in text.split("\n\n") if p.strip()]

        binoculars = Binoculars()

        def score_fn(s: str) -> float:
            return binoculars.score(s)

        # 1) AdversarialParaphraser — paragraphs in parallel
        para_sem = asyncio.Semaphore(self.paragraph_concurrency)

        async def _para_humanize(para: str) -> str:
            async with para_sem:
                return await self.paraphraser.humanize(
                    para, score_fn, k=self.paraphraser_k_humanize
                )

        rewritten = await asyncio.gather(*(_para_humanize(p) for p in paragraphs))
        stage1 = "\n\n".join(rewritten)

        # 2) Stylometric mimic (optional)
        anchor = StylometricMimic.load_anchor(self.style_anchors_dir / "anchor.json")
        stage2 = stage1
        if anchor:
            stage2 = await self.mimic.mimic(stage1, anchor)

        # 3) Burstiness injector — per-paragraph, parallel
        burst_paras = [p for p in stage2.split("\n\n") if p.strip()]
        burst_sem = asyncio.Semaphore(self.paragraph_concurrency)

        async def _burst_one(p: str) -> str:
            async with burst_sem:
                return await self.burst.inject(p)

        rewritten = await asyncio.gather(*(_burst_one(p) for p in burst_paras))
        stage3 = "\n\n".join(rewritten)

        # 4) Perplexity shaper (optional)
        if self.enable_perplexity:
            stage4 = await self.perplexity.shape(stage3)
        else:
            stage4 = stage3

        self._write_chapter_text(cid, stage4)
        status = self._ensure_chapter_status(cid, spec["title"])
        status.humanized = True
        self._persist()
        print(f"[human] chapter {cid}")

    async def run_humanization(self) -> None:
        print(f"[human] start (chapter_concurrency={self.chapter_concurrency})")
        chap_sem = asyncio.Semaphore(self.chapter_concurrency)

        async def _gated(spec: dict[str, Any]) -> None:
            async with chap_sem:
                await self._humanize_one_chapter(spec)

        await asyncio.gather(*(_gated(spec) for spec in self._chapter_specs()))
        self.state.stage = Stage.DETECTOR_LOOP
        self._persist()
        print("[human] done")

    # =====================================================================
    # Stage 5 — Detector loop
    # =====================================================================
    async def _detect_one_chapter(self, spec: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        cid = spec["id"]
        text = self._read_chapter_text(cid)
        if not text.strip():
            return cid, None
        attempts = 0
        score = run_all_detectors(text)
        while score.mean_ai_probability > self.detector_threshold and attempts < self.max_rewrites:
            attempts += 1
            paragraphs = [p for p in text.split("\n\n") if p.strip()]
            bino = Binoculars()
            d_sem = asyncio.Semaphore(self.paragraph_concurrency)

            async def _rewrite(p: str) -> str:
                async with d_sem:
                    return await self.paraphraser.humanize(
                        p, lambda s: bino.score(s), k=self.paraphraser_k_detector
                    )

            rewritten = await asyncio.gather(*(_rewrite(p) for p in paragraphs))
            text = "\n\n".join(rewritten)
            self._write_chapter_text(cid, text)
            score = run_all_detectors(text)
        status = self._ensure_chapter_status(cid, spec["title"])
        status.detector_score = score.mean_ai_probability
        status.detector_passed = score.mean_ai_probability <= self.detector_threshold
        status.rewrite_count = attempts
        self._persist()
        print(f"[detect] chapter {cid}: score={score.mean_ai_probability:.3f} after {attempts} rewrites")
        return cid, (None if status.detector_passed else score.to_dict())

    async def run_detector_loop(self) -> None:
        print(f"[detect] start (chapter_concurrency={self.chapter_concurrency})")
        chap_sem = asyncio.Semaphore(self.chapter_concurrency)

        async def _gated(spec: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
            async with chap_sem:
                return await self._detect_one_chapter(spec)

        results = await asyncio.gather(*(_gated(spec) for spec in self._chapter_specs()))
        problems = {str(cid): info for cid, info in results if info}
        if problems:
            (Path("output") / "problem_chapters.json").write_text(
                json.dumps(problems, indent=2), encoding="utf-8"
            )
        self.state.stage = Stage.ASSEMBLY
        self._persist()
        print("[detect] done")

    # =====================================================================
    # Stage 6 — Assembly
    # =====================================================================
    def run_assembly(self) -> None:
        print("[assemble] start")
        # 1) Humanized version (default — uses chapter_N.md when present)
        asm = FinalAssembler(self.outline, self.drafts_dir, self.final_txt, self.final_md)
        txt_path, md_path = asm.assemble()
        print(f"[assemble] wrote {txt_path}")

        # 2) Clean version — drafts only, no humanization passes
        clean_txt = self.final_txt.with_name("final_clean.txt")
        clean_md = self.final_md.with_name("final_clean_with_metadata.md")
        clean_asm = FinalAssembler(
            self.outline, self.drafts_dir, clean_txt, clean_md, sections_only=True
        )
        clean_txt_path, clean_md_path = clean_asm.assemble()
        print(f"[assemble] wrote {clean_txt_path}")

        report = {
            "stage": "DONE",
            "config": self.config,
            "chapter_status": {
                str(k): v.__dict__ for k, v in self.state.chapters.items()
            },
            "outputs": {
                "final_txt": str(txt_path),
                "final_md": str(md_path),
                "final_clean_txt": str(clean_txt_path),
                "final_clean_md": str(clean_md_path),
            },
            "cost": self.cost_tracker.report(),
        }
        asm.write_report(report, self.report_json)
        self.state.stage = Stage.DONE
        self._persist()

    # =====================================================================
    # Top level
    # =====================================================================
    async def run(self) -> None:
        try:
            if self.state.stage in (Stage.PLANNING,):
                await self.run_planning()
            if self.state.stage == Stage.DRAFTING:
                await self.run_drafting()
            if self.state.stage == Stage.REFLECTION:
                await self.run_reflection()
            if self.state.stage == Stage.HUMANIZATION:
                await self.run_humanization()
            if self.state.stage == Stage.DETECTOR_LOOP:
                await self.run_detector_loop()
            if self.state.stage == Stage.ASSEMBLY:
                self.run_assembly()
        except BudgetExceededError as exc:
            self._persist()
            report = self.cost_tracker.report()
            (Path("output") / "budget_halt.json").write_text(
                json.dumps({"error": str(exc), "report": report}, indent=2),
                encoding="utf-8",
            )
            print(f"\n[budget] HALT — {exc}")
            print(f"[budget] state saved at stage={self.state.stage.value}")
            print(f"[budget] report: {json.dumps(report, indent=2)}")
            print("[budget] Increase config.budget.total_usd and rerun to resume.")
            return
        # Always emit final cost report when we reach a clean end
        print(f"\n[run] final stage: {self.state.stage.value}")
        print(f"[run] cost report: {json.dumps(self.cost_tracker.report(), indent=2)}")
