"""Pipeline state machine.

Persisted to `output/pipeline_state.json` so re-runs resume from checkpoint.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any


class Stage(str, Enum):
    PLANNING = "PLANNING"
    DRAFTING = "DRAFTING"
    REFLECTION = "REFLECTION"
    HUMANIZATION = "HUMANIZATION"
    DETECTOR_LOOP = "DETECTOR_LOOP"
    ASSEMBLY = "ASSEMBLY"
    DONE = "DONE"


STAGE_ORDER = [
    Stage.PLANNING,
    Stage.DRAFTING,
    Stage.REFLECTION,
    Stage.HUMANIZATION,
    Stage.DETECTOR_LOOP,
    Stage.ASSEMBLY,
    Stage.DONE,
]


@dataclass
class ChapterStatus:
    chapter_id: int
    title: str = ""
    outlined: bool = False
    drafted: bool = False
    reflected: bool = False
    humanized: bool = False
    detector_passed: bool = False
    detector_score: float | None = None
    rewrite_count: int = 0


@dataclass
class PipelineState:
    stage: Stage = Stage.PLANNING
    started_at: float = 0.0
    chapters: dict[int, ChapterStatus] = field(default_factory=dict)
    case_study_bible_built: bool = False
    context_bible_built: bool = False
    style_profile_built: bool = False
    research_completed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "started_at": self.started_at,
            "case_study_bible_built": self.case_study_bible_built,
            "context_bible_built": self.context_bible_built,
            "style_profile_built": self.style_profile_built,
            "research_completed": self.research_completed,
            "chapters": {str(k): asdict(v) for k, v in self.chapters.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineState":
        chapters = {
            int(k): ChapterStatus(**v) for k, v in (data.get("chapters") or {}).items()
        }
        return cls(
            stage=Stage(data.get("stage", Stage.PLANNING.value)),
            started_at=float(data.get("started_at", 0.0)),
            case_study_bible_built=bool(data.get("case_study_bible_built", False)),
            context_bible_built=bool(data.get("context_bible_built", False)),
            style_profile_built=bool(data.get("style_profile_built", False)),
            research_completed=bool(data.get("research_completed", False)),
            chapters=chapters,
        )


class PipelineStateStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> PipelineState:
        if not self.path.exists():
            return PipelineState()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return PipelineState.from_dict(data)
        except (json.JSONDecodeError, ValueError):
            return PipelineState()

    def save(self, state: PipelineState) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(state.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def advance_stage(self, state: PipelineState) -> PipelineState:
        idx = STAGE_ORDER.index(state.stage)
        if idx < len(STAGE_ORDER) - 1:
            state.stage = STAGE_ORDER[idx + 1]
        self.save(state)
        return state
