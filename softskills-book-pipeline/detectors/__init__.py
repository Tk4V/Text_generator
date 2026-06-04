"""Local AI-text detectors.

Each detector exposes a `score(text: str) -> float` returning an AI-probability
in [0, 1]. Models are heavyweight (~5-15 GB total) and load lazily so unit
tests can import without GPU.
"""
from dataclasses import dataclass

from .binoculars_local import Binoculars
from .fast_detectgpt import FastDetectGPT
from .gltr_baseline import GLTR


@dataclass
class DetectorScore:
    binoculars: float
    fast_detectgpt: float
    gltr: float

    @property
    def mean_ai_probability(self) -> float:
        return (self.binoculars + self.fast_detectgpt + self.gltr) / 3.0

    def to_dict(self) -> dict[str, float]:
        return {
            "binoculars": self.binoculars,
            "fast_detectgpt": self.fast_detectgpt,
            "gltr": self.gltr,
            "mean_ai_probability": self.mean_ai_probability,
        }


def run_all_detectors(text: str) -> DetectorScore:
    return DetectorScore(
        binoculars=Binoculars().score(text),
        fast_detectgpt=FastDetectGPT().score(text),
        gltr=GLTR().score(text),
    )


__all__ = ["Binoculars", "FastDetectGPT", "GLTR", "DetectorScore", "run_all_detectors"]
