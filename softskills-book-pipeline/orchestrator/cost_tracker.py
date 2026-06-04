"""Token / cost tracker with a hard budget cap.

Every BaseAgent call records token usage here. When cumulative spend crosses
`budget_usd`, the next call raises BudgetExceededError so the pipeline halts
gracefully. State is persisted to `output/cost.json` so resumed runs keep
counting from where they left off.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# Per-million-token USD pricing. Adjust here if Anthropic prices change.
# These are conservative estimates; real billing may vary.
PRICING: dict[str, dict[str, float]] = {
    "claude-opus-4-7": {
        "input": 15.0,
        "output": 75.0,
        "cache_write": 18.75,
        "cache_read": 1.50,
    },
    "claude-sonnet-4-6": {
        "input": 3.0,
        "output": 15.0,
        "cache_write": 3.75,
        "cache_read": 0.30,
    },
    "claude-haiku-4-5-20251001": {
        "input": 1.0,
        "output": 5.0,
        "cache_write": 1.25,
        "cache_read": 0.10,
    },
}


def _pricing_for(model: str) -> dict[str, float]:
    if model in PRICING:
        return PRICING[model]
    low = model.lower()
    if "opus" in low:
        return PRICING["claude-opus-4-7"]
    if "haiku" in low:
        return PRICING["claude-haiku-4-5-20251001"]
    return PRICING["claude-sonnet-4-6"]


class BudgetExceededError(RuntimeError):
    pass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0


class CostTracker:
    """Process-wide singleton. Thread-safe."""

    _instance: "CostTracker | None" = None

    def __init__(self, budget_usd: float, state_path: Path) -> None:
        self.budget_usd = float(budget_usd)
        self.state_path = state_path
        self._lock = threading.Lock()
        self.total = Usage()
        self.per_model: dict[str, Usage] = {}
        self._load()

    # ------------------------------------------------------------------
    @classmethod
    def init(cls, budget_usd: float, state_path: str | Path = "output/cost.json") -> "CostTracker":
        inst = cls(budget_usd, Path(state_path))
        cls._instance = inst
        return inst

    @classmethod
    def get(cls) -> "CostTracker | None":
        return cls._instance

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            t = data.get("total", {})
            self.total = Usage(**{k: t.get(k, 0) for k in Usage.__dataclass_fields__})
            for model, u in (data.get("per_model") or {}).items():
                self.per_model[model] = Usage(
                    **{k: u.get(k, 0) for k in Usage.__dataclass_fields__}
                )
        except Exception:
            pass

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "budget_usd": self.budget_usd,
            "total": self.total.__dict__,
            "per_model": {m: u.__dict__ for m, u in self.per_model.items()},
        }
        self.state_path.write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    # ------------------------------------------------------------------
    def record(
        self,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> Usage:
        price = _pricing_for(model)
        cost = (
            input_tokens * price["input"]
            + output_tokens * price["output"]
            + cache_write_tokens * price.get("cache_write", price["input"])
            + cache_read_tokens * price.get("cache_read", price["input"])
        ) / 1_000_000.0
        with self._lock:
            u = self.per_model.setdefault(model, Usage())
            for target in (u, self.total):
                target.input_tokens += input_tokens
                target.output_tokens += output_tokens
                target.cache_write_tokens += cache_write_tokens
                target.cache_read_tokens += cache_read_tokens
                target.cost_usd += cost
                target.calls += 1
            self._save()
            current = self.total.cost_usd
        return u

    def check_budget(self) -> None:
        """Raise if we're over budget. Called BEFORE each API call."""
        with self._lock:
            current = self.total.cost_usd
        if current >= self.budget_usd:
            raise BudgetExceededError(
                f"Budget exceeded: ${current:.2f} of ${self.budget_usd:.2f}"
            )

    # ------------------------------------------------------------------
    def report(self) -> dict[str, Any]:
        with self._lock:
            return {
                "budget_usd": self.budget_usd,
                "spent_usd": round(self.total.cost_usd, 4),
                "remaining_usd": round(self.budget_usd - self.total.cost_usd, 4),
                "calls": self.total.calls,
                "input_tokens": self.total.input_tokens,
                "output_tokens": self.total.output_tokens,
                "cache_read_tokens": self.total.cache_read_tokens,
                "cache_write_tokens": self.total.cache_write_tokens,
                "per_model": {
                    m: {
                        "calls": u.calls,
                        "input_tokens": u.input_tokens,
                        "output_tokens": u.output_tokens,
                        "cost_usd": round(u.cost_usd, 4),
                    }
                    for m, u in self.per_model.items()
                },
            }
