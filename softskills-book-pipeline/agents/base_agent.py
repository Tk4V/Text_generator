"""Shared base for all pipeline agents.

Wraps the Anthropic Claude Agent SDK so each subclass declares only:
- `name`
- `model`
- `system_prompt`
- (optionally) tools

Provides prompt caching, JSONL logging, and exponential backoff retries.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    # Preferred entry from claude-agent-sdk
    from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions  # type: ignore
except Exception:  # pragma: no cover - fall back to anthropic SDK at runtime
    ClaudeSDKClient = None  # type: ignore
    ClaudeAgentOptions = None  # type: ignore

try:
    from anthropic import Anthropic
except Exception:  # pragma: no cover
    Anthropic = None  # type: ignore


LOG_DIR = Path("logs")


def _ensure_log_dir() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def _jsonl_log(agent: str, payload: dict[str, Any]) -> None:
    _ensure_log_dir()
    line = json.dumps({"ts": time.time(), "agent": agent, **payload}, ensure_ascii=False)
    with open(LOG_DIR / f"{agent}.jsonl", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    with open(LOG_DIR / "pipeline.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


@dataclass
class AgentConfig:
    name: str
    model: str
    system_prompt: str
    max_tokens: int = 4096
    temperature: float = 0.7
    cache_system: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


class BaseAgent:
    """Thin wrapper around an Anthropic / Claude-Agent-SDK call.

    Subclasses override `model`, `system_prompt`, and `name`. They call
    `await self.complete(user_message, cache_blocks=[...])` to get a string
    response.
    """

    name: str = "base"
    model: str = "claude-sonnet-4-6"
    system_prompt: str = "You are a helpful AI."
    max_tokens: int = 4096
    temperature: float = 0.7

    def __init__(self, model: str | None = None, **kwargs: Any) -> None:
        if model:
            self.model = model
        self._client: Any = None
        self._extras = kwargs

    # ------------------------------------------------------------------
    # Client lazy init — use Anthropic Messages API directly. The
    # claude-agent-sdk can be substituted by subclasses needing tools.
    # ------------------------------------------------------------------
    def _client_obj(self):
        if self._client is None:
            if Anthropic is None:
                raise RuntimeError(
                    "anthropic SDK is not installed. Run `pip install -r requirements.txt`."
                )
            self._client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        return self._client

    # ------------------------------------------------------------------
    async def complete(
        self,
        user_message: str,
        *,
        cache_blocks: list[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        system_override: str | None = None,
    ) -> str:
        """Call Claude with optional prompt-caching blocks.

        `cache_blocks` are strings that will be sent as additional system
        content with cache_control={"type": "ephemeral"} so repeated calls
        benefit from prompt caching (outline, style profile, etc.).
        """
        max_tokens = max_tokens or self.max_tokens
        temperature = temperature if temperature is not None else self.temperature
        system_text = system_override or self.system_prompt

        # Build system as a list with cache_control on stable blocks.
        system: list[dict[str, Any]] = [{"type": "text", "text": system_text}]
        for block in cache_blocks or []:
            system.append(
                {
                    "type": "text",
                    "text": block,
                    "cache_control": {"type": "ephemeral"},
                }
            )

        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user_message}],
        }
        # Newer Opus / reasoning models reject `temperature`. Send it only
        # where the API still accepts it.
        if "opus" not in self.model.lower():
            request["temperature"] = temperature
        call_id = uuid.uuid4().hex[:8]
        _jsonl_log(
            self.name,
            {
                "event": "request",
                "call_id": call_id,
                "model": self.model,
                "max_tokens": max_tokens,
                "prompt_chars": len(user_message),
                "cache_blocks": len(cache_blocks or []),
            },
        )

        text = await self._do_request_with_retry(request, call_id)
        _jsonl_log(
            self.name,
            {
                "event": "response",
                "call_id": call_id,
                "response_chars": len(text),
            },
        )
        return text

    async def _do_request_with_retry(self, request: dict[str, Any], call_id: str) -> str:
        # Budget check BEFORE the call — hard halt if exceeded
        try:
            from orchestrator.cost_tracker import CostTracker
            tracker = CostTracker.get()
        except Exception:
            tracker = None
        if tracker is not None:
            tracker.check_budget()

        last_exc: Exception | None = None
        for attempt in range(6):
            try:
                # Run sync SDK in thread pool
                resp = await asyncio.to_thread(
                    self._client_obj().messages.create, **request
                )
                # Concatenate any text blocks in the response
                parts = []
                for block in getattr(resp, "content", []) or []:
                    text = getattr(block, "text", None)
                    if text:
                        parts.append(text)
                # Record token usage
                if tracker is not None:
                    usage = getattr(resp, "usage", None)
                    if usage is not None:
                        tracker.record(
                            model=request.get("model", self.model),
                            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
                            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
                            cache_write_tokens=int(
                                getattr(usage, "cache_creation_input_tokens", 0) or 0
                            ),
                            cache_read_tokens=int(
                                getattr(usage, "cache_read_input_tokens", 0) or 0
                            ),
                        )
                        _jsonl_log(
                            self.name,
                            {
                                "event": "usage",
                                "call_id": call_id,
                                "input_tokens": getattr(usage, "input_tokens", 0),
                                "output_tokens": getattr(usage, "output_tokens", 0),
                                "cache_read": getattr(usage, "cache_read_input_tokens", 0),
                                "cache_write": getattr(usage, "cache_creation_input_tokens", 0),
                                "cum_cost_usd": round(tracker.total.cost_usd, 4),
                            },
                        )
                return "".join(parts).strip()
            except Exception as exc:  # broad — retry on any transient error
                # Do not retry budget-exceeded errors
                from orchestrator.cost_tracker import BudgetExceededError
                if isinstance(exc, BudgetExceededError):
                    raise
                last_exc = exc
                delay = min(60.0, (2 ** attempt) + random.random())
                _jsonl_log(
                    self.name,
                    {
                        "event": "retry",
                        "call_id": call_id,
                        "attempt": attempt + 1,
                        "delay": delay,
                        "error": str(exc)[:500],
                    },
                )
                await asyncio.sleep(delay)
        assert last_exc is not None
        raise last_exc


def extract_json(text: str) -> Any:
    """Extract first JSON object/array from a model response."""
    text = text.strip()
    # Strip triple-backtick fencing
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    # Find first { or [
    start_obj = text.find("{")
    start_arr = text.find("[")
    candidates = [c for c in (start_obj, start_arr) if c >= 0]
    if not candidates:
        raise ValueError("No JSON object/array found in response")
    start = min(candidates)
    # Try to find matching close by scanning
    decoder = json.JSONDecoder()
    try:
        obj, _end = decoder.raw_decode(text[start:])
        return obj
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse JSON: {exc}") from exc
