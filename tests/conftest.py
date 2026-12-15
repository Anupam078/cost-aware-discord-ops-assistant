"""Shared fixtures: an in-memory DB and a scripted fake LLM (no network, no API key)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent import Agent  # noqa: E402
from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.llm import LLMError, LLMResponse  # noqa: E402


class FakeLLM:
    """Returns scripted responses in order and records every call."""

    def __init__(self, script: list[Any] | None = None):
        self.script = list(script or [])
        self.calls: list[dict[str, Any]] = []

    async def chat(self, tier, messages, tools=None) -> LLMResponse:
        self.calls.append({"tier": tier.name, "messages": [dict(m) for m in messages], "tools": tools})
        item = self.script.pop(0) if self.script else "default answer"
        if isinstance(item, Exception):
            raise item
        if isinstance(item, LLMResponse):
            item.model = tier.model
            item.cost_usd = tier.cost(item.prompt_tokens, item.completion_tokens)
            return item
        return LLMResponse(content=item, prompt_tokens=100, completion_tokens=20,
                           cost_usd=tier.cost(100, 20), model=tier.model)


def tool_call(name: str, args: str, call_id: str = "call_1") -> LLMResponse:
    return LLMResponse(content="", prompt_tokens=150, completion_tokens=30,
                       tool_calls=[{"id": call_id, "type": "function",
                                    "function": {"name": name, "arguments": args}}])


@pytest.fixture
def db() -> Database:
    return Database(":memory:")


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def make_agent(db, settings):
    def _make(script=None):
        llm = FakeLLM(script)
        return Agent(db, llm, settings), llm
    return _make


__all__ = ["FakeLLM", "tool_call", "LLMError"]
