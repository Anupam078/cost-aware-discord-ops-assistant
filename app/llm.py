"""Thin async wrapper around the Groq chat-completions API.

Responsibilities:
* pick the model for a tier and compute estimated cost from the returned token usage
* enforce a hard timeout (asyncio.wait_for) so Discord never hangs on "thinking..."
* normalise the response into a small dataclass the agent understands

The agent only depends on the `chat()` method, so tests swap in a fake LLM.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from .config import ModelTier, Settings


class LLMError(Exception):
    """Raised for any model failure (timeout, API error, auth, rate limit)."""


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # OpenAI-style tool_calls
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""


class GroqLLM:
    def __init__(self, settings: Settings):
        from groq import AsyncGroq  # imported lazily so tests don't need the key

        if not settings.groq_api_key:
            raise LLMError("GROQ_API_KEY is not set")
        self.settings = settings
        # max_retries=1: one quick retry on 429/5xx; our own timeout bounds the total wait.
        self.client = AsyncGroq(api_key=settings.groq_api_key, timeout=settings.llm_timeout_s, max_retries=1)

    async def chat(self, tier: ModelTier, messages: list[dict[str, Any]],
                   tools: list[dict[str, Any]] | None = None, _retried: bool = False) -> LLMResponse:
        import groq

        kwargs: dict[str, Any] = {
            "model": tier.model,
            "messages": messages,
            "temperature": 0.2,  # low temperature -> stable answers (also makes caching sensible)
            "max_tokens": 1024,  # includes hidden reasoning tokens on gpt-oss models
        }
        if "gpt-oss" in tier.model and self.settings.reasoning_effort:
            kwargs["reasoning_effort"] = self.settings.reasoning_effort
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            resp = await asyncio.wait_for(
                self.client.chat.completions.create(**kwargs),
                timeout=self.settings.llm_timeout_s,
            )
        except asyncio.TimeoutError as e:
            raise LLMError(f"{tier.model} timed out after {self.settings.llm_timeout_s:.0f}s") from e
        except groq.BadRequestError as e:
            # Open-weight models sometimes produce a tool call Groq can't accept (HTTP 400):
            #  * a malformed call when tools ARE offered ("tool_use_failed"), or
            #  * a call when NO tools were offered ("Tool choice is none, but model called a tool").
            # Retry ONCE, without tools and with an explicit plain-text instruction.
            msg = str(e)
            if not _retried and ("tool_use_failed" in msg or "called a tool" in msg):
                nudge = {"role": "system", "content": "No tools are available. Reply in plain text only."}
                return await self.chat(tier, [*messages, nudge], tools=None, _retried=True)
            raise LLMError(f"Model request rejected: {msg[:300]}") from e
        except groq.GroqError as e:
            raise LLMError(f"{type(e).__name__}: {e}") from e

        choice = resp.choices[0].message
        usage = resp.usage
        pt = getattr(usage, "prompt_tokens", 0) or 0
        ct = getattr(usage, "completion_tokens", 0) or 0
        tool_calls = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
            }
            for tc in (choice.tool_calls or [])
        ]
        return LLMResponse(
            content=choice.content or "",
            tool_calls=tool_calls,
            prompt_tokens=pt,
            completion_tokens=ct,
            cost_usd=tier.cost(pt, ct),
            model=tier.model,
        )
