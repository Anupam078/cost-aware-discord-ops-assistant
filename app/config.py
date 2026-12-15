"""Central configuration, loaded once from environment variables / .env.

Every tunable (model names, prices, thresholds, timeouts) lives here so the
rest of the code never reads os.environ directly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _get(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _int(name: str, default: int) -> int:
    raw = _get(name)
    return int(raw) if raw else default


def _float(name: str, default: float) -> float:
    raw = _get(name)
    return float(raw) if raw else default


@dataclass(frozen=True)
class ModelTier:
    """One model tier: which model, and what it costs per 1M tokens (USD)."""

    name: str  # "simple" or "strong"
    model: str
    input_price_per_m: float
    output_price_per_m: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_price_per_m
            + completion_tokens * self.output_price_per_m
        ) / 1_000_000


@dataclass(frozen=True)
class Settings:
    discord_token: str = field(default_factory=lambda: _get("DISCORD_TOKEN"))
    # If set, slash commands are synced to this one server (instant). Otherwise global (can take up to an hour).
    guild_id: int = field(default_factory=lambda: _int("DISCORD_GUILD_ID", 0))
    announcement_channel: str = field(
        default_factory=lambda: _get("ANNOUNCEMENT_CHANNEL", "announcements")
    )
    approver_role: str = field(default_factory=lambda: _get("APPROVER_ROLE", "Approver"))

    groq_api_key: str = field(default_factory=lambda: _get("GROQ_API_KEY"))
    simple_tier: ModelTier = field(
        default_factory=lambda: ModelTier(
            name="simple",
            model=_get("SIMPLE_MODEL", "openai/gpt-oss-20b"),
            input_price_per_m=_float("SIMPLE_INPUT_PRICE", 0.17),
            output_price_per_m=_float("SIMPLE_OUTPUT_PRICE", 0.36),
        )
    )
    strong_tier: ModelTier = field(
        default_factory=lambda: ModelTier(
            name="strong",
            model=_get("STRONG_MODEL", "openai/gpt-oss-120b"),
            input_price_per_m=_float("STRONG_INPUT_PRICE", 0.33),
            output_price_per_m=_float("STRONG_OUTPUT_PRICE", 0.71),
        )
    )
    # gpt-oss models reason before answering; reasoning tokens are billed as output tokens.
    # "low" keeps latency and cost down. Ignored for models that don't support it.
    reasoning_effort: str = field(default_factory=lambda: _get("REASONING_EFFORT", "low"))
    llm_timeout_s: float = field(default_factory=lambda: _float("LLM_TIMEOUT_SECONDS", 30))
    tool_timeout_s: float = field(default_factory=lambda: _float("TOOL_TIMEOUT_SECONDS", 15))
    max_tool_iterations: int = field(default_factory=lambda: _int("MAX_TOOL_ITERATIONS", 4))

    # Routing threshold: prompts longer than this go to the strong tier.
    route_long_prompt_chars: int = field(default_factory=lambda: _int("ROUTE_LONG_PROMPT_CHARS", 280))
    memory_turns: int = field(default_factory=lambda: _int("MEMORY_TURNS", 10))
    cache_ttl_s: int = field(default_factory=lambda: _int("CACHE_TTL_SECONDS", 86400))

    db_path: str = field(default_factory=lambda: _get("DB_PATH", "data/ops_assistant.db"))
    dashboard_host: str = field(default_factory=lambda: _get("DASHBOARD_HOST", "127.0.0.1"))
    dashboard_port: int = field(default_factory=lambda: _int("DASHBOARD_PORT", 8000))

    def tier(self, name: str) -> ModelTier:
        return self.strong_tier if name == "strong" else self.simple_tier


settings = Settings()
