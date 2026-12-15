"""The agent harness: route -> cache -> model/tool loop -> memory -> telemetry.

`Agent.run()` is the ONE entry point used by every surface (@mention, /ask, /tldr,
benchmark). It never raises: every failure is caught, recorded as a `failed` run and
returned as a friendly message, so Discord is never left in a "thinking..." state.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Awaitable, Callable

from . import cache
from .config import Settings
from .db import Database
from .router import Route, route_prompt
from .tools import TOOL_SCHEMAS, ToolContext, execute_tool

SYSTEM_PROMPT = """You are Ops Assistant, a concise helper for a remote engineering team on Discord.
Today is {today}. You are talking to {user}.
- Keep answers short and skimmable (bullets welcome), under 1500 characters.
- Use Discord markdown only: bold, bullets, code blocks. Never use tables (Discord can't render them)."""

# Only added when tools are actually offered. Describing tools to a model that was given none
# makes gpt-oss try to call them anyway -> Groq 400 "Tool choice is none, but model called a tool".
TOOLS_PROMPT = """
- To summarise the channel, call read_recent_messages and summarise ONLY what it returns.
- To save or find team notes, call manage_notes.
- To post an announcement/update, call post_announcement. It is queued for human approval;
  never claim it was posted. Say it is awaiting approval.
- If a tool returns an error, explain the problem briefly instead of guessing."""

NO_TOOLS_PROMPT = """
- You have no tools in this turn. Answer directly in plain text."""

FINAL_ANSWER_NUDGE = "Tool budget reached. Do not call any more tools; answer now using what you have."


@dataclass
class AgentRequest:
    prompt: str
    scope_id: str                       # channel or thread id -> conversation memory key
    source: str                         # mention | slash_ask | slash_tldr | benchmark
    user_name: str
    guild_id: str | None = None
    channel_id: str | None = None
    fetch_recent: Callable[[int], Awaitable[list[str]]] | None = None
    routing: bool = True                # False = "unrouted" baseline: always strong tier
    use_cache: bool = True
    force_tools: bool = False           # /tldr always needs the read tool


@dataclass
class AgentResult:
    text: str
    run_id: int
    status: str
    route: str
    model: str
    cache_hit: bool = False
    latency_ms: int = 0
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    approval_ids: list[int] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    ok: bool = True


class Agent:
    def __init__(self, db: Database, llm: Any, settings: Settings):
        self.db = db
        self.llm = llm  # anything with `async chat(tier, messages, tools) -> LLMResponse`
        self.settings = settings

    # ------------------------------------------------------------------ public
    async def run(self, req: AgentRequest) -> AgentResult:
        started = time.perf_counter()
        run_id = self.db.create_run(req.source, req.prompt, req.guild_id, req.channel_id, req.user_name)
        route = self._choose_route(req)
        tier = self.settings.tier(route.tier)
        self.db.update_run(run_id, route=route.tier, model=tier.model, route_reason=route.reason)

        try:
            # 1) Exact-match cache (stateless answers only)
            cacheable = (req.use_cache and not route.needs_tools
                         and not cache.is_context_dependent(req.prompt))
            key = cache.cache_key(route.tier, req.prompt) if cacheable else None
            if key:
                hit = self.db.cache_get(key, self.settings.cache_ttl_s)
                if hit:
                    return self._finish_cache_hit(req, run_id, hit, started)

            # 2) Model + tool loop
            ctx = ToolContext(
                db=self.db, guild_id=req.guild_id, channel_id=req.channel_id, user_name=req.user_name,
                run_id=run_id, default_announcement_channel=self.settings.announcement_channel,
                fetch_recent=req.fetch_recent,
            )
            text, usage = await self._model_loop(req, route, tier, ctx)

            # 3) Persist memory, cache, telemetry
            status = "pending_approval" if ctx.approvals_created else "completed"
            self.db.add_message(req.scope_id, "user", req.prompt, req.user_name)
            self.db.add_message(req.scope_id, "assistant", text)
            if key and not ctx.tools_used and text.strip():
                self.db.cache_put(key, route.tier, tier.model, req.prompt, text, usage["cost"])

            latency = int((time.perf_counter() - started) * 1000)
            self.db.update_run(
                run_id, latency_ms=latency, prompt_tokens=usage["pt"], completion_tokens=usage["ct"],
                cost_usd=usage["cost"], cache_hit=0, status=status,
                tools_used=",".join(ctx.tools_used) or None, response_preview=text[:300],
            )
            return AgentResult(
                text=text, run_id=run_id, status=status, route=route.tier, model=tier.model,
                latency_ms=latency, cost_usd=usage["cost"], prompt_tokens=usage["pt"],
                completion_tokens=usage["ct"], approval_ids=list(ctx.approvals_created),
                tools_used=list(ctx.tools_used),
            )
        except Exception as e:  # noqa: BLE001 - graceful failure is a requirement
            latency = int((time.perf_counter() - started) * 1000)
            # Conversation memory is deliberately NOT touched on failure, so the
            # history stays consistent and the user can simply retry.
            self.db.update_run(run_id, status="failed", error=f"{type(e).__name__}: {e}"[:500],
                               latency_ms=latency)
            return AgentResult(
                text=f"Sorry, I couldn't finish that ({type(e).__name__}: {str(e)[:150]}). "
                     f"Your conversation history is intact; please try again.",
                run_id=run_id, status="failed", route=route.tier, model=tier.model,
                latency_ms=latency, ok=False,
            )

    # ------------------------------------------------------------------ internals
    def _choose_route(self, req: AgentRequest) -> Route:
        route = route_prompt(req.prompt, self.settings.route_long_prompt_chars)
        if req.force_tools:
            route = Route("strong", True, "forced: /tldr", ("read_recent_messages",))
        if not req.routing:  # baseline for the cost comparison table
            route = Route("strong", True, "unrouted baseline (always strong)", route.suggested_tools)
        return route

    def _finish_cache_hit(self, req: AgentRequest, run_id: int, hit: dict, started: float) -> AgentResult:
        latency = int((time.perf_counter() - started) * 1000)
        self.db.add_message(req.scope_id, "user", req.prompt, req.user_name)
        self.db.add_message(req.scope_id, "assistant", hit["response"])
        self.db.update_run(
            run_id, route="cache", model=hit["model"], route_reason=f"exact-match cache ({hit['tier']} tier)",
            latency_ms=latency, cache_hit=1, cost_usd=0.0, cost_saved_usd=hit["cost_usd"],
            status="completed", response_preview=hit["response"][:300],
        )
        return AgentResult(text=hit["response"], run_id=run_id, status="completed", route="cache",
                           model=hit["model"], cache_hit=True, latency_ms=latency)

    def _build_messages(self, req: AgentRequest, tools_enabled: bool) -> list[dict[str, Any]]:
        system = SYSTEM_PROMPT.format(today=date.today().isoformat(), user=req.user_name)
        system += TOOLS_PROMPT if tools_enabled else NO_TOOLS_PROMPT
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in self.db.recent_messages(req.scope_id, self.settings.memory_turns):
            content = m["content"]
            if m["role"] == "user" and m.get("author"):
                content = f"{m['author']}: {content}"
            messages.append({"role": m["role"], "content": content})
        messages.append({"role": "user", "content": f"{req.user_name}: {req.prompt}"})
        return messages

    async def _model_loop(self, req: AgentRequest, route: Route, tier, ctx: ToolContext):
        tools = TOOL_SCHEMAS if route.needs_tools else None
        messages = self._build_messages(req, tools_enabled=tools is not None)
        usage = {"pt": 0, "ct": 0, "cost": 0.0}

        for _ in range(self.settings.max_tool_iterations):
            resp = await self.llm.chat(tier, messages, tools)
            usage["pt"] += resp.prompt_tokens
            usage["ct"] += resp.completion_tokens
            usage["cost"] += resp.cost_usd

            if not resp.tool_calls:
                return (resp.content.strip() or "(no answer)"), usage

            # The model asked for tools: echo its request, run each tool, feed results back.
            messages.append({"role": "assistant", "content": resp.content or "", "tool_calls": resp.tool_calls})
            for call in resp.tool_calls:
                result, _ok = await execute_tool(
                    ctx, call["function"]["name"], call["function"]["arguments"], self.settings.tool_timeout_s
                )
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result[:6000]})

        # Iteration budget exhausted: ask once more WITHOUT tools to force a final answer.
        messages.append({"role": "user", "content": FINAL_ANSWER_NUDGE})
        resp = await self.llm.chat(tier, messages, None)
        usage["pt"] += resp.prompt_tokens
        usage["ct"] += resp.completion_tokens
        usage["cost"] += resp.cost_usd
        return (resp.content.strip() or "(no answer)"), usage
