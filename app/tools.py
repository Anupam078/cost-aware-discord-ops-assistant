"""The agent's three tools: JSON schemas (what the model sees) + Python implementations.

1. read_recent_messages  - fetch the last 10-15 messages of the active channel (for summaries)
2. manage_notes          - save or search team notes in SQLite
3. post_announcement     - HIGH IMPACT. Never posts directly: it only creates a
                           `pending_approval` row. A human must approve it (Discord button
                           or dashboard) before ApprovalService actually posts.

Tools receive a ToolContext instead of raw Discord objects, so they can be unit-tested
without Discord and reused by the benchmark script.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .db import Database

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_recent_messages",
            "description": "Fetch the most recent messages from the current Discord channel/thread. "
                           "Use this whenever the user asks to summarise, recap or tl;dr the discussion.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "How many messages (10-15).", "minimum": 10,
                              "maximum": 15}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_notes",
            "description": "Save a short team note, or search previously saved team notes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["save", "search"]},
                    "content": {"type": "string",
                                "description": "For save: the note text. For search: keywords to look for."},
                },
                "required": ["action", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "post_announcement",
            "description": "Request to post a formatted announcement to a team channel. This is high-impact: "
                           "it is queued for human approval and NOT posted immediately.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short headline."},
                    "body": {"type": "string", "description": "Announcement text (markdown allowed)."},
                    "channel": {"type": "string",
                                "description": "Target channel name without '#', default 'announcements'."},
                },
                "required": ["title", "body"],
            },
        },
    },
]


@dataclass
class ToolContext:
    db: Database
    guild_id: str | None
    channel_id: str | None
    user_name: str
    run_id: int
    default_announcement_channel: str = "announcements"
    # async (limit) -> ["author: text", ...] oldest first; None when not running inside Discord
    fetch_recent: Callable[[int], Awaitable[list[str]]] | None = None
    approvals_created: list[int] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)


class ToolError(Exception):
    pass


async def _read_recent_messages(ctx: ToolContext, limit: int = 15) -> str:
    if ctx.fetch_recent is None:
        raise ToolError("Reading channel history is only available inside Discord.")
    limit = max(10, min(15, int(limit or 15)))
    lines = await ctx.fetch_recent(limit)
    if not lines:
        return "The channel has no recent messages."
    return "Recent messages (oldest first):\n" + "\n".join(lines)


async def _manage_notes(ctx: ToolContext, action: str, content: str) -> str:
    content = (content or "").strip()
    if not content:
        raise ToolError("Note content/query is empty.")
    if action == "save":
        note_id = ctx.db.save_note(ctx.guild_id, ctx.user_name, content[:1000])
        return f"Saved note #{note_id}: {content}"
    if action == "search":
        rows = ctx.db.search_notes(ctx.guild_id, content)
        if not rows:
            return f"No notes found matching '{content}'."
        return "Matching notes:\n" + "\n".join(f"#{r['id']} ({r['author']}): {r['content']}" for r in rows)
    raise ToolError(f"Unknown notes action '{action}' (use save or search).")


async def _post_announcement(ctx: ToolContext, title: str, body: str, channel: str | None = None) -> str:
    # Guard: one announcement per request, even if the model calls the tool twice.
    if ctx.approvals_created:
        return f"Announcement already queued as approval #{ctx.approvals_created[0]}. Do not queue another."
    target = (channel or ctx.default_announcement_channel).lstrip("#").strip() or ctx.default_announcement_channel
    approval_id = ctx.db.create_approval(
        run_id=ctx.run_id, guild_id=ctx.guild_id, origin_channel_id=ctx.channel_id,
        target_channel=target, title=title.strip()[:200], body=body.strip()[:1800], requested_by=ctx.user_name,
    )
    ctx.approvals_created.append(approval_id)
    return (f"Announcement queued as approval #{approval_id} for #{target}. It is NOT posted yet; "
            f"a human must approve it. Tell the user it is awaiting approval.")


_IMPLS: dict[str, Callable[..., Awaitable[str]]] = {
    "read_recent_messages": _read_recent_messages,
    "manage_notes": _manage_notes,
    "post_announcement": _post_announcement,
}


async def execute_tool(ctx: ToolContext, name: str, raw_args: str, timeout_s: float) -> tuple[str, bool]:
    """Run one tool call. Returns (result_text, ok).

    Errors are returned to the model as text (ok=False) instead of raised, so the
    model can recover ("I couldn't read the channel...") and the run isn't lost.
    """
    ctx.tools_used.append(name)
    impl = _IMPLS.get(name)
    if impl is None:
        return f"Error: unknown tool '{name}'.", False
    try:
        args = json.loads(raw_args or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
    except (json.JSONDecodeError, ValueError) as e:
        return f"Error: invalid arguments for {name}: {e}", False
    try:
        result = await asyncio.wait_for(impl(ctx, **args), timeout=timeout_s)
        return result, True
    except asyncio.TimeoutError:
        return f"Error: tool {name} timed out after {timeout_s:.0f}s.", False
    except TypeError as e:  # wrong / missing argument names from the model
        return f"Error: bad arguments for {name}: {e}", False
    except ToolError as e:
        return f"Error: {e}", False
    except Exception as e:  # noqa: BLE001 - a tool must never crash the agent
        return f"Error: {name} failed: {type(e).__name__}: {e}", False
