"""Discord surface: @mentions, slash commands (/ask, /tldr, /metrics) and approval buttons.

Key Discord concepts used here
------------------------------
* Gateway + intents: the bot keeps a websocket open; `message_content` intent lets it read text
  (needed for @mentions and for the read_recent_messages tool).
* Interactions (slash commands, button clicks) must be ACKNOWLEDGED within 3 seconds.
  /ask and /tldr call `interaction.response.defer(thinking=True)` immediately ("Bot is thinking..."),
  then run the slow agent and deliver the answer with `interaction.followup.send()`
  (follow-ups are valid for 15 minutes).
* Buttons are `DynamicItem`s whose custom_id encodes the approval id
  ("approval:approve:42"). discord.py re-creates them from the custom_id, so the
  buttons keep working even after the bot restarts (persistent components).
"""
from __future__ import annotations

import logging
import re
from typing import Any

import discord
from discord import app_commands

from .agent import Agent, AgentRequest, AgentResult
from .approvals import ApprovalService
from .config import Settings
from .db import Database

log = logging.getLogger(__name__)

STATUS_COLORS = {
    "pending_approval": discord.Color.gold(),
    "approved": discord.Color.blue(),
    "posted": discord.Color.green(),
    "rejected": discord.Color.red(),
    "failed": discord.Color.dark_red(),
}


def chunk_text(text: str, limit: int = 1990) -> list[str]:
    """Discord messages max out at 2000 characters; split on line breaks where possible."""
    text = text or "(empty response)"
    chunks: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    chunks.append(text)
    return chunks


def approval_embed(a: dict[str, Any]) -> discord.Embed:
    status = a["status"]
    embed = discord.Embed(
        title=f"📣 Announcement #{a['id']} — {status.replace('_', ' ')}",
        description=f"**{a['title']}**\n\n{a['body']}",
        color=STATUS_COLORS.get(status, discord.Color.light_grey()),
    )
    embed.add_field(name="Target", value=f"#{a['target_channel']}")
    embed.add_field(name="Requested by", value=a.get("requested_by") or "?")
    if a.get("decided_by"):
        embed.add_field(name="Decision", value=f"{status} by {a['decided_by']} via {a['decided_via']}", inline=False)
    if a.get("error"):
        embed.add_field(name="Error", value=a["error"][:1000], inline=False)
    if status == "pending_approval":
        embed.set_footer(text="Approve or reject here, or from the web dashboard.")
    return embed


def approval_view(approval_id: int) -> discord.ui.View:
    view = discord.ui.View(timeout=None)
    view.add_item(ApprovalButton("approve", approval_id))
    view.add_item(ApprovalButton("reject", approval_id))
    return view


class ApprovalButton(discord.ui.DynamicItem[discord.ui.Button],
                     template=r"approval:(?P<action>approve|reject):(?P<id>[0-9]+)"):
    def __init__(self, action: str, approval_id: int):
        approve = action == "approve"
        super().__init__(discord.ui.Button(
            label="Approve" if approve else "Reject",
            emoji="✅" if approve else "✖️",
            style=discord.ButtonStyle.success if approve else discord.ButtonStyle.danger,
            custom_id=f"approval:{action}:{approval_id}",
        ))
        self.action = action
        self.approval_id = approval_id

    @classmethod
    async def from_custom_id(cls, interaction: discord.Interaction, item: discord.ui.Button,
                             match: re.Match[str]) -> "ApprovalButton":
        return cls(match["action"], int(match["id"]))

    async def callback(self, interaction: discord.Interaction) -> None:
        bot: OpsBot = interaction.client  # type: ignore[assignment]
        if not bot.can_approve(interaction.user):
            await interaction.response.send_message(
                f"Only members with Manage Server or the '{bot.settings.approver_role}' role can decide.",
                ephemeral=True)
            return
        # Ack within 3 s (posting to Discord + DB work can take longer). defer() on a component
        # is a "deferred update": no visible thinking message, we edit the card afterwards.
        await interaction.response.defer()
        decision = await bot.approvals.decide(
            self.approval_id, approve=self.action == "approve",
            actor=interaction.user.display_name, via="discord",
        )
        await interaction.followup.send(decision.message, ephemeral=True)


class OpsBot(discord.Client):
    """The Discord client. Also implements the approvals `Publisher` protocol."""

    def __init__(self, db: Database, agent: Agent, settings: Settings):
        intents = discord.Intents.default()
        intents.message_content = True  # privileged: enable it in the Developer Portal too
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions(everyone=False, roles=False))
        self.db = db
        self.agent = agent
        self.settings = settings
        self.approvals = ApprovalService(db, publisher=self)
        self.tree = app_commands.CommandTree(self)
        self.tree.on_error = self._on_app_command_error  # type: ignore[assignment]
        self._register_commands()

    # ------------------------------------------------------------------ lifecycle
    async def setup_hook(self) -> None:
        self.add_dynamic_items(ApprovalButton)  # persistent buttons survive restarts
        if self.settings.guild_id:
            guild = discord.Object(id=self.settings.guild_id)
            self.tree.copy_global_to(guild=guild)
            synced = await self.tree.sync(guild=guild)  # instant in one server
        else:
            synced = await self.tree.sync()             # global: may take up to an hour to appear
        log.info("Synced %d slash commands", len(synced))

    async def on_ready(self) -> None:
        log.info("Logged in as %s (id=%s)", self.user, self.user.id if self.user else "?")

    def can_approve(self, user: discord.abc.User) -> bool:
        if not isinstance(user, discord.Member):
            return False
        if user.guild_permissions.manage_guild:
            return True
        return any(r.name == self.settings.approver_role for r in user.roles)

    # ------------------------------------------------------------------ @mentions
    def _is_addressed(self, message: discord.Message) -> bool:
        """True if the message @mentions the bot user OR the bot's auto-created managed role.

        Gotcha: when a bot joins a server Discord creates a role with the bot's name. Picking
        "@OpsBot" from autocomplete can insert that ROLE mention (<@&id>) instead of the user
        mention (<@id>), so checking message.mentions alone silently ignores the message.
        """
        if self.user in message.mentions:
            return True
        me = message.guild.me if message.guild else None
        return bool(me and any(r.is_bot_managed() and r in me.roles for r in message.role_mentions))

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or self.user is None:
            return
        if not self._is_addressed(message):
            if message.mentions or message.role_mentions:
                log.info("Ignored message %s: mentions someone else (content=%r)", message.id,
                          message.content[:80])
            return
        log.info("Mention from %s in #%s: %r", message.author, getattr(message.channel, "name", "?"),
                 message.content[:100])
        prompt = message.content
        for pattern in (rf"<@!?{self.user.id}>", r"<@&\d+>"):
            prompt = re.sub(pattern, "", prompt)
        prompt = prompt.strip()
        if not prompt:
            await message.reply("Hi! Ask me something, e.g. `@me summarise this channel` or `/ask`.")
            return
        async with message.channel.typing():
            result = await self.agent.run(AgentRequest(
                prompt=prompt, scope_id=str(message.channel.id), source="mention",
                user_name=message.author.display_name,
                guild_id=str(message.guild.id) if message.guild else None,
                channel_id=str(message.channel.id),
                fetch_recent=self._history_fetcher(message.channel, before=message),
            ))
        chunks = chunk_text(self._decorate(result))
        await message.reply(chunks[0], mention_author=False)
        for extra in chunks[1:]:
            await message.channel.send(extra)
        await self._send_approval_cards(message.channel, result)

    # ------------------------------------------------------------------ slash commands
    def _register_commands(self) -> None:
        @self.tree.command(name="ask", description="Ask the Ops Assistant anything (uses tools when needed).")
        @app_commands.describe(question="Your question or instruction")
        async def ask(interaction: discord.Interaction, question: str) -> None:
            await self._run_slash(interaction, question, source="slash_ask")

        @self.tree.command(name="tldr", description="Summarise the recent discussion in this channel.")
        async def tldr(interaction: discord.Interaction) -> None:
            await self._run_slash(interaction, "Summarise the recent discussion in this channel (tl;dr).",
                                  source="slash_tldr", force_tools=True)

        @self.tree.command(name="metrics", description="Inference cost & cache metrics.")
        async def metrics(interaction: discord.Interaction) -> None:
            # Pure DB read: answers in well under 3 s, so no defer needed.
            await interaction.response.send_message(embed=self._metrics_embed())

    async def _run_slash(self, interaction: discord.Interaction, prompt: str, source: str,
                         force_tools: bool = False) -> None:
        # STEP 1 — acknowledge inside Discord's 3-second window. User sees "Ops Assistant is thinking..."
        await interaction.response.defer(thinking=True)
        channel = interaction.channel
        # STEP 2 — slow work (LLM + tools). Agent.run never raises; failures come back as text.
        result = await self.agent.run(AgentRequest(
            prompt=prompt, scope_id=str(interaction.channel_id), source=source,
            user_name=interaction.user.display_name,
            guild_id=str(interaction.guild_id) if interaction.guild_id else None,
            channel_id=str(interaction.channel_id),
            fetch_recent=self._history_fetcher(channel) if channel else None,
            force_tools=force_tools,
        ))
        # STEP 3 — replace the thinking state with the answer (follow-up webhook, valid 15 min).
        header = f"> **{interaction.user.display_name}:** {prompt[:200]}\n" if source == "slash_ask" else ""
        chunks = chunk_text(header + self._decorate(result))
        for c in chunks:
            await interaction.followup.send(c)
        if channel is not None:
            await self._send_approval_cards(channel, result)

    async def _on_app_command_error(self, interaction: discord.Interaction,
                                    error: app_commands.AppCommandError) -> None:
        """Last-resort safety net so a command can never leave a dangling 'thinking...' state."""
        log.exception("Slash command failed", exc_info=error)
        text = f"⚠️ Something went wrong: {type(error).__name__}. Please try again."
        try:
            if interaction.response.is_done():
                await interaction.followup.send(text, ephemeral=True)
            else:
                await interaction.response.send_message(text, ephemeral=True)
        except discord.HTTPException:
            pass

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _decorate(result: AgentResult) -> str:
        if not result.ok:
            return f"⚠️ {result.text}"
        if result.cache_hit:
            tag = f"⚡ cache hit · {result.latency_ms} ms · $0"
        else:
            tag = (f"{result.route} · {result.model} · {result.latency_ms} ms · "
                   f"{result.prompt_tokens + result.completion_tokens} tok · ${result.cost_usd:.6f}")
        return f"{result.text}\n-# {tag}"

    def _history_fetcher(self, channel: Any, before: discord.Message | None = None):
        async def fetch(limit: int) -> list[str]:
            lines: list[str] = []
            async for m in channel.history(limit=limit, before=before):
                text = m.clean_content.strip()
                if m.attachments:
                    text += f" [{len(m.attachments)} attachment(s)]"
                if text:
                    lines.append(f"{m.author.display_name}: {text[:400]}")
            return list(reversed(lines))  # oldest first
        return fetch

    async def _send_approval_cards(self, channel: Any, result: AgentResult) -> None:
        for approval_id in result.approval_ids:
            approval = self.db.get_approval(approval_id)
            if approval is None:
                continue
            msg = await channel.send(embed=approval_embed(approval), view=approval_view(approval_id))
            self.db.update_approval(approval_id, prompt_message_id=str(msg.id), prompt_channel_id=str(channel.id))

    def _metrics_embed(self) -> discord.Embed:
        m = self.db.metrics()
        e = discord.Embed(title="📊 Ops Assistant metrics", color=discord.Color.blurple())
        e.add_field(name="Requests", value=str(m["total_requests"]))
        e.add_field(name="Cache hit rate", value=f"{m['cache_hit_rate']:.0%}")
        e.add_field(name="Tier split", value=f"simple {m['simple_count']} · strong {m['strong_count']} · "
                                            f"cache {m['cache_count']}", inline=False)
        e.add_field(name="Avg latency", value=f"{m['avg_latency_ms'] or 0:.0f} ms")
        e.add_field(name="Total cost", value=f"${m['total_cost_usd']:.6f}")
        e.add_field(name="Cost / completed task", value=f"${m['cost_per_completed_task_usd']:.6f}")
        e.add_field(name="Saved by cache", value=f"${m['cost_saved_usd']:.6f}")
        e.add_field(name="Statuses", value=f"✅ {m['completed']} · ⏳ {m['pending_approval']} · "
                                          f"✖️ {m['rejected']} · ⚠️ {m['failed']}", inline=False)
        return e

    async def _resolve_channel(self, channel_id: str) -> Any:
        cid = int(channel_id)
        return self.get_channel(cid) or await self.fetch_channel(cid)

    # ------------------------------------------------------------------ Publisher protocol
    async def post_announcement(self, approval: dict[str, Any]) -> str:
        if not approval.get("guild_id"):
            raise RuntimeError("Approval has no guild (was it requested from a DM?)")
        guild = self.get_guild(int(approval["guild_id"]))
        if guild is None:
            raise RuntimeError("Bot is not in that server")
        channel = discord.utils.get(guild.text_channels, name=approval["target_channel"])
        if channel is None:
            raise RuntimeError(f"Channel #{approval['target_channel']} not found")
        embed = discord.Embed(title=f"📣 {approval['title']}", description=approval["body"],
                              color=discord.Color.green())
        embed.set_footer(text=f"Requested by {approval['requested_by']} · approved by {approval['decided_by']}")
        msg = await channel.send(embed=embed)
        return str(msg.id)

    async def refresh_approval_card(self, approval: dict[str, Any]) -> None:
        if not approval.get("prompt_message_id"):
            return
        channel = await self._resolve_channel(approval["prompt_channel_id"])
        # view=None removes the buttons -> the Discord side is "locked" once decided anywhere.
        await channel.get_partial_message(int(approval["prompt_message_id"])).edit(
            embed=approval_embed(approval), view=None)

    async def notify_origin(self, approval: dict[str, Any]) -> None:
        # Decisions made in Discord are already visible on the card; only announce dashboard decisions.
        if approval.get("decided_via") != "dashboard" or not approval.get("origin_channel_id"):
            return
        channel = await self._resolve_channel(approval["origin_channel_id"])
        await channel.send(f"Announcement #{approval['id']} was **{approval['status']}** by "
                           f"{approval['decided_by']} from the web dashboard.")
