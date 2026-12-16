# Cost-Aware Discord Ops Assistant + Control Dashboard

A Discord bot for a remote engineering team. It answers questions, summarises channel discussions, saves and searches team notes, and drafts announcements that a human must approve. A web dashboard shows inference cost, latency, cache efficiency and run history, and lets an operator approve or reject pending announcements in real time.

**🎥 Demo walkthrough (3–4 min):** [Watch on Google Drive](https://drive.google.com/file/d/1gc2U87hszqG5DBC5pUsjCCLHGvfAG6dl/view?usp=sharing)

**Stack:** Python 3.11+ · `discord.py` 2.x · Groq API (OpenAI gpt-oss-20b + gpt-oss-120b) · FastAPI + Uvicorn · SQLite · vanilla HTML/JS dashboard

---

## Features

| Requirement | Where |
|---|---|
| `@mention` replies in channels & threads | `app/bot.py` → `on_message` |
| Slash commands `/ask`, `/tldr`, `/metrics` | `app/bot.py` → `_register_commands` |
| Deferred replies (3-second rule) | `app/bot.py` → `_run_slash` (`defer(thinking=True)` → `followup.send`) |
| Per-channel / per-thread memory (SQLite) | `app/db.py` `messages` table, keyed by channel/thread id |
| Two-tier routing (gpt-oss-20b ↔ gpt-oss-120b) | `app/router.py` |
| Exact-match cache | `app/cache.py` + `cache` table |
| Per-request telemetry | `runs` table, written by `app/agent.py` |
| Tools: read messages, notes, post announcement | `app/tools.py` |
| Approval gate with Discord buttons + dashboard | `app/approvals.py`, `ApprovalButton` in `app/bot.py`, `app/dashboard.py` |
| Dashboard: metrics, runs, approval queue | `app/dashboard.py`, `app/static/index.html` |
| Graceful errors (timeouts, tool failures) | `Agent.run` never raises; `execute_tool` returns errors to the model |

---

## Setup

### 1. Create the Discord bot
1. Go to <https://discord.com/developers/applications> → **New Application**.
2. **Bot** tab → **Reset Token** → copy it into `DISCORD_TOKEN`.
3. Same tab → enable **Message Content Intent**. The bot needs it to read @mentions and channel history.
4. **OAuth2 → URL Generator**: scopes `bot` + `applications.commands`. Bot permissions: *View Channels, Send Messages, Send Messages in Threads, Read Message History, Embed Links*. Open the generated URL and add the bot to your private test server.
5. In the server, create a text channel named `announcements` (or set `ANNOUNCEMENT_CHANNEL`).
6. Enable *User Settings → Advanced → Developer Mode*, right-click the server icon → **Copy Server ID** → `DISCORD_GUILD_ID`. Slash commands then sync instantly.

### 2. Get a Groq key
Create a free key at <https://console.groq.com/keys> and put it in `GROQ_API_KEY`.

### 3. Install & run
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then fill in DISCORD_TOKEN, DISCORD_GUILD_ID, GROQ_API_KEY
python main.py
```
This one command starts **both** the bot and the dashboard at <http://127.0.0.1:8000>.

### 4. Try it
- `@OpsBot what is a REST API?`, then send the same message again. The second reply is tagged `⚡ cache hit · $0`.
- `/tldr` summarises the last 15 messages in the channel.
- `@OpsBot remember that the deploy freeze starts Friday`, then `@OpsBot search notes for deploy`.
- `@OpsBot announce that v2.0 is live` creates an approval card with ✅/✖️ buttons. Approve it in Discord **or** on the dashboard.
- `/metrics` shows a cost and cache summary.

### Tests
```bash
pytest -q
```
The tests use a scripted fake LLM, so no keys or network are needed. They cover routing, caching, memory isolation, the tool loop, graceful failures, and concurrent approvals that must post exactly once.

---

## Architecture

```
Discord (Gateway websocket)                       Browser
   │ @mention / slash / button                       │ polls /api/* every 2 s, POST approve/reject
   ▼                                                 ▼
┌─────────────────────────── one Python process, one asyncio loop ───────────────────────────┐
│  OpsBot (discord.py)                         FastAPI dashboard (uvicorn)                    │
│     │                                            │                                          │
│     ▼                                            │                                          │
│  Agent.run ── router ── cache ── Groq LLM ◄─► tools (read msgs · notes · post_announcement) │
│     │                                            │                                          │
│     └──────────────► ApprovalService.decide() ◄──┘   (same object for both interfaces)     │
│                               │                                                             │
│                      SQLite: messages · notes · cache · runs · approvals                    │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

**Request lifecycle (`Agent.run`):** create a `runs` row (status `running`) → route → exact-match cache lookup → model call, with up to 4 tool rounds → save memory → write cache → finalise telemetry (`completed` / `pending_approval` / `failed`).

## Architecture & Cost Note

### Discord's 3-second interaction limit
Discord drops a slash command or button interaction that isn't acknowledged within 3 seconds, and an LLM call can take 1–10 seconds. So `/ask` and `/tldr` call `interaction.response.defer(thinking=True)` as their **first line**. The user immediately sees "Ops Assistant is thinking…". The agent then runs, and the answer is delivered with `interaction.followup.send()`, which stays valid for 15 minutes. Approval buttons call `interaction.response.defer()` (a silent deferred update) before doing any DB or Discord work. `/metrics` is a pure DB read, so it replies directly. Nothing can leave a dangling thinking state:
- `Agent.run` never raises. Every failure becomes a `failed` run plus a friendly message.
- The LLM call has a hard `asyncio.wait_for` timeout (`LLM_TIMEOUT_SECONDS`), and each tool has its own timeout.
- A `CommandTree.on_error` handler sends a follow-up if anything else goes wrong.

@mentions aren't interactions and have no 3-second rule; the bot shows a typing indicator while it works.

### Shared, idempotent approval state
`post_announcement` never posts. It inserts an `approvals` row with status `pending_approval`, and the bot renders a card with Approve/Reject buttons. Both the Discord buttons and the dashboard's `POST /api/approvals/{id}/approve|reject` call the **same** `ApprovalService.decide()`, which starts with one atomic, conditional SQL statement:

```sql
UPDATE approvals SET status='approved', decided_by=?, decided_via=?
WHERE id=? AND status='pending_approval'
```

Only the caller whose update changes a row (`rowcount == 1`) goes on to post. Every other caller (a double click, the other interface, a second tab) gets `rowcount == 0` and is told who already decided. The dashboard returns HTTP 409 in that case. **A duplicate post is therefore impossible.** After deciding, the service edits the Discord card (buttons removed, status shown), so Discord is locked. The dashboard polls every 2 s, so it converges too. A test fires three concurrent decisions and asserts exactly one post. The buttons are `discord.ui.DynamicItem`s whose `custom_id` encodes the approval id (`approval:approve:42`), so they keep working after a bot restart.

### Routing thresholds
The router (`app/router.py`) is rule-based. It needs no extra LLM call, so it costs $0 and adds about 0 ms:

| Rule (first match wins) | Tier | Tools |
|---|---|---|
| Tool-intent keywords: *summarise, tl;dr, recap, note, remember, announce, post an update…* | strong (120B) | yes |
| Reasoning keywords: *compare, design, analyse, debug, step by step, trade-offs…* | strong | no |
| Prompt > `ROUTE_LONG_PROMPT_CHARS` (280) or contains a code block | strong | no |
| Everything else (greetings, short factual questions) | simple (20B) | no |

**Caching policy:** the key is `sha256(tier | normalised prompt)`, where normalisation means trim, collapse whitespace and lower-case. Only **stateless** answers are cached. Tool answers depend on live data and are never cached. Short follow-ups that refer back to earlier turns ("explain *that* again") skip the cache, because the same words mean different things in different conversations. The TTL is 24 h.

### Cost & latency comparison

Prices used (USD per 1M input/output tokens, from console.groq.com/docs/models): gpt-oss-20b = $0.17 / $0.36, gpt-oss-120b = $0.33 / $0.71, so the strong tier costs about 2× per token. It also tends to write longer answers, and tool rounds multiply its calls. Each prompt was sent three ways: **unrouted** (always 120B with tools, no cache), **routed (1st call)**, and **routed (repeat)**.

<!-- generated by `python scripts/benchmark.py` -> docs/benchmark_results.md (live Groq run, 2026-12-16) -->
Models: simple = `openai/gpt-oss-20b`, strong = `openai/gpt-oss-120b`

| Prompt | Unrouted (always strong, no cache) | Routed (1st call) | Routed (repeat) |
|---|---|---|---|
| What is a REST API? | strong · 1085 ms · $0.000313 | simple · 693 ms · $0.000127 | cache · 4 ms · $0.000000 ⚡ |
| hi! what's the difference between a process and a thread? | strong · 877 ms · $0.000295 | simple · 652 ms · $0.000088 | cache · 3 ms · $0.000000 ⚡ |
| Compare Postgres and MongoDB for an analytics workload in 5 bullets | strong · 3632 ms · $0.000433 | strong · 1066 ms · $0.000333 | cache · 3 ms · $0.000000 ⚡ |
| remember that the deploy freeze starts Friday | strong · 715 ms · $0.000364 | strong · 935 ms · $0.000364 | strong · 755 ms · $0.000361 |

**Each prompt asked twice:** unrouted $0.002810 / 12618 ms total vs routed+cached $0.001274 / 4111 ms total → **55% cheaper**.

**How to read it:**
- **Simple prompts** cost about 60–70% less on the 20B tier and answer faster.
- **Every cacheable repeat** returns in about 3 ms for $0.
- **The note prompt** uses a tool, so it's correctly *never* cached (notes are live data) and always runs on the strong tier.
- **Latency varies run to run.** The two strong-tier "Compare" calls (3.6 s vs 1.1 s) use the same model; the difference is Groq queueing noise, not routing.
- **Re-generate** with `python scripts/benchmark.py`.

---

## Project structure
```
main.py                 starts bot + dashboard in one event loop
app/config.py           all settings from .env (models, prices, thresholds)
app/db.py               SQLite schema + queries (memory, notes, cache, runs, approvals)
app/llm.py              Groq client: timeout, error normalisation, cost from token usage
app/router.py           two-tier routing rules
app/cache.py            exact-match cache key + follow-up detection
app/tools.py            tool JSON schemas + implementations + safe executor
app/agent.py            the agent harness (route → cache → model/tool loop → telemetry)
app/approvals.py        idempotent approval service shared by Discord and dashboard
app/bot.py              Discord client: mentions, slash commands, buttons, publisher
app/dashboard.py        FastAPI API
app/static/index.html   dashboard SPA (vanilla JS, polling)
scripts/benchmark.py    cost/latency comparison table
tests/                  pytest suite (fake LLM, no network)
```

## Troubleshooting
| Symptom | Cause / fix |
|---|---|
| `CERTIFICATE_VERIFY_FAILED … unable to get local issuer certificate` for discord.com | A firewall on your network (e.g. Fortinet/FortiGate on campus or office Wi‑Fi) is intercepting TLS and re-signing it with its own CA. Switch networks (a phone hotspot works), or install the network's root CA into the Windows certificate store. The app uses `truststore`, so Python then trusts whatever Windows trusts. Never disable TLS verification. |
| Bot can't read messages / summaries are empty | Enable **Message Content Intent** in the Developer Portal → Bot |
| Slash commands don't show up | Set `DISCORD_GUILD_ID`, restart, and press Ctrl+R in Discord |
| `Improper token has been passed` | Reset the bot token and paste it again into `.env` |

## Limitations / next steps
- The dashboard has no authentication. It binds to `127.0.0.1` by default; production would add SSO or a token.
- It uses polling instead of WebSockets/SSE. That's simple and robust; SSE would cut the 2 s lag.
- The router is keyword-based. A next step is a tiny classifier, or letting the 20B model escalate when unsure.
- The cache is exact-match. A semantic cache (embeddings plus a similarity threshold) would raise the hit rate.
- SQLite has a single writer. Postgres would allow running the bot and dashboard as separate services; the conditional-UPDATE approval logic works unchanged there.
