"""Cost & latency comparison for the README: unrouted vs routed vs cached.

For each sample prompt it runs the real agent against Groq three ways:
  1. Unrouted baseline  - always the strong model, tools offered, no cache
  2. Routed (cold)      - router picks the tier, cache empty
  3. Routed (repeat)    - same prompt again -> exact-match cache hit if cacheable

Usage:  python scripts/benchmark.py        (needs GROQ_API_KEY in .env)
Writes: docs/benchmark_results.md and prints the table.
"""
from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

from app.agent import Agent, AgentRequest  # noqa: E402
from app.config import settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.llm import GroqLLM  # noqa: E402

PROMPTS = [
    "What is a REST API?",
    "hi! what's the difference between a process and a thread?",
    "Compare Postgres and MongoDB for an analytics workload in 5 bullets",
    "remember that the deploy freeze starts Friday",
]


def fmt(r) -> str:
    return f"{r.route} · {r.latency_ms} ms · ${r.cost_usd:.6f}" + (" ⚡" if r.cache_hit else "")


async def main() -> None:
    db_path = ROOT / "data" / "benchmark.db"
    db_path.parent.mkdir(exist_ok=True)
    if db_path.exists():
        os.remove(db_path)
    db = Database(str(db_path))
    agent = Agent(db, GroqLLM(settings), settings)

    def request(prompt: str, **kw) -> AgentRequest:
        # fresh scope per call so conversation memory doesn't skew token counts
        return AgentRequest(prompt=prompt, scope_id=f"bench-{uuid.uuid4()}", source="benchmark",
                            user_name="benchmark", guild_id="bench", channel_id="bench", **kw)

    rows = []
    totals = {"unrouted": 0.0, "routed": 0.0, "u_ms": 0, "r_ms": 0}
    for p in PROMPTS:
        unrouted = await agent.run(request(p, routing=False, use_cache=False))
        cold = await agent.run(request(p))
        warm = await agent.run(request(p))
        rows.append((p, unrouted, cold, warm))
        totals["unrouted"] += unrouted.cost_usd * 2          # baseline pays twice for the repeat
        totals["routed"] += cold.cost_usd + warm.cost_usd
        totals["u_ms"] += unrouted.latency_ms * 2
        totals["r_ms"] += cold.latency_ms + warm.latency_ms

    lines = [
        f"Models: simple = `{settings.simple_tier.model}`, strong = `{settings.strong_tier.model}`",
        "",
        "| Prompt | Unrouted (always strong, no cache) | Routed (1st call) | Routed (repeat) |",
        "|---|---|---|---|",
    ]
    for p, u, c, w in rows:
        lines.append(f"| {p} | {fmt(u)} | {fmt(c)} | {fmt(w)} |")
    saving = 1 - totals["routed"] / totals["unrouted"] if totals["unrouted"] else 0
    lines += [
        "",
        f"**Each prompt asked twice:** unrouted ${totals['unrouted']:.6f} / {totals['u_ms']} ms total vs "
        f"routed+cached ${totals['routed']:.6f} / {totals['r_ms']} ms total "
        f"→ **{saving:.0%} cheaper**.",
    ]
    out = "\n".join(lines)
    print(out)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "benchmark_results.md").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
