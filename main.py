"""Entry point: runs the Discord bot AND the web dashboard in one process / one event loop.

Why one process? The bot and the dashboard share the same SQLite database and the same
ApprovalService object, so an approval from either side goes through identical code,
and the dashboard can post to Discord directly through the live bot connection.

Usage:  python main.py
"""
from __future__ import annotations

import asyncio
import logging
import sys

import uvicorn

try:
    # Verify HTTPS with the operating system's certificate store instead of Python's bundled one.
    # Needed on networks/companies that install their own root CA (e.g. firewall TLS inspection).
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

from app.agent import Agent
from app.bot import OpsBot
from app.config import settings
from app.dashboard import create_app
from app.db import Database
from app.llm import GroqLLM, LLMError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
log = logging.getLogger("main")


async def main() -> None:
    try:
        llm = GroqLLM(settings)
    except LLMError as e:
        sys.exit(f"Config error: {e}. Copy .env.example to .env and fill it in.")

    db = Database(settings.db_path)
    agent = Agent(db, llm, settings)
    bot = OpsBot(db, agent, settings)

    def bot_status() -> dict:
        return {"connected": bot.is_ready() and not bot.is_closed(),
                "user": str(bot.user) if bot.user else None,
                "latency_ms": round(bot.latency * 1000) if bot.is_ready() else None}

    app = create_app(db, bot.approvals, bot_status)
    server = uvicorn.Server(uvicorn.Config(app, host=settings.dashboard_host, port=settings.dashboard_port,
                                           log_level="warning"))
    log.info("Dashboard on http://%s:%s", settings.dashboard_host, settings.dashboard_port)

    tasks = [asyncio.create_task(server.serve(), name="dashboard")]
    if settings.discord_token:
        tasks.append(asyncio.create_task(bot.start(settings.discord_token), name="discord"))
    else:
        log.warning("DISCORD_TOKEN not set: running dashboard only.")

    # If either side stops (Ctrl+C, bad token ...), shut the other down too.
    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for t in done:
        exc = t.exception()
        if exc:
            log.error("%s stopped: %r", t.get_name(), exc)
            if "CERTIFICATE_VERIFY_FAILED" in repr(exc) or "Certificate" in type(exc).__name__:
                log.error(
                    "HTTPS to Discord is being intercepted (often a college/office firewall doing TLS "
                    "inspection). Use another network (e.g. phone hotspot) or install your network's root "
                    "CA certificate in Windows. See README > Troubleshooting.")
    # Graceful shutdown: ask uvicorn to exit and let both tasks finish (no CancelledError tracebacks).
    server.should_exit = True
    if not bot.is_closed():
        await bot.close()
    await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
