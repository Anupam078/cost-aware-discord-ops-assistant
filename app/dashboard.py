"""FastAPI control-plane API + single-page dashboard.

Runs in the SAME process and event loop as the Discord bot, so an Approve click here
calls exactly the same ApprovalService.decide() as a Discord button click, and can
post to Discord directly.

Endpoints
---------
GET  /                         dashboard page (static HTML + vanilla JS, polls every 2 s)
GET  /api/health               bot connection status
GET  /api/metrics              aggregate inference & cost metrics
GET  /api/runs?limit=50        recent agent runs (telemetry)
GET  /api/approvals?status=    approval queue (default: pending_approval)
POST /api/approvals/{id}/approve|reject   decide from the dashboard (idempotent)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .approvals import ApprovalService
from .db import Database

STATIC = Path(__file__).parent / "static"


class DecisionBody(BaseModel):
    actor: str = "dashboard-operator"


def create_app(db: Database, approvals: ApprovalService,
               bot_status: Callable[[], dict[str, Any]] = lambda: {"connected": False}) -> FastAPI:
    app = FastAPI(title="Ops Assistant Control Plane")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "bot": bot_status()}

    @app.get("/api/metrics")
    async def metrics() -> dict[str, Any]:
        return db.metrics()

    @app.get("/api/runs")
    async def runs(limit: int = 50) -> list[dict[str, Any]]:
        return db.list_runs(min(max(limit, 1), 200))

    @app.get("/api/approvals")
    async def list_approvals(status: str | None = "pending_approval") -> list[dict[str, Any]]:
        return db.list_approvals(status if status and status != "all" else None)

    async def _decide(approval_id: int, approve: bool, body: DecisionBody | None) -> dict[str, Any]:
        actor = (body.actor if body else "dashboard-operator") or "dashboard-operator"
        decision = await approvals.decide(approval_id, approve=approve, actor=actor, via="dashboard")
        if decision.approval is None:
            raise HTTPException(404, decision.message)
        if not decision.changed:
            # 409 Conflict: someone (Discord or another tab) already decided. Not an error for the UI.
            raise HTTPException(409, decision.message)
        return {"message": decision.message, "approval": decision.approval}

    @app.post("/api/approvals/{approval_id}/approve")
    async def approve(approval_id: int, body: DecisionBody | None = None) -> dict[str, Any]:
        return await _decide(approval_id, True, body)

    @app.post("/api/approvals/{approval_id}/reject")
    async def reject(approval_id: int, body: DecisionBody | None = None) -> dict[str, Any]:
        return await _decide(approval_id, False, body)

    return app
