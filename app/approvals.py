"""Human-in-the-loop approval service, shared by Discord buttons AND the web dashboard.

Both interfaces call the SAME method: `ApprovalService.decide()`. Idempotency comes from
`Database.claim_approval()`, a single conditional UPDATE:

    UPDATE approvals SET status='approved' ... WHERE id=? AND status='pending_approval'

Only the first caller changes a row (rowcount == 1) and goes on to post the
announcement. Every later caller (second click, the other interface, a double
submit) gets rowcount == 0 and just receives the current state. So the announcement
can never be posted twice, and whichever interface acts first "locks" the other.

After a decision, the service refreshes the Discord approval card (buttons removed,
status shown). The dashboard polls the API, so both views converge within ~2 seconds.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

from .db import Database

log = logging.getLogger(__name__)


class Publisher(Protocol):
    """Implemented by the Discord bot. Kept abstract so the service is testable."""

    async def post_announcement(self, approval: dict[str, Any]) -> str: ...      # returns posted message id
    async def refresh_approval_card(self, approval: dict[str, Any]) -> None: ...
    async def notify_origin(self, approval: dict[str, Any]) -> None: ...


@dataclass
class Decision:
    changed: bool          # True only for the caller that actually made the decision
    approval: dict[str, Any] | None
    message: str


class ApprovalService:
    def __init__(self, db: Database, publisher: Publisher | None = None):
        self.db = db
        self.publisher = publisher

    async def decide(self, approval_id: int, approve: bool, actor: str, via: str) -> Decision:
        current = self.db.get_approval(approval_id)
        if current is None:
            return Decision(False, None, f"Approval #{approval_id} not found.")

        new_status = "approved" if approve else "rejected"
        if not self.db.claim_approval(approval_id, new_status, actor, via):
            current = self.db.get_approval(approval_id)
            return Decision(
                False, current,
                f"Approval #{approval_id} was already {current['status']} by "
                f"{current['decided_by']} via {current['decided_via']}.",
            )

        # We won the claim -> we are the only one allowed to act on it.
        if approve:
            try:
                if self.publisher is None:
                    raise RuntimeError("Discord bot is not connected")
                msg_id = await self.publisher.post_announcement(self.db.get_approval(approval_id))
                self.db.update_approval(approval_id, status="posted", posted_message_id=str(msg_id))
                self._set_run_status(current, "completed")
                message = f"Approved by {actor} via {via}; announcement posted to #{current['target_channel']}."
            except Exception as e:  # noqa: BLE001
                log.exception("Posting announcement %s failed", approval_id)
                self.db.update_approval(approval_id, status="failed", error=f"{type(e).__name__}: {e}"[:500])
                self._set_run_status(current, "failed", error=f"post_announcement failed: {e}")
                message = f"Approved, but posting failed: {e}"
        else:
            self._set_run_status(current, "rejected")
            message = f"Rejected by {actor} via {via}. Nothing was posted."

        final = self.db.get_approval(approval_id)
        await self._sync_discord(final)
        return Decision(True, final, message)

    def _set_run_status(self, approval: dict[str, Any], status: str, error: str | None = None) -> None:
        if approval.get("run_id"):
            fields: dict[str, Any] = {"status": status}
            if error:
                fields["error"] = error[:500]
            self.db.update_run(approval["run_id"], **fields)

    async def _sync_discord(self, approval: dict[str, Any]) -> None:
        """Best effort: a failure to edit the card must not undo the decision."""
        if self.publisher is None:
            return
        for step in (self.publisher.refresh_approval_card, self.publisher.notify_origin):
            try:
                await step(approval)
            except Exception:  # noqa: BLE001
                log.exception("Discord sync step %s failed for approval %s", step.__name__, approval["id"])
