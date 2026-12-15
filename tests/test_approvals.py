import asyncio

from fastapi.testclient import TestClient

from app.approvals import ApprovalService
from app.dashboard import create_app


class FakePublisher:
    def __init__(self, fail=False):
        self.posts: list[int] = []
        self.refreshed: list[str] = []
        self.fail = fail

    async def post_announcement(self, approval):
        await asyncio.sleep(0.01)  # simulate network so concurrent calls interleave
        if self.fail:
            raise RuntimeError("Channel #announcements not found")
        self.posts.append(approval["id"])
        return "999"

    async def refresh_approval_card(self, approval):
        self.refreshed.append(approval["status"])

    async def notify_origin(self, approval):
        pass


def make_pending(db):
    run_id = db.create_run("mention", "announce", "g1", "c1", "ronak")
    db.update_run(run_id, status="pending_approval")
    return db.create_approval(run_id, "g1", "c1", "announcements", "Title", "Body", "ronak"), run_id


async def test_concurrent_approvals_post_exactly_once(db):
    pub = FakePublisher()
    svc = ApprovalService(db, pub)
    aid, run_id = make_pending(db)
    results = await asyncio.gather(
        svc.decide(aid, True, "alice", "discord"),
        svc.decide(aid, True, "bob", "dashboard"),
        svc.decide(aid, False, "carol", "dashboard"),
    )
    assert sum(r.changed for r in results) == 1
    assert pub.posts == [aid]
    final = db.get_approval(aid)
    assert final["status"] == "posted" and final["decided_by"] == "alice"
    assert db.get_run(run_id)["status"] == "completed"
    loser = results[1]
    assert "already" in loser.message


async def test_reject_never_posts(db):
    pub = FakePublisher()
    svc = ApprovalService(db, pub)
    aid, run_id = make_pending(db)
    d = await svc.decide(aid, False, "alice", "dashboard")
    again = await svc.decide(aid, True, "bob", "discord")
    assert d.changed and not again.changed and pub.posts == []
    assert db.get_approval(aid)["status"] == "rejected"
    assert db.get_run(run_id)["status"] == "rejected"
    assert pub.refreshed == ["rejected"]


async def test_post_failure_marks_failed(db):
    svc = ApprovalService(db, FakePublisher(fail=True))
    aid, run_id = make_pending(db)
    d = await svc.decide(aid, True, "alice", "discord")
    assert d.changed and db.get_approval(aid)["status"] == "failed"
    assert db.get_run(run_id)["status"] == "failed"


def test_dashboard_api_approve_then_conflict(db):
    pub = FakePublisher()
    svc = ApprovalService(db, pub)
    aid, _ = make_pending(db)
    client = TestClient(create_app(db, svc))

    assert [a["id"] for a in client.get("/api/approvals").json()] == [aid]
    r1 = client.post(f"/api/approvals/{aid}/approve", json={"actor": "op"})
    r2 = client.post(f"/api/approvals/{aid}/approve", json={"actor": "op"})
    assert r1.status_code == 200 and r2.status_code == 409
    assert pub.posts == [aid]
    assert client.get("/api/approvals").json() == []
    assert client.post("/api/approvals/12345/approve").status_code == 404
    m = client.get("/api/metrics").json()
    assert m["completed"] == 1
    assert client.get("/").status_code == 200
