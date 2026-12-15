from conftest import tool_call

from app.agent import AgentRequest
from app.llm import LLMError


def req(prompt, **kw):
    base = dict(prompt=prompt, scope_id="chan-1", source="mention", user_name="ronak", guild_id="g1",
                channel_id="chan-1")
    base.update(kw)
    return AgentRequest(**base)


async def test_simple_query_then_cache_hit(make_agent, db):
    agent, llm = make_agent(["REST is an architectural style."])
    first = await agent.run(req("What is a REST API?"))
    second = await agent.run(req("what is a  REST API?"))

    assert first.route == "simple" and not first.cache_hit and first.cost_usd > 0
    assert second.cache_hit and second.route == "cache" and second.cost_usd == 0
    assert second.text == first.text
    assert len(llm.calls) == 1, "second identical prompt must not call the model"
    run2 = db.get_run(second.run_id)
    assert run2["cache_hit"] == 1 and run2["cost_saved_usd"] == first.cost_usd
    m = db.metrics()
    assert m["total_requests"] == 2 and m["cache_hit_rate"] == 0.5


async def test_memory_is_sent_on_follow_up(make_agent):
    agent, llm = make_agent(["Paris.", "About 2.1 million people."])
    await agent.run(req("What is the capital of France?"))
    await agent.run(req("how many people live there?"))
    sent = [m["content"] for m in llm.calls[1]["messages"]]
    assert any("capital of France" in c for c in sent) and "Paris." in sent


async def test_memory_is_per_channel(make_agent):
    agent, llm = make_agent(["A", "B"])
    await agent.run(req("first question here", scope_id="chan-1"))
    await agent.run(req("second question here", scope_id="chan-2"))
    sent = " ".join(m["content"] for m in llm.calls[1]["messages"])
    assert "first question" not in sent


async def test_notes_tool_loop(make_agent, db):
    agent, llm = make_agent([
        tool_call("manage_notes", '{"action": "save", "content": "deploy freeze Friday"}'),
        "Saved your note.",
    ])
    res = await agent.run(req("remember: deploy freeze Friday"))
    assert res.status == "completed" and res.tools_used == ["manage_notes"]
    assert llm.calls[0]["tools"] is not None and llm.calls[0]["tier"] == "strong"
    tool_msg = llm.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "Saved note #1" in tool_msg["content"]
    assert db.search_notes("g1", "deploy")[0]["content"] == "deploy freeze Friday"
    # tool answers are never cached
    agent.llm.script = [tool_call("manage_notes", '{"action": "save", "content": "x y z"}'), "ok"]
    again = await agent.run(req("remember: deploy freeze Friday"))
    assert not again.cache_hit


async def test_summary_uses_read_recent_messages(make_agent):
    async def fake_history(limit):
        return ["alice: ship v2 on Monday", "bob: tests are flaky"]

    agent, llm = make_agent([tool_call("read_recent_messages", '{"limit": 15}'), "Summary: ship Monday."])
    res = await agent.run(req("summarise this channel", fetch_recent=fake_history))
    assert res.status == "completed"
    assert "ship v2 on Monday" in llm.calls[1]["messages"][-1]["content"]


async def test_post_announcement_creates_pending_approval(make_agent, db):
    agent, _ = make_agent([
        tool_call("post_announcement", '{"title": "v2 shipped", "body": "Release is live"}'),
        "Queued for approval.",
    ])
    res = await agent.run(req("announce that v2 shipped"))
    assert res.status == "pending_approval" and len(res.approval_ids) == 1
    a = db.get_approval(res.approval_ids[0])
    assert a["status"] == "pending_approval" and a["target_channel"] == "announcements"
    assert db.get_run(res.run_id)["status"] == "pending_approval"


async def test_duplicate_announcement_calls_are_collapsed(make_agent, db):
    agent, _ = make_agent([
        tool_call("post_announcement", '{"title": "a", "body": "b"}', "c1"),
        tool_call("post_announcement", '{"title": "a", "body": "b"}', "c2"),
        "done",
    ])
    res = await agent.run(req("announce it"))
    assert len(res.approval_ids) == 1 and len(db.list_approvals()) == 1


async def test_bad_tool_arguments_are_returned_to_model(make_agent):
    agent, llm = make_agent([tool_call("manage_notes", "not json"), "Sorry, try again."])
    res = await agent.run(req("save a note"))
    assert res.ok and "invalid arguments" in llm.calls[1]["messages"][-1]["content"]


async def test_model_failure_is_graceful_and_preserves_memory(make_agent, db):
    agent, _ = make_agent(["Paris.", LLMError("timed out after 30s")])
    await agent.run(req("What is the capital of France?"))
    before = db.recent_messages("chan-1", 10)
    res = await agent.run(req("Tell me a different fact about Italy"))
    assert not res.ok and res.status == "failed" and "try again" in res.text
    assert db.get_run(res.run_id)["status"] == "failed"
    assert "timed out" in db.get_run(res.run_id)["error"]
    assert db.recent_messages("chan-1", 10) == before


async def test_tool_loop_is_bounded(make_agent, settings):
    script = [tool_call("manage_notes", '{"action": "search", "content": "x"}', f"c{i}")
              for i in range(settings.max_tool_iterations)] + ["final"]
    agent, llm = make_agent(script)
    res = await agent.run(req("search notes for x"))
    assert res.text == "final" and llm.calls[-1]["tools"] is None


async def test_unrouted_baseline_always_uses_strong(make_agent):
    agent, llm = make_agent(["hi"])
    res = await agent.run(req("hi", routing=False, use_cache=False))
    assert res.route == "strong" and llm.calls[0]["tier"] == "strong"
