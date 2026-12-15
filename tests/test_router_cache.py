from app.cache import cache_key, is_context_dependent, normalise
from app.router import route_prompt


def test_simple_queries_go_to_cheap_tier():
    for p in ["hi", "What is a REST API?", "what does HTTP 404 mean?"]:
        r = route_prompt(p)
        assert r.tier == "simple" and not r.needs_tools, p


def test_tool_intents_go_to_strong_with_tools():
    assert route_prompt("can you summarize this channel?").suggested_tools == ("read_recent_messages",)
    assert route_prompt("tl;dr please").needs_tools
    assert "manage_notes" in route_prompt("remember that deploy freeze is Friday").suggested_tools
    assert "post_announcement" in route_prompt("announce the release to the team").suggested_tools
    assert route_prompt("announce the release").tier == "strong"


def test_complex_and_long_prompts_go_strong_without_tools():
    r = route_prompt("Compare Postgres and MongoDB for our analytics workload")
    assert r.tier == "strong" and not r.needs_tools
    assert route_prompt("x " * 200).tier == "strong"
    assert route_prompt("fix ```print(1)```").tier == "strong"


def test_cache_key_is_exact_match_after_light_normalisation():
    assert normalise("  What is   REST? ") == "what is rest?"
    assert cache_key("simple", "What is REST?") == cache_key("simple", "  what is  rest? ")
    assert cache_key("simple", "What is REST?") != cache_key("simple", "What is REST")
    assert cache_key("simple", "q") != cache_key("strong", "q")


def test_follow_ups_are_not_cacheable():
    assert is_context_dependent("explain that again")
    assert is_context_dependent("and in Java?")
    assert not is_context_dependent("What is a REST API?")
