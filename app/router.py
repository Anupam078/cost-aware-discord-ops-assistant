"""Two-tier model router.

A deterministic, rule-based router (no extra LLM call, so routing itself costs
$0 and ~0 ms). It decides whether a prompt goes to the cheap/fast tier or the
strong tier, and whether tools are needed.

Rules (first match wins):
1. Tool intent keywords (summarize, note, announce ...)  -> strong + tools
2. Reasoning / heavy-work keywords (explain in detail, compare, design ...) -> strong
3. Long prompt (> ROUTE_LONG_PROMPT_CHARS) or code block -> strong
4. Everything else (greetings, short factual questions) -> simple
"""
from __future__ import annotations

import re
from dataclasses import dataclass

TOOL_PATTERNS = {
    "read_recent_messages": r"\b(summari[sz]e|summary|tl;?dr|recap|catch me up|what did (we|i|they) (say|discuss)|"
                            r"discussion|conversation so far|what happened)\b",
    "manage_notes": r"\b(note|notes|remember|save this|jot|search notes|look up)\b",
    "post_announcement": r"\b(announce|announcement|post (an |a )?(update|message)|broadcast|notify (the )?team)\b",
}

COMPLEX_PATTERNS = (
    r"\b(explain (in detail|step by step|thoroughly)|step[- ]by[- ]step|compare|contrast|trade-?offs?|"
    r"design|architecture|analy[sz]e|debug|refactor|write (a |an )?(plan|proposal|report|email|function|script)|"
    r"pros and cons|why does|root cause)\b"
)


@dataclass(frozen=True)
class Route:
    tier: str               # "simple" | "strong"
    needs_tools: bool
    reason: str
    suggested_tools: tuple[str, ...] = ()


def route_prompt(prompt: str, long_threshold: int = 280) -> Route:
    text = prompt.lower()

    tools = tuple(name for name, pat in TOOL_PATTERNS.items() if re.search(pat, text))
    if tools:
        return Route("strong", True, f"tool intent: {', '.join(tools)}", tools)

    if re.search(COMPLEX_PATTERNS, text):
        return Route("strong", False, "complex reasoning keywords")

    if len(prompt) > long_threshold:
        return Route("strong", False, f"long prompt ({len(prompt)} > {long_threshold} chars)")

    if "```" in prompt:
        return Route("strong", False, "contains code block")

    return Route("simple", False, "short / simple query")
