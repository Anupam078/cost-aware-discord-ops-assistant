"""Exact-match response cache.

Key = sha256(tier + "|" + normalised prompt). "Normalised" only trims outer
whitespace, collapses inner whitespace and lower-cases, so
"What is REST?" and "what is  rest? " share an entry, but any real wording change
is a miss (that's what "exact match" means; a semantic cache would use embeddings).

What is cached: only stateless answers (no tools were used). Tool answers depend
on live data (channel messages, notes, approvals) and must never be replayed.
"""
from __future__ import annotations

import hashlib
import re


def normalise(prompt: str) -> str:
    return re.sub(r"\s+", " ", prompt.strip()).lower()


_FOLLOW_UP = re.compile(
    r"\b(it|that|this|those|these|them|above|previous|earlier|again|more|continue|same|you said|"
    r"what about|and (in|for|with))\b"
)


def is_context_dependent(prompt: str) -> bool:
    """Short prompts that point back at earlier turns ("explain that again", "and in Java?")
    mean different things in different conversations, so we must not serve them from a
    global cache. Long, self-contained questions are fine to cache."""
    text = normalise(prompt)
    return len(text.split()) <= 12 and bool(_FOLLOW_UP.search(text))


def cache_key(tier: str, prompt: str) -> str:
    return hashlib.sha256(f"{tier}|{normalise(prompt)}".encode("utf-8")).hexdigest()
