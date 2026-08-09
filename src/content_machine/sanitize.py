"""Sanitize LLM-authored visual text before it is locked into a project.

Diffusion models latch onto any concept named in a positive prompt — even when it
is negated ("not Bugs Bunny", "no 3D depth", "never franchise lookalikes"). This
pipeline has no negative prompt (turbo backends use ConditioningZeroOut), so such
clauses must simply never appear.

This module does ONE mechanical thing: strip negation/exclusion clauses out of
positive-side text (style_prompt, director_defaults, character descriptions). It does
NOT try to recognise which characters are "known" or copyrighted — that requires world
knowledge and is the LLM's job (see POSITIVE_ONLY_RULES in llm_instructions). A static
blocklist can never be complete and risks deleting legitimate detail.
"""

from __future__ import annotations

import re

# A clause that opens with a negation, or restates the "original characters only" idea.
# The negation word must stand alone ("no 3D depth"), not open a hyphenated
# compound ("no-nonsense expression").
_EXCLUSION_CLAUSE_RE = re.compile(
    r"^(?:not|never|no)(?=\s|$)|original characters?\s+only|franchise\s+lookalike|(?:^|\b)lookalikes?\b",
    re.IGNORECASE,
)

# Split a sentence into clauses on commas and dashes, but NOT on hyphens inside words
# (so "off-white", "cel-shading", "high-collared" stay intact) and NOT on commas
# inside numbers ("1,000 lanterns").
_CLAUSE_SEP_RE = re.compile(r"\s*[—–]\s*|\s+-\s+|,(?=\s|$)")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _clean_clauses(sentence: str) -> str | None:
    trailing = sentence[-1] if sentence and sentence[-1] in ".!?" else ""
    body = sentence[:-1] if trailing else sentence
    clauses = [c.strip() for c in _CLAUSE_SEP_RE.split(body)]
    kept = [c for c in clauses if c and not _EXCLUSION_CLAUSE_RE.search(c)]
    if not kept:
        return None
    return ", ".join(kept) + (trailing or ".")


def sanitize_visual_text(text: str) -> str:
    """Remove negation/exclusion clauses so a positive prompt stays purely additive."""
    text = " ".join(str(text).split()).strip()
    if not text:
        return text
    out: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        cleaned = _clean_clauses(sentence)
        if cleaned:
            out.append(cleaned)
    return " ".join(out)


def contains_exclusions(text: str) -> bool:
    """True if the text still carries a negation/exclusion clause."""
    for sentence in _SENTENCE_SPLIT_RE.split(" ".join(str(text).split())):
        for clause in _CLAUSE_SEP_RE.split(sentence):
            if clause.strip() and _EXCLUSION_CLAUSE_RE.search(clause.strip()):
                return True
    return False
