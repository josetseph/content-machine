"""A confident attribution is still checked.

ModernBookNLP returns a name for every quote, so the LLM pass was skipped
whenever it was confident — the code said "nothing for the LLM to do" — and a
confident mistake was never looked at. One run split

    "Yes," answered the Fox. "But they might not have heard the news yet."

and gave the second half to the Cock, so one character spoke the other's line
in the other's voice. The tag names the speaker; nothing was reading it.
"""

from __future__ import annotations

import inspect

from content_machine import dialogue_planner
from content_machine.dialogue_planner import QuoteSpan, verify_speakers_llm

SCRIPT = '"Wait!" cried the Cock. "Yes," answered the Fox. "But they might not have heard."'


def _spans():
    out, cursor = [], 0
    for core in ("Wait!", "Yes,", "But they might not have heard."):
        i = SCRIPT.find(core, cursor)
        out.append(QuoteSpan(start=i, end=i + len(core), text=core))
        cursor = i + len(core)
    return out


def test_a_full_seed_list_is_verified_not_trusted():
    """The early return said 'nothing for the LLM to do' and skipped the check."""
    src = inspect.getsource(dialogue_planner.plan_dialogue_from_quotes)
    assert "verify_speakers_llm" in src, (
        "a complete seed list must still be checked against the text"
    )


def test_the_check_is_given_the_text_around_each_quote():
    """The attribution tag is the evidence and it lives outside the quote."""
    src = inspect.getsource(verify_speakers_llm)
    for field in ("before", "after", "proposed_speaker"):
        assert f'"{field}"' in src, f"the model needs {field} to judge"


def test_a_failed_check_keeps_the_seeds(monkeypatch):
    """A checker that cannot run must not take the attribution down with it."""
    class _Boom:
        def complete_json(self, *a, **k):
            raise RuntimeError("no model")

    monkeypatch.setattr(dialogue_planner, "LLMClient", lambda: _Boom())
    proposed = ["The Cock", "The Fox", "The Cock"]
    assert verify_speakers_llm(SCRIPT, _spans(), proposed,
                               known=["The Cock", "The Fox"]) == proposed


def test_only_named_corrections_are_applied(monkeypatch):
    class _Fake:
        def complete_json(self, *a, **k):
            return {"corrections": {"2": "The Fox", "9": "Nobody", "x": "The Cock"}}

    monkeypatch.setattr(dialogue_planner, "LLMClient", lambda: _Fake())
    out = verify_speakers_llm(SCRIPT, _spans(), ["The Cock", "The Fox", "The Cock"],
                              known=["The Cock", "The Fox"])
    assert out == ["The Cock", "The Fox", "The Fox"], out


def test_an_empty_correction_set_changes_nothing(monkeypatch):
    """Silence is agreement: a proposal the model cannot disprove stays."""
    class _Fake:
        def complete_json(self, *a, **k):
            return {"corrections": {}}

    monkeypatch.setattr(dialogue_planner, "LLMClient", lambda: _Fake())
    proposed = ["The Cock", "The Fox", "The Fox"]
    assert verify_speakers_llm(SCRIPT, _spans(), proposed,
                               known=["The Cock", "The Fox"]) == proposed


def test_a_correction_to_an_unknown_character_is_ignored(monkeypatch):
    class _Fake:
        def complete_json(self, *a, **k):
            return {"corrections": {"0": "The Dogs"}}

    monkeypatch.setattr(dialogue_planner, "LLMClient", lambda: _Fake())
    out = verify_speakers_llm(SCRIPT, _spans(), ["The Cock", "The Fox", "The Fox"],
                              known=["The Cock", "The Fox"])
    assert out[0] == "The Cock", "only known characters may be assigned"
