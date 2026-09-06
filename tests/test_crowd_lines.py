"""A line nobody on screen speaks must not move anybody's mouth.

The speaker check was told "Use only names from known_characters. Never
Narrator, Unknown or empty." So every quote had to land on a cast member,
including a shout from an offscreen mob — and lip sync then moved that
character's mouth for it. In one run "Stop, thief!", shouted by a mob coming
down the road, was pinned to the honest traveller, who silently accused himself
of theft while the crowd approached.
"""

from __future__ import annotations

import pytest

from content_machine.dialogue_planner import NARRATOR_SPEAKER


class TestTheRule:
    def test_narrator_is_now_an_allowed_answer(self):
        from content_machine.llm_instructions import (
            DIALOGUE_SPEAKER_VERIFY_RULES as rules,
        )

        assert "Never Narrator, Unknown or empty" not in rules
        assert "Narrator" in rules

    def test_the_exception_is_scoped_to_speakers_outside_the_cast(self):
        from content_machine.llm_instructions import (
            DIALOGUE_SPEAKER_VERIFY_RULES as rules,
        )

        assert "a crowd, a mob, a voice from offscreen" in rules
        assert "That exception is narrow" in rules
        assert "Never Unknown, and never empty" in rules

    def test_the_case_that_failed_is_named(self):
        from content_machine.llm_instructions import (
            DIALOGUE_SPEAKER_VERIFY_RULES as rules,
        )

        assert "Stop, thief!" in rules
        assert "mouth it" in rules


class TestApplyingIt:
    def _verify(self, monkeypatch, corrections):
        from content_machine import dialogue_planner as dp

        class FakeClient:
            def complete_json(self, system, user):
                return {"corrections": corrections}

        monkeypatch.setattr(dp, "LLMClient", lambda: FakeClient())
        from types import SimpleNamespace

        return dp.verify_speakers_llm(
            script='He said "Give it back." Then a shout of "Stop, thief!" came.',
            spans=[
                SimpleNamespace(start=8, end=23),
                SimpleNamespace(start=40, end=54),
            ],
            proposed=["The Greedy Traveler", "The Principled Traveler"],
            known=["The Greedy Traveler", "The Principled Traveler"],
        )

    def test_a_crowd_line_is_handed_to_the_narrator(self, monkeypatch):
        out = self._verify(monkeypatch, {"1": "Narrator"})

        assert out[1] == NARRATOR_SPEAKER, (
            "no cast member said it, so no cast member should mouth it"
        )
        assert out[0] == "The Greedy Traveler", "the other line is untouched"

    def test_an_ordinary_correction_still_resolves_to_a_character(self, monkeypatch):
        out = self._verify(monkeypatch, {"1": "The Greedy Traveler"})

        assert out[1] == "The Greedy Traveler"

    def test_an_unknown_name_is_still_refused(self, monkeypatch):
        """The exception is Narrator, not a licence to invent a cast."""
        out = self._verify(monkeypatch, {"1": "A Passing Stranger"})

        assert out[1] == "The Principled Traveler", "the seed survives"

    def test_narrator_matching_is_case_insensitive(self, monkeypatch):
        out = self._verify(monkeypatch, {"1": "narrator"})

        assert out[1] == NARRATOR_SPEAKER
