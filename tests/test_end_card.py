"""The end card is an ending, not a hook.

_end_card_for holds "the exact image the viewer clicked, minus the text" over
the outro. That premise is only true in composite mode, where the model renders
textless art and Pillow draws the caption afterwards. Baked mode — where the
model letters the art itself — silently invalidates it: the plate IS the
thumbnail, hook and all.

So one fable ended on twelve seconds of "I AM / AM LOST!" — a curiosity gap
aimed at someone who has just heard the entire story, with the word doubled by
the renderer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from content_machine import video_assembler


def test_a_plate_with_baked_lettering_is_not_used_as_an_ending(monkeypatch, tmp_path):
    monkeypatch.setattr(
        video_assembler, "current_reporter", lambda: _Reporter(), raising=False
    )
    import content_machine.thumbnail_generator as tg

    monkeypatch.setattr(tg, "renders_text_in_image", lambda: True)

    card, seconds = video_assembler._end_card_for(tmp_path, tmp_path / "a.wav")

    assert card is None
    assert seconds == 0.0, (
        "no held tail: the last scene stretches over the outro instead"
    )


class _Reporter:
    def log(self, *_a, **_k):
        pass


def test_composite_mode_still_gets_an_end_card(monkeypatch, tmp_path):
    """The feature is not being removed — only refused the one input that
    makes it wrong."""
    import content_machine.thumbnail_generator as tg
    from content_machine.models import MusicCue, MusicPlan

    monkeypatch.setattr(tg, "renders_text_in_image", lambda: False)
    monkeypatch.setattr(video_assembler, "current_reporter", lambda: _Reporter())

    audio = tmp_path / "soundtrack.wav"
    audio.write_bytes(b"x")
    plate = tmp_path / "thumbnail_raw.png"
    plate.parent.mkdir(parents=True, exist_ok=True)
    plate.write_bytes(b"x" * 2048)

    import content_machine.music_mixer as mixer
    import content_machine.music_planner as planner
    import content_machine.profiles as profiles

    monkeypatch.setattr(mixer, "soundtrack_path", lambda d: audio)
    monkeypatch.setattr(mixer, "outro_seconds", lambda p: 12.0)
    monkeypatch.setattr(
        planner, "load_music_plan",
        lambda d: MusicPlan(outro=MusicCue(index=1, start=0, end=12, caption="x")),
    )
    monkeypatch.setattr(tg, "thumbnail_render_path", lambda d: plate)
    monkeypatch.setattr(
        profiles, "active_profile",
        lambda: type("P", (), {"end_card": True})(),
    )

    card, seconds = video_assembler._end_card_for(tmp_path, audio)

    assert card == plate
    assert seconds == 12.0


def test_the_planner_is_told_not_to_letter_a_word_twice():
    """'I' on one line and 'AM LOST!' beneath became 'I AM / AM LOST!'."""
    from content_machine.llm_instructions import THUMBNAIL_TYPOGRAPHY_RULES as rules

    assert "DISJOINT" in rules
    assert "no word appears" in rules
    assert "overlay_text` exactly" in rules
