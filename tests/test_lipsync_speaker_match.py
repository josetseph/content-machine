"""A line must find its speaker whatever the planner called them.

speaking_handles matched the blocking name to the dialogue speaker with an
exact dict lookup. The blocking name is whatever the planner wrote — across one
13-beat plan that was "The Stork", "the stork" and "the_stork" for the same
bird — so every variant silently failed and three of six speaking beats got no
lip sync at all.

Losing the mouth movement was the smaller half. Those beats also got no
reference audio, so the model invented its own delivery; and the clip carrying
that invented voice was not excluded from the foley bed, because exclusion
followed the lip-sync cue. The finished short had MiniMax and the narrator
saying "Please spare me" seconds apart.
"""

from __future__ import annotations

import pytest

from content_machine.lipsync import SpeechSpan, speaking_handles
from content_machine.models import FigureBlocking, MotionBeat


def _beat(*names: str) -> MotionBeat:
    return MotionBeat(
        scene_id=1, start=0.0, end=4.0, seconds=4.0, frames=96,
        blocking=[
            FigureBlocking(handle=h, character=n, position="screen-centre")
            for h, n in zip("ABC", names)
        ],
    )


def _span(speaker: str) -> SpeechSpan:
    return SpeechSpan(speaker=speaker, text="Please spare me.", start=0.2, end=2.0)


@pytest.mark.parametrize(
    "written", ["The Stork", "the stork", "the_stork", "the Stork", "THE STORK"]
)
def test_the_speaker_is_found_whatever_the_planner_wrote(written):
    got = speaking_handles(_beat(written, "the_farmer"), [_span("The Stork")])
    assert got == {"A": "The Stork"}, f"{written!r} lost its line"


def test_the_right_figure_gets_the_line_in_a_crowd():
    got = speaking_handles(
        _beat("the_cranes", "the_stork", "the_farmer"), [_span("The Farmer")]
    )
    assert got == {"C": "The Farmer"}


def test_an_offstage_speaker_is_still_dropped():
    """Naming someone off-frame invites the model to put them on frame."""
    assert speaking_handles(_beat("the_cranes"), [_span("The Farmer")]) == {}


def test_a_beat_with_no_blocking_matches_nothing():
    beat = MotionBeat(scene_id=1, start=0.0, end=2.0, seconds=2.0, frames=48)
    assert speaking_handles(beat, [_span("The Stork")]) == {}


def test_a_scripted_talking_shot_stays_out_of_the_foley_bed(tmp_path, monkeypatch):
    """The script is the authority on who speaks; the cue is only how we told
    the model. A beat that failed to build a cue still carries a line, and the
    model's invented delivery must not reach the mix under the narrator."""
    from content_machine.models import MotionPlan
    from content_machine.music_mixer import _beats_with_dialogue

    plan = MotionPlan(fps=24, profile="shorts", beats=[
        MotionBeat(scene_id=6, start=14.94, end=19.40, seconds=4.46, frames=107),
        MotionBeat(scene_id=12, start=37.94, end=40.27, seconds=2.33, frames=56),
    ])
    monkeypatch.setattr(
        "content_machine.lipsync.dialogue_spans",
        lambda d: [
            SpeechSpan(speaker="The Stork", text="Please spare me.",
                       start=15.0, end=16.92),
            SpeechSpan(speaker="Narrator", text="he pleaded.",
                       start=38.0, end=39.0),
        ],
    )
    talking = _beats_with_dialogue(tmp_path, plan)
    assert 6 in talking, "the beat carrying the line must be excluded"
    assert 12 not in talking, "a narrator-only beat keeps its foley"


def test_a_project_with_no_dialogue_keeps_every_foley_track(tmp_path, monkeypatch):
    from content_machine.models import MotionPlan
    from content_machine.music_mixer import _beats_with_dialogue

    plan = MotionPlan(fps=24, profile="shorts", beats=[
        MotionBeat(scene_id=0, start=0.0, end=3.0, seconds=3.0, frames=72),
    ])
    monkeypatch.setattr("content_machine.lipsync.dialogue_spans", lambda d: [])
    assert _beats_with_dialogue(tmp_path, plan) == set()
