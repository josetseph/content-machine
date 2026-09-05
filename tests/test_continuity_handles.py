"""State that crosses a cut must name people, not letters.

Handles are the pipeline's best idea: binding an action to "B" rather than to
a character name is what stops a video model attaching the farmer's action to
the stork, because the letter is defined against a position the model can see.

But they are defined per shot, and reassigned in the next one. `continuity`
crosses that boundary, so a letter in it names whoever happens to stand there
now. In one run shot 3 had A=principled, B=greedy and said "B is clutching a
heavy gold purse"; shot 4 had A=greedy, B=principled and repeated the
sentence. The render was told the honest man held the gold — while the greedy
one already had it — and both men came out holding a bag.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from content_machine.models import FigureBlocking, MotionBeat, Scene
from content_machine.motion_planner import (
    _assemble_beat,
    deref_handles,
    validate_beat,
)


def _beat(a: str, b: str, continuity: str = "") -> MotionBeat:
    return MotionBeat(
        scene_id=1, start=0.0, end=3.0, seconds=3.0, frames=73,
        subject_motion="A turns his head slowly toward B and blinks once.",
        camera="locked-off static", shot="wide two-shot", hold="both hold.",
        lighting="high sun", ambience="wind", effects="cloth rustle",
        continuity=continuity,
        blocking=[
            FigureBlocking(handle="A", character=a, position="screen-left", facing="right"),
            FigureBlocking(handle="B", character=b, position="screen-right", facing="left"),
        ],
    )


# --- resolving ------------------------------------------------------------


def test_a_letter_resolves_to_the_person_it_meant():
    beat = _beat("The Principled Traveler", "The Greedy Traveler")
    out = deref_handles("A is standing with open palms; B clutches the purse.", beat)

    assert out == (
        "The Principled Traveler is standing with open palms; "
        "The Greedy Traveler clutches the purse."
    )


def test_the_english_article_is_not_a_handle():
    """'A gold purse' would otherwise become 'The Principled Traveler gold
    purse', which is worse than the bug being fixed."""
    beat = _beat("The Principled Traveler", "The Greedy Traveler")

    assert deref_handles("A gold purse lies in the dust.", beat) == (
        "A gold purse lies in the dust."
    )
    assert deref_handles("A heavy net covers the birds.", beat) == (
        "A heavy net covers the birds."
    )


def test_a_possessive_handle_resolves():
    beat = _beat("The Stork", "The Farmer")

    assert deref_handles("A's tunic is torn.", beat).startswith("The Stork's")


def test_text_with_no_handles_is_returned_untouched():
    beat = _beat("The Stork", "The Farmer")
    text = "The stork is tangled in the net, wings pinned."

    assert deref_handles(text, beat) == text


def test_a_cast_free_shot_has_nothing_to_resolve_against():
    beat = _beat("The Stork", "The Farmer")
    beat.blocking = []

    assert deref_handles("B holds the rope.", beat) == "B holds the rope."


def test_resolution_happens_when_the_beat_is_built(tmp_path):
    """continuity is read twice — by the next shot's payload and by this
    shot's render prompt — and a handle means something different to each. It
    has to be settled once, at the source."""
    raw = {
        "subject_motion": "A turns his head slowly toward B and blinks once.",
        "camera": "locked-off static", "hold": "both hold position.",
        "ambience": "wind", "effects": "cloth", "shot": "wide", "lighting": "sun",
        "continuity": "A is standing with open palms; B is clutching the purse.",
        "blocking": [
            {"handle": "A", "character": "The Principled Traveler",
             "position": "screen-left", "facing": "screen-right"},
            {"handle": "B", "character": "The Greedy Traveler",
             "position": "screen-right", "facing": "toward A"},
        ],
    }
    scene = Scene(
        id=3, start=0.0, end=3.0, narration="They argue.",
        characters=["The Principled Traveler", "The Greedy Traveler"],
    )
    beat = _assemble_beat(
        raw, scene=scene, seconds=3.0, frames=73, project_dir=tmp_path
    )

    assert "The Greedy Traveler is clutching the purse" in beat.continuity
    assert "B is clutching" not in beat.continuity


# --- rejecting ------------------------------------------------------------


def test_a_handle_in_continuity_is_rejected_so_the_model_learns_to_name_people():
    beat = _beat(
        "The Greedy Traveler", "The Principled Traveler",
        continuity="A is standing with a scowl; B is clutching the purse.",
    )

    with pytest.raises(RuntimeError, match="names a figure by handle"):
        validate_beat(beat, speaks=False, speakers={})


def test_continuity_that_names_people_passes():
    beat = _beat(
        "The Greedy Traveler", "The Principled Traveler",
        continuity="The greedy traveller is clutching the purse against his chest.",
    )
    validate_beat(beat, speaks=False, speakers={})


def test_an_article_opening_continuity_is_not_rejected():
    beat = _beat(
        "The Greedy Traveler", "The Principled Traveler",
        continuity="A heavy gold purse lies in the dust between them.",
    )
    validate_beat(beat, speaks=False, speakers={})


def test_the_last_attempt_does_not_fail_the_run_over_it():
    """_assemble_beat has already resolved the letters by then, so the shot is
    unambiguous either way — this rule exists to improve the wording, and must
    not be what ends a run."""
    beat = _beat(
        "The Greedy Traveler", "The Principled Traveler",
        continuity="A is standing; B is clutching the purse.",
    )
    validate_beat(beat, speaks=False, speakers={}, strict=False)


def test_the_planner_is_told_why_letters_cannot_cross_a_cut():
    from content_machine.llm_instructions import MOTION_CONTINUITY_RULES

    assert "NEVER the handle letters" in MOTION_CONTINUITY_RULES
    assert "reassigned" in MOTION_CONTINUITY_RULES
