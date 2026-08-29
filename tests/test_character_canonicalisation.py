"""A figure must find its plate whatever the model called it.

The blocking rules ask for the canonical name. Across one 13-beat plan the
model returned "The Stork", "the stork", "the_stork" and "the Stork" for the
same bird. Both the plate lookup and the character-sheet lookup were exact dict
gets, so every non-canonical spelling lost the plate AND the prose — the model
was told nothing at all about that figure and drew whoever it liked.

That run logged "8 staged character(s) have no plate" for three characters that
all had one, and the Farmer arrived young and dark-haired in one shot, bald and
heavyset in the next, old and white-bearded in a third.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from content_machine.models import FigureBlocking, MotionBeat
from content_machine.prompt_builder import build_ref_prompt, canonical_character

KNOWN = {"The Stork": "a white stork", "The Farmer": "a heavyset farmer"}


@pytest.mark.parametrize(
    "spelling",
    ["The Stork", "the stork", "the_stork", "the Stork", "THE STORK", "The  Stork"],
)
def test_every_spelling_the_model_used_resolves(spelling):
    assert canonical_character(spelling, KNOWN) == "The Stork"


def test_an_unknown_name_is_left_alone():
    """So the missing-plate warning still reports a genuinely absent figure."""
    assert canonical_character("The Goat", KNOWN) == "The Goat"


def test_empty_stays_empty():
    assert canonical_character("", KNOWN) == ""


def _beat(character: str) -> MotionBeat:
    return MotionBeat(
        scene_id=1, start=0.0, end=2.0, seconds=2.0, frames=48,
        subject_motion="A turns his head.",
        blocking=[
            FigureBlocking(handle="A", character=character, position="screen-centre")
        ],
    )


@pytest.mark.parametrize("spelling", ["The Farmer", "the_farmer", "the farmer"])
def test_the_plate_is_attached_whatever_the_spelling(tmp_path, spelling):
    plate = tmp_path / "the_farmer.png"
    plate.write_bytes(b"\x89PNG")
    shot = build_ref_prompt(
        _beat(spelling),
        style={"style_prompt": "flat cel shading", "medium": "2D cel animation"},
        characters=KNOWN,
        plates={"The Farmer": plate},
    )
    assert plate in shot.plates, (
        f"{spelling!r} lost its plate — the model gets no reference and "
        "invents the character afresh"
    )


def test_the_character_sheet_is_found_too(tmp_path):
    """Losing the prose as well is why an unplated figure had nothing at all."""
    shot = build_ref_prompt(
        _beat("the_farmer"),
        style={"style_prompt": "flat cel shading", "medium": "2D cel animation"},
        characters=KNOWN,
        plates={},
    )
    assert "heavyset" in shot.prompt, "the sheet must be found by slug too"


def test_one_plate_is_not_added_twice_under_two_spellings(tmp_path):
    plate = tmp_path / "the_stork.png"
    plate.write_bytes(b"\x89PNG")
    beat = MotionBeat(
        scene_id=1, start=0.0, end=2.0, seconds=2.0, frames=48,
        blocking=[
            FigureBlocking(handle="A", character="The Stork", position="screen-left"),
            FigureBlocking(handle="B", character="the_stork", position="screen-right"),
        ],
    )
    shot = build_ref_prompt(
        beat, style={"style_prompt": "s", "medium": "2D cel animation"}, characters=KNOWN, plates={"The Stork": plate}
    )
    assert shot.plates.count(plate) == 1, "the same plate must not be sent twice"
