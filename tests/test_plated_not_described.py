"""A character with a plate is not described in prose beside it.

Two independent sources say the same thing. MiniMax's own prompting guidance:
"avoid re-describing the source image, which already establishes appearance,
clothing, and environment. Spend those words on movement instead." And Alter
Anime Studio, whose Naruto restyling is the reference for this work, lists it
among five beginner mistakes — "describing it on top creates conflicts that
distort the result" — with the fix stated as a golden rule: reference image =
never describe the character.

What both keep is the reference's ROLE. Krea's guide puts it as "Use Image 1
only for the creator's face, hair, body proportions, and identity", then does
not restate those traits. So the plate is still told what it is for; only the
sheet prose goes.

This is a claim about H3 we have not measured ourselves, so it is behind
video.motion.describe_plated_characters and reverting is one line.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from content_machine.models import FigureBlocking, MotionBeat
from content_machine.prompt_builder import build_ref_prompt

STYLE = {"medium": "2D cel animation", "style_prompt": "flat cel shading"}
SHEET = "A short, stout male human with a rounded rectangular silhouette."
SHEETS = {"The Greedy Traveler": SHEET, "The Ghost": "A translucent grey figure."}
PLATES = {"The Greedy Traveler": Path("/p/greedy.png")}


def _beat(*characters) -> MotionBeat:
    return MotionBeat(
        scene_id=1, start=0.0, end=3.0, seconds=3.0, frames=73,
        subject_motion="A lifts the purse slowly toward his chest and grins.",
        camera="locked-off static", shot="medium, eye level",
        hold="the purse keeps its shape.", lighting="midday sun",
        ambience="dry wind", effects="cloth", blocking=[
            FigureBlocking(handle=h, character=c, position="screen-centre",
                           facing="screen-right", anchor="both feet on the soil")
            for h, c in zip("ABC", characters)
        ],
    )


def _prompt(*characters) -> str:
    return build_ref_prompt(
        _beat(*characters), style=STYLE, characters=SHEETS, plates=PLATES
    ).prompt


def test_the_sheet_prose_is_gone_when_a_plate_exists():
    prompt = _prompt("The Greedy Traveler")

    assert "rounded rectangular silhouette" not in prompt, (
        "the plate already establishes this, and describing it competes"
    )


def test_the_plate_still_gets_an_explicit_role():
    """Dropping the description must not drop the instruction. An unassigned
    reference is worse than a redundant one."""
    prompt = _prompt("The Greedy Traveler")

    assert "<Picture 1> is The Greedy Traveler (S1)" in prompt
    assert "the only source for their face, body, proportions" in prompt
    assert "Match it exactly." in prompt


def test_clothing_and_stance_are_still_the_plate_s_job():
    """Both drifted in earlier runs — a vest that came and went, and a fox
    that walked on two legs then four."""
    prompt = _prompt("The Greedy Traveler")

    assert "clothing and stance" in prompt


def test_a_figure_with_no_plate_keeps_its_prose():
    """There the sheet is not competing with a picture — it is all there is."""
    prompt = _prompt("The Ghost")

    assert "translucent grey figure" in prompt


def test_a_mixed_cast_gets_each_treatment():
    prompt = _prompt("The Greedy Traveler", "The Ghost")

    assert "rounded rectangular silhouette" not in prompt
    assert "translucent grey figure" in prompt


def test_the_physical_anchor_survives_and_reads_as_a_sentence():
    """Where a figure is standing is staging, not appearance, so the plate
    does not cover it."""
    prompt = _prompt("The Greedy Traveler")

    assert "Both feet on the soil." in prompt


def test_the_old_behaviour_is_one_flag_away(monkeypatch):
    import content_machine.prompt_builder as pb

    monkeypatch.setattr(
        pb, "load_config",
        lambda: {"video": {"motion": {"describe_plated_characters": True}}},
    )
    prompt = _prompt("The Greedy Traveler")

    assert "rounded rectangular silhouette" in prompt
    assert "100% matches the reference" in prompt


def test_the_flag_defaults_to_not_describing():
    from content_machine.config import load_config

    motion = (load_config().get("video") or {}).get("motion") or {}
    assert motion.get("describe_plated_characters") is False
