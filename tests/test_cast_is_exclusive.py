"""Naming who is in a shot does not say they are all who is in it.

The document listed each figure and its position, then said "the first frame
already contains every figure, in position: A…, B…". That is an assertion about
placement, not a headcount, and a run put a third half-cropped man in dark
trousers behind the kneeling traveller.

The scene planner had already written the exclusion — "ONLY these two
characters and the road, no extras" — in the Constraints block, which _staging
drops before the motion planner ever sees it. Rather than un-dropping it (those
constraints also carry watermark and aspect noise that is not this stage's
business), the headcount is rebuilt from `blocking`, where it cannot be lost or
contradicted.
"""

from __future__ import annotations

from pathlib import Path

from content_machine.models import FigureBlocking, MotionBeat
from content_machine.prompt_builder import build_ref_prompt

STYLE = {"medium": "2D cel animation", "style_prompt": "flat cel shading"}
SHEETS = {"The Greedy Traveler": "A short, stout man.", "The Principled Traveler": "A tall man."}
PLATES = {
    "The Greedy Traveler": Path("/p/greedy.png"),
    "The Principled Traveler": Path("/p/principled.png"),
}


def _beat(handles=2, **overrides) -> MotionBeat:
    blocking = [
        FigureBlocking(handle="A", character="The Greedy Traveler",
                       position="screen-centre", facing="screen-right"),
        FigureBlocking(handle="B", character="The Principled Traveler",
                       position="screen-right", facing="screen-left"),
    ][:handles]
    base = dict(
        scene_id=1, start=0.0, end=7.3, seconds=7.3, frames=175,
        subject_motion="A pulls the purse closer to his chest and grins.",
        camera="locked-off static", shot="medium wide, eye level",
        hold="the purse keeps its shape.", lighting="bright midday sun",
        ambience="dry wind", effects="cloth rustle", blocking=blocking,
    )
    base.update(overrides)
    return MotionBeat(**base)


def _prompt(**overrides) -> str:
    return build_ref_prompt(
        _beat(**overrides), style=STYLE, characters=SHEETS, plates=PLATES
    ).prompt


def test_the_headcount_is_stated_not_just_the_positions():
    prompt = _prompt()

    assert "These 2 figures are the entire cast of this shot" in prompt


def test_the_specific_artifact_is_ruled_out():
    """A body cropped at the frame edge is what actually appeared, and reads
    differently from 'no extras'."""
    prompt = _prompt()

    assert "no partial body at the edge of frame" in prompt
    assert "no bystander" in prompt


def test_one_figure_reads_as_one_figure():
    prompt = _prompt(handles=1)

    assert "These 1 figure are" not in prompt
    assert "This 1 figure" in prompt or "These 1 figures" not in prompt


def test_a_crowd_in_frame_is_not_excluded_by_the_headcount():
    """Scenes 5 and 6 put a mob on the road. A rule that forbids everyone but
    the cast would delete it — which is the failure this pipeline just fixed."""
    prompt = _prompt(world="a mob with raised clubs comes up the road at screen-left")

    assert "The only other thing in shot is what ALSO IN FRAME describes" in prompt
    assert "ALSO IN FRAME" in prompt


def test_without_a_crowd_no_exception_is_offered():
    """Naming an exception that does not apply invites one to be invented."""
    prompt = _prompt(world="")

    assert "ALSO IN FRAME describes" not in prompt


def test_a_cast_free_shot_gets_no_headcount():
    prompt = _prompt(handles=0, subject_motion="Dust drifts across the empty road.")

    assert "entire cast" not in prompt
