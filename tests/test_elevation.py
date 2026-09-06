"""Staging has a vertical axis, because stories do.

The fable puts a cock high on a branch and a fox on the ground beneath it, and
the render put them shoulder to shoulder. Not a model failure — the blocking
vocabulary had no way to say "above". `position` is left/centre/right and
`depth` is foreground/background; between them they describe a floor plan seen
from above, and every figure lands on the same floor.

`elevation` is the missing axis, and the anchor rule is what keeps it honest:
a figure placed high with nothing named to hold it up renders floating.
"""

from __future__ import annotations

import pytest

from content_machine.models import ELEVATIONS, FigureBlocking, MotionBeat
from content_machine.motion_planner import _parse_blocking, validate_beat


def _fig(**kw) -> FigureBlocking:
    base = dict(
        handle="A", character="The Cock", position="screen-centre",
        facing="down toward B", gaze="on B",
    )
    base.update(kw)
    return FigureBlocking(**base)


def _beat(blocking, **overrides) -> MotionBeat:
    base = dict(
        scene_id=1, start=0.0, end=3.04, seconds=3.04, frames=73,
        subject_motion="B lifts his muzzle slowly and looks up at A on the branch.",
        camera="static", shot="wide, low angle", hold="both hold position.",
        lighting="low sun", ambience="wind", effects="a single dry leaf ticks down through the branches",
        blocking=blocking,
    )
    base.update(overrides)
    return MotionBeat(**base)


def test_ground_level_is_the_default_so_old_plans_still_load():
    assert _fig().elevation == "ground-level"
    assert _parse_blocking([{"handle": "A", "position": "screen-left"}])[0].elevation == (
        "ground-level"
    )


def test_height_reaches_the_prompt_as_words_not_as_a_field_name():
    """The video model never sees 'elevation'; it sees the sentence."""
    line = _fig(elevation="high-above", anchor="claws closed around a high branch").line()

    assert "high above the ground near the top of the frame" in line
    assert "elevation" not in line
    assert "claws closed around a high branch" in line


def test_a_raised_figure_reads_differently_from_one_in_the_treetops():
    raised = _fig(elevation="raised", anchor="both feet on the wall's top course").line()

    assert "raised well above the ground" in raised
    assert "top of the frame" not in raised


def test_ground_level_adds_nothing_to_the_line():
    """Most figures are on the ground and their staging should not get longer."""
    assert _fig().line() == _fig(elevation="ground-level").line()
    assert "above the ground" not in _fig().line()


def test_an_invented_elevation_is_rejected():
    beat = _beat([_fig(elevation="in the sky", anchor="claws on a branch")])

    with pytest.raises(RuntimeError, match="elevation"):
        validate_beat(beat, speaks=False, speakers={})


def test_height_without_a_support_is_rejected():
    """A figure placed high with nothing holding it up renders floating."""
    beat = _beat([_fig(elevation="high-above", anchor="")])

    with pytest.raises(RuntimeError, match="floating"):
        validate_beat(beat, speaks=False, speakers={})


def test_a_ground_level_figure_still_needs_no_anchor():
    """The support rule must not become a blanket anchor requirement."""
    beat = _beat(
        [_fig(anchor="")],
        subject_motion="A tilts his head slowly and shakes out his ruffled feathers.",
        hold="A stays where he is throughout.",
    )
    validate_beat(beat, speaks=False, speakers={})


def test_the_planner_is_told_the_axis_exists_and_what_it_is_for():
    rules = _all_motion_rules()

    assert '"elevation": "ground-level|raised|high-above"' in rules
    for value in ELEVATIONS:
        assert value in rules
    assert "separated VERTICALLY" in rules, (
        "naming the axis is not enough — the shot has to be framed to hold both "
        "figures, which is the half that was actually visible in the output"
    )


def test_the_character_sheet_has_to_settle_clothing_and_stance():
    """Both were left open — clothing was 'optional' and stance was banned as a
    pose — and both drifted shot to shot in the same run."""
    from content_machine.llm_instructions import CHARACTER_PLANNING_RULES as rules

    assert "wears nothing at all" in rules, "clothing must be settled, not optional"
    assert "stance is not a pose" in rules, (
        "the pose ban was reading as a ban on saying how many legs it walks on"
    )
    assert "two legs or on four" in rules


# --- travel that goes nowhere ---------------------------------------------


def _travel_beat(motion, camera="locked-off static"):
    return _beat(
        [_fig(character="The Fox", position="screen-left")],
        subject_motion=motion,
        camera=camera,
        hold="the background stays fixed throughout.",
    )


def test_a_figure_running_in_a_locked_shot_with_no_destination_is_rejected():
    """The fox jogged on the spot across several shots. A locked camera plus
    sustained locomotion plus nowhere to arrive is a treadmill, every time."""
    beat = _travel_beat("A runs quickly across the open yard, tail streaming.")

    with pytest.raises(RuntimeError, match="running in place"):
        validate_beat(beat, speaks=False, speakers={})


def test_naming_where_the_travel_ends_is_enough():
    validate_beat(
        _travel_beat("A walks from screen-left to screen-centre and stops."),
        speaks=False, speakers={},
    )
    validate_beat(
        _travel_beat("A trots steadily along the fence and out of frame screen-right."),
        speaks=False, speakers={},
    )


def test_moving_the_camera_with_the_figure_is_also_enough():
    validate_beat(
        _travel_beat(
            "A trots steadily along the fence line, paws lifting through the dust.",
            camera="tracks alongside A at a walking pace",
        ),
        speaks=False, speakers={},
    )


def test_a_verb_that_took_an_object_is_not_travel():
    """'A runs a claw down the bark' is a gesture. The figure never moved, and
    a check that cannot tell the difference rejects good shots."""
    validate_beat(
        _travel_beat("A runs a single claw slowly down the rough grey bark."),
        speaks=False, speakers={},
    )


def test_an_ordinary_gesture_is_untouched():
    validate_beat(
        _travel_beat("A lowers his head slowly and sniffs at the turned soil."),
        speaks=False, speakers={},
    )


def test_the_last_attempt_takes_the_shot_rather_than_failing_the_run():
    """A treadmill shot is a bad shot, not a broken one. Three rejections in a
    row raise and end the run, and this rule must never be what does that."""
    beat = _travel_beat("A runs quickly across the open yard, tail streaming.")

    validate_beat(beat, speaks=False, speakers={}, strict=False)


def test_the_planner_is_told_the_three_ways_out():
    from content_machine.llm_instructions import MOTION_BLOCKING_RULES as rules

    assert "running in place" in rules
    assert "out of frame screen-right" in rules
    assert "tracks alongside A" in rules


def _all_motion_rules() -> str:
    """The system prompt as motion_planner actually composes it."""
    from content_machine.llm_instructions import (
        MOTION_BLOCKING_RULES, MOTION_CONTINUITY_RULES,
        MOTION_PLANNING_RULES, MOTION_STAGING_RULES,
    )

    return "\n".join((
        MOTION_PLANNING_RULES, MOTION_BLOCKING_RULES,
        MOTION_CONTINUITY_RULES, MOTION_STAGING_RULES,
    ))
