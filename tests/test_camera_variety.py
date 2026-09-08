"""The planner has to know what lens it just used, or it cannot vary.

A run came back with "slow push in" on eight of nine consecutive shots. Two
things caused it, and neither was the model being careless.

The camera rule listed "slow push in" first among its examples, and a list's
first item is what gets picked. And `previous_shot` carried what the last shot
*did* but not how it was *photographed* — so even a planner trying to vary had
nothing to vary against. It was being asked to avoid repeating something it
could not see.
"""

from __future__ import annotations

from pathlib import Path

from content_machine.llm_instructions import MOTION_PLANNING_RULES
from content_machine.models import MotionBeat, Scene


def _beat(**overrides) -> MotionBeat:
    base = dict(
        scene_id=0, start=0.0, end=3.0, seconds=3.0, frames=73,
        subject_motion="A pulls the purse closer to his chest.",
        camera="slow push in", shot="medium two-shot, eye level",
        hold="the tunic keeps its mustard colour throughout.",
        lighting="high sun", ambience="dust and wind", effects="cloth rustle",
        continuity="A already holds the purse.",
    )
    base.update(overrides)
    return MotionBeat(**base)


def _payload(previous, tmp_path):
    """The payload the planner actually sends, caught at the client."""
    import json

    from content_machine import motion_planner

    seen: dict = {}

    class CapturingClient:
        temperature = 0.3

        def complete_json(self, system, body):
            seen["payload"] = json.loads(body)
            raise RuntimeError("stop here — the payload is what is under test")

    scene = Scene(
        id=1, start=3.0, end=7.0, narration="He pulled the purse closer.",
        characters=["The Greedy Traveler"],
    )
    try:
        motion_planner._plan_one_beat(
            CapturingClient(), "system", scene=scene, index=1, total=9,
            seconds=4.0, frames=97, style_prompt="anime cel",
            project_dir=tmp_path, previous=previous,
        )
    except RuntimeError:
        pass
    return seen["payload"]


def test_the_next_shot_is_told_which_lens_the_last_one_used(tmp_path):
    payload = _payload(_beat(camera="slow push in", shot="medium two-shot"), tmp_path)

    prev = payload["previous_shot"]
    assert prev["camera_was"] == "slow push in"
    assert prev["shot_was"] == "medium two-shot"


def test_the_first_shot_has_no_previous_lens_to_avoid(tmp_path):
    payload = _payload(None, tmp_path)

    assert "previous_shot" not in payload


def test_no_camera_move_is_privileged_as_the_default():
    """Leading with one and calling it the default is how the model picks it
    every time. That happened twice: 'slow push in' eight of nine, then
    'locked-off static' six of six."""
    rules = MOTION_PLANNING_RULES
    camera = rules[rules.index("CAMERA (what the lens does)"):]
    camera = camera[: camera.index("HOLD (what must NOT change)")]

    assert "is the default" not in camera
    assert "not a default to fall back on" in camera


def test_the_planner_is_told_not_to_repeat_the_previous_move():
    rules = MOTION_PLANNING_RULES

    assert "camera_was" in rules, (
        "the payload field and the rule that uses it have to agree by name"
    )
    assert "MUST NOT use `camera_was`" in rules
    assert "shot_was" in rules, "camera height repeated too, all six at eye level"
