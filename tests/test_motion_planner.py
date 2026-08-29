from __future__ import annotations

from pathlib import Path

import pytest

from content_machine import paths
from content_machine.models import FigureBlocking, MotionBeat, MotionPlan, Scene
from content_machine.motion_planner import (
    _load_partial,
    _save_partial,
    clip_frames_for,
    validate_beat,
)


def _beat(**overrides) -> MotionBeat:
    base = dict(
        scene_id=0,
        start=0.0,
        end=3.0,
        seconds=3.0,
        frames=73,
        subject_motion="She turns her head toward the door and her shoulders follow.",
        camera="Locked-off static.",
        hold="Her scarf keeps its frayed left edge throughout.",
        ambience="low room tone with a clock ticking throughout",
        effects="chair creak, then cloth shifting",
    )
    base.update(overrides)
    return MotionBeat(**base)


# --- clip length -----------------------------------------------------------


def test_clip_frames_for_uses_the_engine_grid():
    frames, seconds = clip_frames_for(4.0)
    assert frames % 17 == 5
    assert seconds >= 4.0


# --- validation ------------------------------------------------------------


def test_valid_beat_passes():
    validate_beat(_text_beat())


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"subject_motion": "She moves."}, "too thin"),
        ({"camera": ""}, "camera is required"),
        ({"hold": ""}, "hold is required"),
        ({"ambience": ""}, "ambience"),
        ({"effects": ""}, "effects"),
        ({"ambience": "soft piano over the room tone"}, "music"),
        ({"effects": "a voiceover reading the line"}, "speech"),
        ({"hold": "the subtitle stays in the lower third"}, "on-screen text"),
        (
            {"subject_motion": "She steps forward, then the scene shifts outside."},
            "continuous shot",
        ),
        ({"camera": "Static, with no drift at all"}, "Negation"),
    ],
)
def test_validation_rejects_the_expensive_mistakes(overrides, match):
    """Each of these costs a 40-minute render to discover at the other end."""
    with pytest.raises(RuntimeError, match=match):
        validate_beat(_beat(**overrides))


# --- resume ----------------------------------------------------------------


def _scene(i: int, start: float) -> Scene:
    return Scene(id=i, start=start, end=start + 3.0, narration="x")


def test_partial_resume_keeps_a_matching_prefix(tmp_path: Path):
    paths.ensure_project(tmp_path)
    scenes = [_scene(0, 0.0), _scene(1, 3.0), _scene(2, 6.0)]
    _save_partial(tmp_path, [_beat(scene_id=0, start=0.0), _beat(scene_id=1, start=3.0)])
    assert len(_load_partial(tmp_path, scenes)) == 2


def test_partial_resume_drops_a_checkpoint_from_an_older_scene_plan(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """Re-planned cues move the windows, which moves the clip lengths — a stale
    checkpoint must not be stitched into the new plan."""
    _save_partial(tmp_path, [_beat(scene_id=0, start=0.0), _beat(scene_id=1, start=3.0)])
    moved = [_scene(0, 0.0), _scene(1, 4.5), _scene(2, 7.0)]
    assert len(_load_partial(tmp_path, moved)) == 1


def test_partial_resume_survives_a_corrupt_checkpoint(tmp_path: Path):
    paths.ensure_project(tmp_path)
    (paths.motion_plan_partial(tmp_path)).write_text("{ not json")
    assert _load_partial(tmp_path, [_scene(0, 0.0)]) == []


# --- blocking ------------------------------------------------


def _text_beat(**overrides) -> MotionBeat:
    base = dict(
        shot="wide two-shot, eye level",
        lighting="low sun from the upper right, long shadows",
        subject_motion="A turns his head toward B and blinks once slowly.",
        hold="A and B stay in their positions throughout.",
        blocking=[
            FigureBlocking(
                handle="A", character="The Stork", position="screen-left",
                facing="screen-right", gaze="on B", anchor="both feet on the soil",
            ),
            FigureBlocking(
                handle="B", character="The Cranes", position="screen-right",
                facing="toward A", gaze="raised toward A",
            ),
        ],
    )
    base.update(overrides)
    return _beat(**base)


def test_a_blocked_beat_passes():
    validate_beat(_text_beat())


def test_every_beat_must_be_blocked():
    """No start frame, so if the prompt does not place the figures nothing does."""
    with pytest.raises(RuntimeError, match="blocking is required"):
        validate_beat(_beat())


@pytest.mark.parametrize(
    "figure,match",
    [
        ({"position": "over on the left"}, "not one of"),
        ({"depth": "way back"}, "not one of"),
        ({"facing": ""}, "facing is required"),
        ({"anchor": "standing near the fence"}, "cannot place"),
    ],
)
def test_blocking_uses_a_closed_vocabulary(figure, match):
    """Blocking is only worth having if it can be checked, and 'somewhere on the
    left' is exactly the weak phrasing the technique exists to remove."""
    base = dict(handle="A", character="X", position="screen-left", facing="screen-right")
    base.update(figure)
    with pytest.raises(RuntimeError, match=match):
        validate_beat(
            _text_beat(blocking=[FigureBlocking(**base)],
                       subject_motion="A turns his head a few degrees and blinks."),
        )


def test_handles_must_be_a_b_c_in_order():
    figs = [FigureBlocking(handle="B", character="X", position="screen-left", facing="right")]
    with pytest.raises(RuntimeError, match="must be"):
        validate_beat(
            _text_beat(blocking=figs, subject_motion="B turns its head and blinks once."),
        )


def test_the_action_must_bind_to_a_handle():
    """A name is not bound to anything the model can see; a letter is. This is
    the fix for the wrong character performing the action."""
    with pytest.raises(RuntimeError, match="names no handle"):
        validate_beat(
            _text_beat(subject_motion="The stork turns his head toward the cranes."),
        )


def test_an_unbound_handle_is_rejected():
    with pytest.raises(RuntimeError, match=r"\['C'\]"):
        validate_beat(
            _text_beat(subject_motion="A turns toward C and blinks once slowly."),
        )


def test_a_handle_in_hold_alone_does_not_satisfy_the_action():
    """It is the action that decides who moves, so that is what must bind."""
    with pytest.raises(RuntimeError, match="names no handle"):
        validate_beat(
            _text_beat(
                subject_motion="The stork lifts his head and settles again slowly.",
                hold="A and B stay in position.",
            ),
        )


@pytest.mark.parametrize("field", ["shot", "lighting"])
def test_shot_and_lighting_are_required(field):
    with pytest.raises(RuntimeError, match=f"{field} is required"):
        validate_beat(_text_beat(**{field: ""}))
