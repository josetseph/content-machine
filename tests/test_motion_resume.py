"""Resume, per artifact rather than per run.

A clip costs roughly ninety minutes. So "what still needs doing" is decided from
stamped artifacts, not from whether the last run finished — a run that dies at
clip twelve must leave eleven clips that nobody pays for twice, and a run where
nothing changed must queue nothing at all.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from content_machine import paths
from content_machine import profiles
from content_machine.models import FigureBlocking, MotionBeat, MotionPlan
from content_machine.video_client import (
    _clip_is_current,
    clip_meta_path,
    clip_path,
    generate_ref_clips,
    preview_beats,
    ref_clip_signature,
)

STYLE = {
    "medium": "2D hand-drawn cel animation",
    "style_prompt": "vibrant cel-shaded anime art",
}


@pytest.fixture(autouse=True)
def _restore_active_profile():
    before = profiles._active_name
    yield
    profiles._active_name = before


def _beat(scene_id: int, start: float = 0.0) -> MotionBeat:
    return MotionBeat(
        scene_id=scene_id,
        start=start,
        end=start + 3.04,
        seconds=3.04,
        frames=73,
        seed=scene_id,
        subject_motion="A turns his head toward the door and blinks once.",
        camera="mid shot, eye level",
        hold="A stays in position throughout.",
        ambience="low room tone throughout",
        effects="a chair creak",
        blocking=[
            FigureBlocking(
                handle="A", character="The Stork",
                position="screen-left", facing="screen-right",
            )
        ],
    )


def _project(tmp_path: Path, n: int = 3) -> tuple[Path, MotionPlan]:
    paths.ensure_project(tmp_path)
    paths.ensure_project(tmp_path)
    (paths.style(tmp_path)).write_text(yaml.safe_dump(STYLE))
    cdir = paths.characters_dir(tmp_path)
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "the_stork.yaml").write_text(
        yaml.safe_dump({"name": "The Stork", "description": "A tall white bird." * 12})
    )
    plan = MotionPlan(fps=24, beats=[_beat(i, i * 3.04) for i in range(n)])
    return tmp_path, plan


def _sig(project: Path, beat: MotionBeat) -> str:
    return ref_clip_signature(
        beat, [], width=1024, height=576, prompt="doc", steps=4
    )


def _finish(project: Path, beat: MotionBeat, signature: str) -> None:
    dest = clip_path(project, beat.scene_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"mp4")
    clip_meta_path(project, beat.scene_id).write_text(signature)


# --- what counts as done ---------------------------------------------------


def test_a_finished_clip_is_current(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project, plan = _project(tmp_path)
    beat = plan.beats[0]
    sig = _sig(project, beat)
    _finish(project, beat, sig)
    assert _clip_is_current(project, beat, sig)


def test_an_unstamped_clip_is_not_current(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """A file with no stamp could have come from any prompt, seed or size."""
    project, plan = _project(tmp_path)
    beat = plan.beats[0]
    dest = clip_path(project, beat.scene_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"mp4")
    assert not _clip_is_current(project, beat, _sig(project, beat))


def test_an_empty_clip_is_not_current(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """A zero-byte file is what a killed ffmpeg leaves behind."""
    project, plan = _project(tmp_path)
    beat = plan.beats[0]
    sig = _sig(project, beat)
    _finish(project, beat, sig)
    clip_path(project, beat.scene_id).write_bytes(b"")
    assert not _clip_is_current(project, beat, sig)


def test_a_stamp_from_a_different_render_is_not_current(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project, plan = _project(tmp_path)
    beat = plan.beats[0]
    _finish(project, beat, "an-older-signature")
    assert not _clip_is_current(project, beat, _sig(project, beat))


# --- what gets queued ------------------------------------------------------


def _render(project: Path, plan: MotionPlan, **kw):
    """Run generate_ref_clips with the renderer stubbed; return the beats it
    would have sent to ComfyUI."""
    sent: list[list[MotionBeat]] = []

    def _fake_render(client, beats, *a, **k):
        sent.append(list(beats))

    def _fake_conds(client, beats, *a, **k):
        return {b.scene_id: Path("/tmp/x.conditioning") for b in beats}

    with patch("content_machine.video_client.ComfyClient") as cc, patch(
        "content_machine.video_client._resolve_conditionings", _fake_conds
    ), patch("content_machine.video_client._phase_render", _fake_render), patch(
        "content_machine.video_client._phase_free"
    ), patch("content_machine.lipsync.prepare_lip_sync", return_value={}):
        cc.return_value.health_check.return_value = True
        cc.return_value.output_dir = project / "out"
        generate_ref_clips(project, plan=plan, **kw)
    return sent[0] if sent else []


def test_nothing_is_queued_when_every_clip_is_current(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project, plan = _project(tmp_path)
    with patch("content_machine.video_client._clip_is_current", return_value=True):
        assert _render(project, plan) == []


def test_only_the_unrendered_clips_are_queued(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """The whole point: a run that died at clip two resumes at clip two."""
    project, plan = _project(tmp_path)
    done = {plan.beats[0].scene_id}
    with patch(
        "content_machine.video_client._clip_is_current",
        side_effect=lambda p, b, s: b.scene_id in done,
    ):
        assert [b.scene_id for b in _render(project, plan)] == [1, 2]


def test_force_re_renders_everything(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project, plan = _project(tmp_path)
    with patch("content_machine.video_client._clip_is_current", return_value=True):
        assert len(_render(project, plan, force=True)) == len(plan.beats)


# --- preview ---------------------------------------------------------------


def test_preview_spreads_across_the_video_rather_than_taking_the_first_n():
    """Consecutive beats share a location and cast, so the first three answer
    the same question three times."""
    plan = MotionPlan(fps=24, beats=[_beat(i, i * 3.04) for i in range(9)])
    picked = [b.scene_id for b in preview_beats(plan, 3)]
    assert picked == [0, 4, 8]


def test_preview_never_asks_for_more_beats_than_exist():
    plan = MotionPlan(fps=24, beats=[_beat(0), _beat(1, 3.04)])
    assert len(preview_beats(plan, 5)) == 2


def test_preview_renders_only_the_sample(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """A preview that quietly rendered everything would cost a night."""
    project, plan = _project(tmp_path, n=9)
    with patch("content_machine.video_client._clip_is_current", return_value=False):
        assert len(_render(project, plan, preview=True)) == 3


# --- refusals --------------------------------------------------------------


def test_a_plan_with_no_blocking_is_refused(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """No start frame means the prompt has to place the figures itself."""
    project, plan = _project(tmp_path)
    plan.beats[1].blocking = []
    with pytest.raises(RuntimeError, match="no blocking"):
        _render(project, plan)


def test_a_plan_on_the_wrong_frame_grid_is_refused_before_rendering(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """MiniMax rejects these at sample time, which is an hour in."""
    project, plan = _project(tmp_path)
    plan.beats[0].frames = 49  # a valid LTX length, not a valid MiniMax one
    with patch("content_machine.video_client._clip_is_current", return_value=False):
        with pytest.raises(RuntimeError, match="n % 17 == 5"):
            _render(project, plan)


def test_an_empty_plan_is_refused(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project, _ = _project(tmp_path)
    with pytest.raises(RuntimeError, match="no beats"):
        _render(project, MotionPlan(fps=24, beats=[]))
