"""Resume behaviour for generate-clips.

An eleven-hour phase makes this the difference between a crash costing an hour
and costing a night, so the skip/re-render decision is tested directly rather
than inferred from the signature helper.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from content_machine.models import MotionBeat, MotionPlan
from content_machine.video_client import (
    _clip_is_current,
    clip_meta_path,
    clip_path,
    clip_signature,
    generate_clips,
)


@pytest.fixture(autouse=True)
def _image_source():
    """These exercise the image-to-video path; never inherit the config default."""
    with patch("content_machine.video_client.motion_source", return_value="image"), patch(
        "content_machine.motion_planner.motion_source", return_value="image"
    ):
        yield


def _plan(n: int = 3) -> MotionPlan:
    return MotionPlan(
        beats=[
            MotionBeat(
                scene_id=i, start=i * 3.0, end=i * 3.0 + 3.0, seconds=3.0, frames=73,
                subject_motion="He lifts the lantern and light swings across the wall.",
                camera="Slow push in.", hold="The lantern keeps its dented hood.",
                ambience="wind against shutters", effects="metal creaking", seed=7 + i,
            )
            for i in range(n)
        ]
    )


def _project(tmp_path: Path, plan: MotionPlan) -> Path:
    (tmp_path / "images").mkdir()
    for beat in plan.beats:
        (tmp_path / "images" / f"scene_{beat.scene_id:03d}.png").write_bytes(b"png")
    (tmp_path / "motion_plan.json").write_text(plan.model_dump_json())
    return tmp_path


def _mark_rendered(project_dir: Path, beat: MotionBeat) -> None:
    still = project_dir / "images" / f"scene_{beat.scene_id:03d}.png"
    clip_path(project_dir, beat.scene_id).parent.mkdir(parents=True, exist_ok=True)
    clip_path(project_dir, beat.scene_id).write_bytes(b"mp4")
    clip_meta_path(project_dir, beat.scene_id).write_text(
        clip_signature(beat, still, width=1280, height=704)
    )


def test_a_finished_clip_is_current(tmp_path: Path):
    plan = _plan(1)
    project = _project(tmp_path, plan)
    beat = plan.beats[0]
    still = project / "images" / "scene_000.png"
    signature = clip_signature(beat, still, width=1280, height=704)

    assert not _clip_is_current(project, beat, signature)
    _mark_rendered(project, beat)
    assert _clip_is_current(project, beat, signature)


def test_an_empty_or_unstamped_clip_is_not_current(tmp_path: Path):
    plan = _plan(1)
    project = _project(tmp_path, plan)
    beat = plan.beats[0]
    still = project / "images" / "scene_000.png"
    signature = clip_signature(beat, still, width=1280, height=704)

    _mark_rendered(project, beat)
    clip_meta_path(project, beat.scene_id).unlink()
    assert not _clip_is_current(project, beat, signature)

    clip_meta_path(project, beat.scene_id).write_text(signature)
    clip_path(project, beat.scene_id).write_bytes(b"")
    assert not _clip_is_current(project, beat, signature)


def test_nothing_is_queued_when_every_clip_is_current(tmp_path: Path):
    """Re-running after a completed render must not touch ComfyUI at all."""
    plan = _plan(3)
    project = _project(tmp_path, plan)
    for beat in plan.beats:
        _mark_rendered(project, beat)

    with patch("content_machine.video_client.ComfyClient") as client:
        paths = generate_clips(project, plan=plan)

    client.assert_not_called()
    assert [p.name for p in paths] == [
        "clip_0000.mp4", "clip_0001.mp4", "clip_0002.mp4"
    ]


def test_only_the_unrendered_clips_are_queued(tmp_path: Path):
    plan = _plan(3)
    project = _project(tmp_path, plan)
    _mark_rendered(project, plan.beats[0])
    _mark_rendered(project, plan.beats[2])
    queued: dict = {}

    def _fake_latents(client, beats, slug, scratch, **kwargs):
        queued["beats"] = [b.scene_id for b in beats]
        raise RuntimeError("stop after the pending set is known")

    with patch("content_machine.video_client.ComfyClient"), patch(
        "content_machine.video_client._resolve_latents", _fake_latents
    ):
        with pytest.raises(RuntimeError, match="stop after"):
            generate_clips(project, plan=plan)

    assert queued["beats"] == [1]


def test_force_re_renders_everything(tmp_path: Path):
    plan = _plan(2)
    project = _project(tmp_path, plan)
    for beat in plan.beats:
        _mark_rendered(project, beat)
    queued: dict = {}

    def _fake_latents(client, beats, slug, scratch, **kwargs):
        queued["beats"] = [b.scene_id for b in beats]
        raise RuntimeError("stop")

    with patch("content_machine.video_client.ComfyClient"), patch(
        "content_machine.video_client._resolve_latents", _fake_latents
    ):
        with pytest.raises(RuntimeError, match="stop"):
            generate_clips(project, plan=plan, force=True)

    assert queued["beats"] == [0, 1]


def test_a_missing_start_frame_names_the_stage_that_makes_it(tmp_path: Path):
    plan = _plan(1)
    (tmp_path / "motion_plan.json").write_text(plan.model_dump_json())
    with pytest.raises(FileNotFoundError, match="generate-images"):
        generate_clips(tmp_path, plan=plan)


# --- per-phase resume ------------------------------------------------------


class _FakeComfy:
    """A ComfyUI stand-in that records phases and saves what the batch asks for.

    Faithful in the one way that matters: ``filename_prefix`` is resolved
    relative to the output directory and gets ComfyUI's ``_00001_`` counter,
    which is what the real harvest reads back.
    """

    def __init__(self, root: Path, calls: list[str]) -> None:
        self.output_dir = root
        self.input_dir = root.parent / "input"
        self.calls = calls
        self.batches: dict[str, dict] = {}
        self.input_dir.mkdir(parents=True, exist_ok=True)

    def health_check(self) -> bool:
        return True

    def _execute_prompt(self, batch, *, label="", **kwargs):
        self.calls.append(label)
        self.batches[label] = batch
        for node in batch.values():
            prefix = node["inputs"].get("filename_prefix")
            if not prefix:
                continue
            ext = {
                "SaveConditioning": ".conditioning",
                "SaveLatentAtomic": ".latent",
                "SaveVideo": ".mp4",
            }.get(node["class_type"])
            if ext is None:
                continue
            dest = self.output_dir / f"{prefix}_00001_{ext}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x")


def _run_clips(project: Path, plan: MotionPlan, root: Path, calls: list[str]):
    fake = _FakeComfy(root, calls)
    with patch("content_machine.video_client.ComfyClient", return_value=fake):
        generate_clips(project, plan=plan)
    return fake


def _drop_clips(project: Path, plan: MotionPlan) -> None:
    for beat in plan.beats:
        clip_path(project, beat.scene_id).unlink()
        clip_meta_path(project, beat.scene_id).unlink()


def test_a_decode_failure_does_not_cost_the_sampling(tmp_path: Path):
    """Sampling was 7h11m of a 9h run. Reading the pending set from the finished
    mp4s alone would throw all of it away to redo a ninety-minute phase."""
    plan = _plan(2)
    project = _project(tmp_path, plan)
    root = tmp_path / "comfyout"

    calls: list[str] = []
    _run_clips(project, plan, root, calls)
    assert calls == ["motion-text", "motion-sample", "motion-decode"]

    # As if decode had died after every clip was sampled.
    _drop_clips(project, plan)
    calls.clear()
    _run_clips(project, plan, root, calls)

    assert calls == ["motion-decode"], f"re-ran {calls} instead of decode alone"


def test_an_unchanged_rerun_queues_nothing(tmp_path: Path):
    plan = _plan(2)
    project = _project(tmp_path, plan)
    root = tmp_path / "comfyout"

    _run_clips(project, plan, root, [])
    calls: list[str] = []
    _run_clips(project, plan, root, calls)
    assert calls == []


def test_only_the_edited_beat_is_re_encoded_and_resampled(tmp_path: Path):
    plan = _plan(3)
    project = _project(tmp_path, plan)
    root = tmp_path / "comfyout"
    _run_clips(project, plan, root, [])

    edited = plan.model_copy(
        update={
            "beats": [
                plan.beats[0],
                plan.beats[1].model_copy(
                    update={"subject_motion": "He turns away and the light swings wide."}
                ),
                plan.beats[2],
            ]
        }
    )
    _drop_clips(project, plan)

    calls: list[str] = []
    fake = _run_clips(project, edited, root, calls)

    assert calls == ["motion-text", "motion-sample", "motion-decode"]
    encodes = [
        n for n in fake.batches["motion-text"].values()
        if n["class_type"] == "CLIPTextEncode"
    ]
    samplers = [
        n for n in fake.batches["motion-sample"].values()
        if n["class_type"] == "SamplerCustomAdvanced"
    ]
    decodes = [
        n for n in fake.batches["motion-decode"].values()
        if n["class_type"] == "SaveVideo"
    ]
    assert len(encodes) == 1, "only the edited prompt should be re-encoded"
    assert len(samplers) == 2, "two passes for one clip, not three clips"
    assert len(decodes) == 3, "every clip still needs decoding — the mp4s are gone"


def test_latents_are_kept_in_the_project_not_only_in_comfy_scratch(tmp_path: Path):
    """Comfy scratch is shared and gets cleaned; the project is what resumes."""
    from content_machine.video_client import motion_scratch_dir

    plan = _plan(1)
    project = _project(tmp_path, plan)
    _run_clips(project, plan, tmp_path / "comfyout", [])

    store = motion_scratch_dir(project)
    for name in ("vlat_0000.latent", "alat_0000.latent", "cond_0000.conditioning"):
        assert (store / name).is_file(), f"{name} was not harvested"
        assert (store / f"{name}.meta").is_file(), f"{name} was not stamped"


# --- preview gate -----------------------------------------------------------


def test_preview_spreads_across_the_video_rather_than_taking_the_first_n():
    """Consecutive beats share a location and cast, so the first three would
    answer the same question three times."""
    from content_machine.video_client import preview_beats

    plan = _plan(15)
    assert [b.scene_id for b in preview_beats(plan, 3)] == [0, 7, 14]
    assert [b.scene_id for b in preview_beats(plan, 1)] == [0]


def test_preview_never_asks_for_more_beats_than_exist():
    from content_machine.video_client import preview_beats

    plan = _plan(2)
    assert len(preview_beats(plan, 5)) == 2
    assert len(preview_beats(plan, 0)) == 1


def test_preview_renders_only_the_sample(tmp_path: Path):
    """The whole point: a preview of every beat costs 85% of the run."""
    from content_machine.video_client import generate_clips

    plan = _plan(5)
    project = _project(tmp_path, plan)
    root = tmp_path / "comfyout"
    calls: list[str] = []
    fake = _FakeComfy(root, calls)
    with patch("content_machine.video_client.ComfyClient", return_value=fake), patch(
        "content_machine.video_client._cfg",
        return_value={"preview_beats": 2, "negative_prompt": "x", "resume": True},
    ):
        generate_clips(project, plan=plan, preview=True)

    decodes = [
        n for n in fake.batches["motion-decode"].values()
        if n["class_type"] == "SaveVideo"
    ]
    assert len(decodes) == 2, "preview should render the sample, not the whole plan"


def test_a_plan_made_for_stills_is_refused_by_the_text_source(tmp_path: Path):
    """Beats planned against a start frame carry no blocking; rendering them as
    text would produce a prompt that places nobody."""
    from content_machine.video_client import generate_clips

    plan = _plan(2)  # no blocking — planned under source=image
    project = _project(tmp_path, plan)
    with patch("content_machine.video_client.motion_source", return_value="text"):
        with pytest.raises(RuntimeError, match="plan-motion"):
            generate_clips(project, plan=plan)


# --- paths handed to ComfyUI ------------------------------------------------


def test_every_path_given_to_comfyui_is_absolute(tmp_path: Path, monkeypatch):
    """ComfyUI runs from its own working directory. A relative project path —
    the normal way to type one — reaches it as a path it cannot resolve, and the
    phase dies partway through. Every test above uses an absolute tmp_path, which
    is exactly why this slipped through.
    """
    from content_machine.video_client import generate_clips

    plan = _plan(2)
    _project(tmp_path, plan)
    monkeypatch.chdir(tmp_path.parent)
    relative = Path(tmp_path.name)
    assert not relative.is_absolute()

    root = tmp_path / "comfyout"
    fake = _FakeComfy(root, [])
    with patch("content_machine.video_client.ComfyClient", return_value=fake):
        generate_clips(relative, plan=plan)

    given = [
        node["inputs"]["path"]
        for batch in fake.batches.values()
        for node in batch.values()
        if isinstance(node["inputs"].get("path"), str) and node["inputs"]["path"]
    ]
    assert given, "no Load* path overrides were set at all"
    for path in given:
        assert Path(path).is_absolute(), f"relative path handed to ComfyUI: {path}"
