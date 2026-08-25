from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from content_machine.models import MotionBeat
from content_machine.video_client import (
    _DECODE_BRANCH,
    _DECODE_SHARED,
    _PhaseArtifacts,
    _SAMPLE_BRANCH,
    _SAMPLE_SHARED,
    _TEXT_BRANCH,
    _TEXT_SHARED,
    _branch,
    _resolve_conditionings,
    _shared,
    _stage_start_frames,
    clip_signature,
)

WORKFLOWS = Path(__file__).resolve().parents[1] / "comfy-ui"

PHASES = {
    "text": (_TEXT_BRANCH, _TEXT_SHARED),
    "sample": (_SAMPLE_BRANCH, _SAMPLE_SHARED),
    "decode": (_DECODE_BRANCH, _DECODE_SHARED),
}


def _wf(name: str) -> dict:
    return json.loads((WORKFLOWS / f"ltx_{name}.json").read_text())


def _beat(scene_id: int = 3, **overrides) -> MotionBeat:
    base = dict(
        scene_id=scene_id,
        start=0.0,
        end=5.0,
        seconds=5.0,
        frames=121,
        subject_motion="He lifts the lantern and the light swings across the wall.",
        camera="Slow push in.",
        hold="The lantern keeps its dented brass hood throughout.",
        ambience="wind against shutters throughout",
        effects="metal handle creaking",
        seed=1234,
    )
    base.update(overrides)
    return MotionBeat(**base)


# --- workflow / branch plumbing -------------------------------------------


@pytest.mark.parametrize("phase", list(PHASES), ids=list(PHASES))
def test_every_node_is_either_shared_or_cloned_per_clip(phase: str):
    """A node in neither set would silently be dropped from the batch."""
    wf = _wf(phase)
    branch, shared = PHASES[phase]
    assert set(wf) == branch | shared


@pytest.mark.parametrize("phase", list(PHASES), ids=list(PHASES))
def test_shared_nodes_are_present(phase: str):
    branch, shared = PHASES[phase]
    assert _shared(_wf(phase), shared, phase).keys() == shared


def test_missing_shared_node_is_a_clear_error():
    with pytest.raises(RuntimeError, match="missing shared node"):
        _shared({"20": {"inputs": {}}}, {"149"}, "text")


def test_branch_rewires_internal_links_and_leaves_loaders_shared():
    """That loaders stay un-cloned IS the batching: one model load per phase."""
    wf = _wf("sample")
    out = _branch(wf, _SAMPLE_BRANCH, 2)

    assert out["357_2"]["inputs"]["latent"] == ["356_2", 0]   # clone → clone
    assert out["357_2"]["inputs"]["vae"] == ["385", 0]        # clone → shared VAE
    assert out["388_2"]["inputs"]["model"] == ["405", 0]      # clone → shared UNet
    assert out["344_2"]["inputs"]["sigmas"] == ["397", 0]     # clone → shared sigmas


def test_branch_leaves_the_source_workflow_untouched():
    wf = _wf("sample")
    before = json.dumps(wf, sort_keys=True)
    _branch(wf, _SAMPLE_BRANCH, 0)
    assert json.dumps(wf, sort_keys=True) == before


def test_sample_phase_wires_both_passes_off_one_start_frame():
    """Pass 2 re-encodes the same preprocessed still — that is what folding the
    encode into this phase buys, and what makes the latent hand-off safe."""
    out = _branch(_wf("sample"), _SAMPLE_BRANCH, 0)
    assert out["357_0"]["inputs"]["image"] == ["350_0", 0]
    assert out["349_0"]["inputs"]["image"] == ["350_0", 0]
    # Only plain (non-nested, mask-free) latents cross the phase boundary.
    assert out["205_0"]["inputs"]["samples"] == ["369_0", 0]
    assert out["206_0"]["inputs"]["samples"] == ["369_0", 1]


# --- resume signature ------------------------------------------------------


def test_signature_changes_with_anything_that_changes_the_clip(tmp_path: Path):
    still = tmp_path / "scene_0003.png"
    still.write_bytes(b"x" * 100)
    beat = _beat()
    base = clip_signature(beat, still, width=1280, height=704)

    assert clip_signature(beat, still, width=704, height=1216) != base
    assert clip_signature(_beat(frames=97), still, width=1280, height=704) != base
    assert clip_signature(_beat(seed=9), still, width=1280, height=704) != base
    assert (
        clip_signature(
            _beat(subject_motion="He drops the lantern and the light dies out."),
            still,
            width=1280,
            height=704,
        )
        != base
    )
    still.write_bytes(b"y" * 200)
    assert clip_signature(beat, still, width=1280, height=704) != base


def test_signature_is_stable_for_an_unchanged_clip(tmp_path: Path):
    still = tmp_path / "scene_0003.png"
    still.write_bytes(b"x" * 100)
    beat = _beat()
    assert clip_signature(beat, still, width=1280, height=704) == clip_signature(
        beat, still, width=1280, height=704
    )


# --- scratch hygiene -------------------------------------------------------


def test_pre_existing_scratch_from_an_earlier_run_is_ignored(tmp_path: Path):
    """ComfyUI never overwrites — it appends a counter — so 'newest' alone would
    happily decode a failed run's latent into the wrong clip."""
    (tmp_path / "vlat_0003_00001_.latent").write_bytes(b"old")
    watch = _PhaseArtifacts(tmp_path, ["vlat_0003"])

    assert watch.find("vlat_0003") is None
    assert watch.ready() == (0, 1, None)
    with pytest.raises(FileNotFoundError, match="newer"):
        watch.require("vlat_0003", "video latent")

    fresh = tmp_path / "vlat_0003_00002_.latent"
    fresh.write_bytes(b"new")
    assert watch.require("vlat_0003", "video latent") == fresh
    assert watch.ready() == (1, 1, "vlat_0003")


def test_scene_ids_do_not_collide_on_a_prefix(tmp_path: Path):
    (tmp_path / "clip_0031_00001_.mp4").write_bytes(b"other clip")
    watch = _PhaseArtifacts(tmp_path, ["clip_0003"])
    assert watch.find("clip_0003") is None


# --- start frames ----------------------------------------------------------


def test_start_frames_are_staged_where_loadimage_can_see_them(tmp_path: Path):
    still = tmp_path / "images" / "scene_003.png"
    still.parent.mkdir()
    still.write_bytes(b"png")
    client = type("C", (), {"input_dir": tmp_path / "comfy-input"})()
    (tmp_path / "comfy-input").mkdir()

    subfolder = _stage_start_frames(client, "proj-abc", [_beat()], {3: still})

    staged = tmp_path / "comfy-input" / subfolder / "scene_0003.png"
    assert staged.read_bytes() == b"png"
    assert subfolder == "cm/proj-abc/motion"


def test_missing_comfy_input_dir_says_what_to_fix(tmp_path: Path):
    client = type("C", (), {"input_dir": tmp_path / "nope"})()
    with pytest.raises(FileNotFoundError, match="input_dir"):
        _stage_start_frames(client, "proj", [_beat()], {3: tmp_path / "x.png"})


# --- batching --------------------------------------------------------------


class _FakeClient:
    """Stands in for ComfyUI: records the batch and writes what it would save."""

    def __init__(self, scratch: Path, stems: list[str]) -> None:
        self.scratch = scratch
        self.stems = stems
        self.batches: list[dict] = []

    def _execute_prompt(self, batch, **kwargs):
        self.batches.append(batch)
        for stem in self.stems:
            suffix = ".conditioning" if stem.startswith("cond") else ".latent"
            (self.scratch / f"{stem}_00001_{suffix}").write_bytes(b"x")


def test_text_phase_encodes_the_negative_once_for_the_whole_batch(tmp_path: Path):
    """The negative never varies per clip, and Gemma is 14.6 GB of model time."""
    beats = [_beat(scene_id=i) for i in range(4)]
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    stems = [f"cond_{b.scene_id:04d}" for b in beats] + ["cond_negative"]
    client = _FakeClient(scratch, stems)

    with patch(
        "content_machine.video_client._cfg",
        return_value={"negative_prompt": "ugly, cartoon"},
    ):
        conds = _resolve_conditionings(client, beats, "proj", scratch, tmp_path)

    batch = client.batches[0]
    encodes = [n for n in batch.values() if n["class_type"] == "CLIPTextEncode"]
    loaders = [n for n in batch.values() if n["class_type"] == "CLIPLoader"]
    assert len(encodes) == len(beats) + 1
    assert len(loaders) == 1, "one Gemma load for the whole batch"
    assert sum(1 for n in encodes if n["inputs"]["text"] == "ugly, cartoon") == 1
    assert set(conds) == {0, 1, 2, 3, -1}
    # Harvested into the project, not left in Comfy scratch.
    assert all(p.is_file() and tmp_path in p.parents for p in conds.values())


def test_conditionings_are_reused_on_a_second_run(tmp_path: Path):
    """Re-encoding an unchanged prompt is pure waste — Gemma is the 14.6 GB load."""
    beats = [_beat(scene_id=i) for i in range(3)]
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    stems = [f"cond_{b.scene_id:04d}" for b in beats] + ["cond_negative"]

    with patch("content_machine.video_client._cfg", return_value={"negative_prompt": "x"}):
        first = _FakeClient(scratch, stems)
        _resolve_conditionings(first, beats, "proj", scratch, tmp_path)
        second = _FakeClient(scratch, stems)
        conds = _resolve_conditionings(second, beats, "proj", scratch, tmp_path)

    assert second.batches == [], "nothing should be queued when every prompt is current"
    assert set(conds) == {0, 1, 2, -1}


def test_a_changed_prompt_re_encodes_only_that_clip(tmp_path: Path):
    beats = [_beat(scene_id=i) for i in range(3)]
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    stems = [f"cond_{b.scene_id:04d}" for b in beats] + ["cond_negative"]

    with patch("content_machine.video_client._cfg", return_value={"negative_prompt": "x"}):
        _resolve_conditionings(_FakeClient(scratch, stems), beats, "proj", scratch, tmp_path)
        changed = [
            beats[0],
            beats[1].model_copy(update={"subject_motion": "He sets the lantern down slowly."}),
            beats[2],
        ]
        client = _FakeClient(scratch, stems)
        _resolve_conditionings(client, changed, "proj", scratch, tmp_path)

    encodes = [
        n for n in client.batches[0].values() if n["class_type"] == "CLIPTextEncode"
    ]
    assert len(encodes) == 1, "only the edited prompt is re-encoded"
