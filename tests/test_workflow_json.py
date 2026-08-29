"""Structural checks on the shipped ComfyUI API workflows.

These catch the failure mode that costs the most time: a typo in a node id or a
dangling link that ComfyUI only rejects after you have queued a multi-hour job.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

WORKFLOW_DIR = Path(__file__).resolve().parents[1] / "comfy-ui"
WORKFLOWS = sorted(WORKFLOW_DIR.glob("*.json"))

ACE_PHASES = {
    "ace_encode.json": ("SaveConditioning",),
    "ace_sample.json": ("SaveLatentAtomic",),
    "ace_decode.json": ("SaveAudioAdvanced",),
}

MMH3_PHASES = {
    "mmh3_text.json": ("ClipProjLoader", "SaveConditioning"),
    "mmh3_render.json": ("UnetLoaderGGUF", "SaveVideo"),
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_is_api_format_with_resolvable_links(path: Path):
    wf = _load(path)
    assert wf, f"{path.name} is empty"

    for node_id, node in wf.items():
        assert isinstance(node, dict), f"{path.name}:{node_id} is not an object"
        assert node.get("class_type"), f"{path.name}:{node_id} has no class_type"
        assert isinstance(node.get("inputs", {}), dict)

        for field, value in node.get("inputs", {}).items():
            # A link is [source_node_id, output_index].
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                src, slot = value
                assert src in wf, (
                    f"{path.name}:{node_id}.{field} links to missing node {src!r}"
                )
                assert isinstance(slot, int) and slot >= 0, (
                    f"{path.name}:{node_id}.{field} has bad output slot {slot!r}"
                )


@pytest.mark.parametrize("name,terminals", ACE_PHASES.items(), ids=list(ACE_PHASES))
def test_ace_phase_writes_its_expected_artifacts(name: str, terminals: tuple[str, ...]):
    wf = _load(WORKFLOW_DIR / name)
    present = {n["class_type"] for n in wf.values()}
    for terminal in terminals:
        assert terminal in present, f"{name} must contain a {terminal} node"


def test_ace_phases_load_exactly_one_heavy_model_each():
    """The point of the split: batch every song through one model load per phase."""
    heavy = {"DualCLIPLoader", "CLIPLoader", "UNETLoader", "VAELoader"}
    for name in ACE_PHASES:
        wf = _load(WORKFLOW_DIR / name)
        loaders = [n["class_type"] for n in wf.values() if n["class_type"] in heavy]
        assert len(loaders) == 1, f"{name} loads {loaders}, expected exactly one"


def test_ace_sample_builds_its_own_latent():
    """ACE's encode node has no `seconds` output, so the empty latent is independent:
    it belongs in the sample phase and needs no model loaded."""
    enc = _load(WORKFLOW_DIR / "ace_encode.json")
    smp = _load(WORKFLOW_DIR / "ace_sample.json")
    assert not any(n["class_type"].startswith("EmptyAceStep") for n in enc.values())
    empty = next(v for v in smp.values() if v["class_type"].startswith("EmptyAceStep"))
    # seconds must be a literal the pipeline patches, not a link
    assert not isinstance(empty["inputs"]["seconds"], list)


def test_ace_sample_uses_turbo_step_count():
    """8 steps / cfg 1.0 / shift 3.0 — the official turbo template's settings."""
    wf = _load(WORKFLOW_DIR / "ace_sample.json")
    ks = next(v for v in wf.values() if v["class_type"] == "KSampler")
    assert ks["inputs"]["steps"] == 8
    assert ks["inputs"]["cfg"] == 1.0
    shift = next(v for v in wf.values() if v["class_type"] == "ModelSamplingAuraFlow")
    assert shift["inputs"]["shift"] == 3.0


@pytest.mark.parametrize("name,terminals", MMH3_PHASES.items(), ids=list(MMH3_PHASES))
def test_mmh3_phase_writes_its_expected_artifacts(name: str, terminals: tuple[str, ...]):
    kinds = {n["class_type"] for n in _load(WORKFLOW_DIR / name).values()}
    for terminal in terminals:
        assert terminal in kinds, f"{name} should contain {terminal}"


def test_the_encoder_is_absent_from_the_render_phase():
    """Splitting the phases only pays if the render never loads the encoder: the
    DiT will not fit beside 8 GB of Qwen3-VL on this machine."""
    kinds = {n["class_type"] for n in _load(WORKFLOW_DIR / "mmh3_render.json").values()}
    assert "ClipProjLoader" not in kinds


def test_the_transformer_is_absent_from_the_encode_phase():
    kinds = {n["class_type"] for n in _load(WORKFLOW_DIR / "mmh3_text.json").values()}
    assert "UnetLoaderGGUF" not in kinds


def test_sampling_and_decoding_stay_in_one_phase():
    """The joint audio-video latent is a nested tensor and SaveLatentAtomic
    writes `samples` alone, so splitting these would drop the audio silently and
    every clip would come back mute."""
    kinds = {n["class_type"] for n in _load(WORKFLOW_DIR / "mmh3_render.json").values()}
    assert {"SamplerCustomAdvanced", "VAEDecode", "VAEDecodeAudio"} <= kinds
    assert "SaveLatentAtomic" not in kinds


def test_the_render_phase_conditions_from_disk():
    """That is what makes it a phase — the conditioning was built earlier and
    the encoder is already unloaded."""
    kinds = {n["class_type"] for n in _load(WORKFLOW_DIR / "mmh3_render.json").values()}
    assert "LoadConditioning" in kinds


def test_the_encode_phase_can_take_a_reference():
    """A reference-to-video graph with no LoadImage renders a prompt with no
    cast, which is the one thing this pipeline exists to prevent."""
    kinds = {n["class_type"] for n in _load(WORKFLOW_DIR / "mmh3_text.json").values()}
    assert "LoadImage" in kinds
    assert "MiniMaxH3ReferenceToVideo" in kinds


def test_the_turbo_lora_and_its_step_count_ship_together():
    """4 steps without the LoRA is noise and 20 with it is waste, so the two are
    only correct as a pair."""
    wf = _load(WORKFLOW_DIR / "mmh3_render.json")
    kinds = {n["class_type"] for n in wf.values()}
    assert "LoraLoaderModelOnly" in kinds
    sched = [n for n in wf.values() if n["class_type"] == "BasicScheduler"]
    assert sched and int(sched[0]["inputs"]["steps"]) <= 8
