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

LTX_PHASES = {
    "ltx_text.json": ("CLIPLoader", "SaveConditioning"),
    "ltx_sample.json": ("UnetLoaderGGUF", "SaveLatentAtomic"),
    "ltx_decode.json": ("VAEDecodeTiled", "SaveVideo"),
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


@pytest.mark.parametrize("name,terminals", LTX_PHASES.items(), ids=list(LTX_PHASES))
def test_ltx_phase_writes_its_expected_artifacts(name: str, terminals: tuple[str, ...]):
    wf = _load(WORKFLOW_DIR / name)
    present = {n["class_type"] for n in wf.values()}
    for terminal in terminals:
        assert terminal in present, f"{name} must contain a {terminal} node"


def test_the_text_encoder_is_loaded_in_exactly_one_ltx_phase():
    """Gemma is 14.6 GB. Batching every motion prompt through one load of it is
    the single biggest win in the split (-59% on the text phase, measured)."""
    with_clip = [
        name
        for name in LTX_PHASES
        if any(n["class_type"] == "CLIPLoader" for n in _load(WORKFLOW_DIR / name).values())
    ]
    assert with_clip == ["ltx_text.json"]


def test_the_transformer_is_absent_from_the_decode_phase():
    """Decode is 28% of a clip. It runs with no 8 GB transformer resident."""
    wf = _load(WORKFLOW_DIR / "ltx_decode.json")
    assert not any(n["class_type"] == "UnetLoaderGGUF" for n in wf.values())


def test_ltx_sample_keeps_both_passes_in_one_phase():
    """Pass 2 needs the same preprocessed start frame and the video VAE, so
    splitting it out would mean round-tripping a masked, nested AV latent —
    which SaveLatentAtomic cannot represent."""
    wf = _load(WORKFLOW_DIR / "ltx_sample.json")
    samplers = [n for n in wf.values() if n["class_type"] == "SamplerCustomAdvanced"]
    inplace = [n for n in wf.values() if n["class_type"] == "LTXVImgToVideoInplace"]
    assert len(samplers) == 2
    assert len(inplace) == 2
    assert any(n["class_type"] == "LTXVLatentUpsampler" for n in wf.values())


def test_only_plain_latents_cross_the_phase_boundary():
    """Both saved latents come out of a Separate node, never a Concat: a joint AV
    latent is a nested tensor and would not survive the safetensors round-trip."""
    wf = _load(WORKFLOW_DIR / "ltx_sample.json")
    saves = [n for n in wf.values() if n["class_type"] == "SaveLatentAtomic"]
    assert len(saves) == 2
    for save in saves:
        source = wf[save["inputs"]["samples"][0]]
        assert source["class_type"] == "LTXVSeparateAVLatent"


def test_ltx_decode_uses_the_measured_tiling():
    """1024/32/64/8 — -24.6% on decode against the 512/64/64/16 default."""
    wf = _load(WORKFLOW_DIR / "ltx_decode.json")
    tiled = next(v for v in wf.values() if v["class_type"] == "VAEDecodeTiled")
    assert [
        tiled["inputs"]["tile_size"],
        tiled["inputs"]["overlap"],
        tiled["inputs"]["temporal_size"],
        tiled["inputs"]["temporal_overlap"],
    ] == [1024, 32, 64, 8]


def test_ltx_sample_conditions_from_disk_not_from_clip():
    """The sample phase must not pull the text encoder back in behind our backs."""
    wf = _load(WORKFLOW_DIR / "ltx_sample.json")
    cond = next(v for v in wf.values() if v["class_type"] == "LTXVConditioning")
    for slot in ("positive", "negative"):
        assert wf[cond["inputs"][slot][0]]["class_type"] == "LoadConditioning"
