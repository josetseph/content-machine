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
