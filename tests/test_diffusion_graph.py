"""The built diffusion graph must be wireable, not merely built.

870 tests passed while the workflow linked KSampler.seed to another KSampler's
LATENT output. Nothing looked at the graph, so the first thing to notice was
ComfyUI, on a rented GPU, six minutes after provisioning finished:

    node 10003 KSampler.seed received_type(LATENT) mismatch input_type(INT)

The cause: `seed` and `sampler` both named node 17 once the rgthree Seed node
was removed, and every branch key is cloned as a node of its own.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from content_machine.comfy_client import ComfyClient
from content_machine.models import ImageJob

TEMPLATE = json.loads(Path("comfy-ui/krea2_diffusion.json").read_text())


def _jobs(n: int) -> list[ImageJob]:
    return [
        ImageJob(scene_id=i, prompt="p", filename=f"scene_{i:03d}",
                 seed=1000 + i, width=1280, height=720)
        for i in range(n)
    ]


def _build(n: int) -> dict:
    client = ComfyClient(backend="krea2")
    return client.build_diffusion_workflow(
        _jobs(n),
        project_slug="proj",
        conditioning_paths={f"scene_{i:03d}": f"/c/{i}.conditioning" for i in range(n)},
        template=json.loads(json.dumps(TEMPLATE)),
    )


@pytest.mark.parametrize("n", [1, 2, 5])
def test_every_sampler_seed_is_a_number(n):
    """A link here is the bug: ComfyUI wants an INT and got a LATENT."""
    wf = _build(n)
    samplers = [
        (nid, node) for nid, node in wf.items()
        if isinstance(node, dict) and node.get("class_type") == "KSampler"
    ]
    assert len(samplers) == n, f"expected {n} samplers, got {len(samplers)}"
    for nid, node in samplers:
        seed = node["inputs"]["seed"]
        assert isinstance(seed, int), (
            f"node {nid} seed is {seed!r} — a link, not a number"
        )


def test_each_job_gets_its_own_seed():
    wf = _build(3)
    seeds = sorted(
        n["inputs"]["seed"] for n in wf.values()
        if isinstance(n, dict) and n.get("class_type") == "KSampler"
    )
    assert seeds == [1000, 1001, 1002]


def test_no_input_links_to_a_node_that_does_not_exist():
    wf = _build(3)
    for nid, node in wf.items():
        if not isinstance(node, dict):
            continue
        for field, value in (node.get("inputs") or {}).items():
            if isinstance(value, list) and value and isinstance(value[0], str):
                assert value[0] in wf, (
                    f"node {nid}.{field} links to missing node {value[0]!r}"
                )


def test_no_node_takes_its_own_output_as_an_input():
    wf = _build(2)
    for nid, node in wf.items():
        if not isinstance(node, dict):
            continue
        for field, value in (node.get("inputs") or {}).items():
            if isinstance(value, list) and value and value[0] == nid:
                pytest.fail(f"node {nid}.{field} links to itself")


def test_a_sampler_is_never_cloned_twice_for_one_job():
    """seed and sampler both naming node 17 produced exactly this."""
    wf = _build(1)
    samplers = [
        nid for nid, n in wf.items()
        if isinstance(n, dict) and n.get("class_type") == "KSampler"
    ]
    assert len(samplers) == 1, f"one job produced {len(samplers)} samplers"


def test_seed_is_not_a_branch_key():
    """It is an input on the sampler; listing it clones a node a second time."""
    from content_machine.comfy_client import _DIFFUSION_BRANCH_KEYS

    assert "seed" not in _DIFFUSION_BRANCH_KEYS
    assert "sampler" in _DIFFUSION_BRANCH_KEYS
