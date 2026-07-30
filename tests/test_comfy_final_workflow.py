import json

import pytest

from content_machine.comfy_client import (
    COMFYUI_MAX_SEED,
    DEFAULT_WORKFLOW_PATCH,
    ComfyClient,
    clamp_comfy_seed,
)
from content_machine.config import repo_root
from content_machine.models import ImageJob


def _client_with_zimage() -> ComfyClient:
    client = ComfyClient.__new__(ComfyClient)
    client.cfg = {
        "image_backend": "zimage",
        "backends": {
            "zimage": {
                "workflow": "comfy-ui/zimage.json",
                "workflow_patch": {
                    "prompt": ["20", "text"],
                    "seed": ["54", "seed"],
                    "prefix": ["151", "filename_prefix"],
                    "width": ["167", "width"],
                    "height": ["167", "height"],
                    "zero_out": ["182", "conditioning"],
                    "sampler": ["17", "positive"],
                    "decode": ["11", "samples"],
                    "save": ["151", "images"],
                },
            },
            "krea2": {"workflow": "comfy-ui/krea2.json"},
        },
    }
    client.backend = "zimage"
    return client


def test_clamp_comfy_seed_within_bounds():
    huge = 526350009861971515
    clamped = clamp_comfy_seed(huge)
    assert 0 <= clamped < COMFYUI_MAX_SEED


def test_workflow_path_resolves_config_value():
    client = ComfyClient.__new__(ComfyClient)
    client.cfg = {"workflow": "comfy-ui/zimage.json"}
    client.backend = "zimage"
    assert client._workflow_path() == repo_root() / "comfy-ui" / "zimage.json"


def test_workflow_path_resolves_backend():
    client = ComfyClient.__new__(ComfyClient)
    client.cfg = {
        "image_backend": "zimage",
        "backends": {
            "zimage": {"workflow": "comfy-ui/zimage.json"},
            "krea2": {"workflow": "comfy-ui/krea2.json"},
        },
    }
    client.backend = "krea2"
    assert client._workflow_path() == repo_root() / "comfy-ui" / "krea2.json"


def test_default_workflow_patch_targets_shared_txt2img_nodes():
    assert DEFAULT_WORKFLOW_PATCH["prompt"] == ("20", "text")
    assert DEFAULT_WORKFLOW_PATCH["seed"] == ("54", "seed")
    assert DEFAULT_WORKFLOW_PATCH["width"] == ("167", "width")
    assert DEFAULT_WORKFLOW_PATCH["height"] == ("167", "height")
    assert "negative" not in DEFAULT_WORKFLOW_PATCH
    for name in ("zimage.json", "krea2.json"):
        wf = json.loads((repo_root() / "comfy-ui" / name).read_text())
        assert "167" in wf
        assert wf["167"]["class_type"] == "EmptySD3LatentImage"
        assert wf["20"]["class_type"] == "CLIPTextEncode"
        assert wf["151"]["class_type"] == "SaveImage"
        assert wf["182"]["class_type"] == "ConditioningZeroOut"
        assert "153" not in wf  # no negative CLIP encode


def test_build_n1_has_no_sync_barrier():
    client = _client_with_zimage()
    template = json.loads((repo_root() / "comfy-ui" / "zimage.json").read_text())
    job = ImageJob(
        scene_id=0,
        prompt="A fox on a path.",
        seed=42,
        filename="scene_000",
        width=1280,
        height=720,
    )
    wf = client.build_txt2img_workflow([job], template=template)
    assert not any(
        n.get("class_type") == "SyncBarrierN" for n in wf.values()
    )
    encodes = [
        nid for nid, n in wf.items() if n.get("class_type") == "CLIPTextEncode"
    ]
    zeros = [
        nid for nid, n in wf.items() if n.get("class_type") == "ConditioningZeroOut"
    ]
    saves = [nid for nid, n in wf.items() if n.get("class_type") == "SaveImage"]
    assert len(encodes) == 1
    assert len(zeros) == 1
    assert len(saves) == 1
    assert wf[encodes[0]]["inputs"]["text"] == job.prompt
    assert wf[saves[0]]["inputs"]["filename_prefix"] == "scene_000"
    # Seed applied
    seeds = [
        nid for nid, n in wf.items() if n.get("class_type") == "Seed (rgthree)"
    ]
    assert len(seeds) == 1
    assert wf[seeds[0]]["inputs"]["seed"] == 42


def test_build_n3_has_sync_barriers_and_unique_prefixes():
    client = _client_with_zimage()
    template = json.loads((repo_root() / "comfy-ui" / "zimage.json").read_text())
    jobs = [
        ImageJob(
            scene_id=i,
            prompt=f"Prompt {i}",
            seed=100 + i,
            filename=f"scene_{i:03d}",
            width=1280,
            height=720,
        )
        for i in range(3)
    ]
    wf = client.build_txt2img_workflow(jobs, template=template)
    barriers = [
        nid for nid, n in wf.items() if n.get("class_type") == "SyncBarrierN"
    ]
    assert len(barriers) == 2
    encodes = [
        nid for nid, n in wf.items() if n.get("class_type") == "CLIPTextEncode"
    ]
    saves = [nid for nid, n in wf.items() if n.get("class_type") == "SaveImage"]
    seeds = [
        nid for nid, n in wf.items() if n.get("class_type") == "Seed (rgthree)"
    ]
    assert len(encodes) == 3
    assert len(saves) == 3
    assert len(seeds) == 3
    prefixes = {wf[s]["inputs"]["filename_prefix"] for s in saves}
    assert prefixes == {"scene_000", "scene_001", "scene_002"}
    seed_vals = {wf[s]["inputs"]["seed"] for s in seeds}
    assert seed_vals == {100, 101, 102}
    # CLIP barrier has in_1..in_3
    clip_b = next(
        n for n in wf.values()
        if n.get("class_type") == "SyncBarrierN" and "CLIP" in n.get("_meta", {}).get("title", "")
    )
    assert "in_1" in clip_b["inputs"] and "in_3" in clip_b["inputs"]


def test_patch_delegates_to_builder():
    client = _client_with_zimage()
    template = json.loads((repo_root() / "comfy-ui" / "zimage.json").read_text())
    job = ImageJob(
        scene_id=1,
        prompt="A medium shot of an adult farmer.",
        seed=42,
        filename="scene_001",
        width=1344,
        height=768,
    )
    patched = client._patch(template, job)
    assert patched["167"]["inputs"]["width"] == 1344
    assert patched["167"]["inputs"]["height"] == 768
    encodes = [
        n for n in patched.values() if n.get("class_type") == "CLIPTextEncode"
    ]
    assert encodes[0]["inputs"]["text"] == job.prompt


def test_patch_rejects_reference_image():
    client = _client_with_zimage()
    template = json.loads((repo_root() / "comfy-ui" / "zimage.json").read_text())
    job = ImageJob(
        scene_id=1,
        prompt="pos",
        seed=1,
        filename="f",
        reference_image="ref.png",
    )
    with pytest.raises(ValueError, match="reference_image is not supported"):
        client.build_txt2img_workflow([job], template=template)


def test_generate_image_queues_and_copies_output(tmp_path, monkeypatch):
    client = ComfyClient.__new__(ComfyClient)
    client.base_url = "http://127.0.0.1:8188"
    client.output_dir = tmp_path
    client.input_dir = tmp_path
    client.cfg = {
        "backends": {
            "zimage": {
                "workflow": "comfy-ui/zimage.json",
                "workflow_patch": dict(DEFAULT_WORKFLOW_PATCH),
            }
        }
    }
    client.backend = "zimage"

    queued: list[str] = []

    def fake_build(jobs, template=None):
        return {"ok": True}

    def fake_queue(workflow):
        queued.append("queued")
        return "prompt-1"

    def fake_wait(prompt_id, timeout=7200.0):
        pass

    out_png = tmp_path / "shot_00001_.png"
    out_png.write_bytes(b"png")

    monkeypatch.setattr(client, "build_txt2img_workflow", fake_build)
    monkeypatch.setattr(client, "queue_prompt", fake_queue)
    monkeypatch.setattr(client, "wait_for_prompt", fake_wait)
    monkeypatch.setattr(client, "find_output_image", lambda prefix: out_png)

    job = ImageJob(scene_id=0, prompt="p", seed=1, filename="shot")
    dest = tmp_path / "dest.png"
    path, _ = client.generate_image(job, dest, force=True)
    assert path == dest
    assert queued == ["queued"]
    assert dest.exists()


def test_generate_images_batch_one_prompt(tmp_path, monkeypatch):
    client = _client_with_zimage()
    client.output_dir = tmp_path
    client.base_url = "http://127.0.0.1:8188"

    queued: list[dict] = []

    def fake_build(jobs, template=None):
        return {"n": len(jobs)}

    def fake_queue(workflow):
        queued.append(workflow)
        return "batch-1"

    def fake_wait(prompt_id, timeout=7200.0):
        pass

    def fake_find(prefix):
        p = tmp_path / f"{prefix}_00001_.png"
        p.write_bytes(b"png")
        return p

    monkeypatch.setattr(client, "build_txt2img_workflow", fake_build)
    monkeypatch.setattr(client, "queue_prompt", fake_queue)
    monkeypatch.setattr(client, "wait_for_prompt", fake_wait)
    monkeypatch.setattr(client, "find_output_image", fake_find)

    jobs = [
        ImageJob(scene_id=0, prompt="a", seed=1, filename="scene_000"),
        ImageJob(scene_id=1, prompt="b", seed=2, filename="scene_001"),
    ]
    images_dir = tmp_path / "images"
    paths = client.generate_images_batch(jobs, images_dir, force=True)
    assert len(queued) == 1
    assert queued[0]["n"] == 2
    assert len(paths) == 2
    assert all(p.exists() for p in paths)
