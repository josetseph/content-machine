import json

import pytest

from content_machine.comfy_client import ComfyClient, COMFYUI_MAX_SEED, DEFAULT_WORKFLOW_PATCH, clamp_comfy_seed
from content_machine.config import repo_root
from content_machine.models import ImageJob


def test_clamp_comfy_seed_within_bounds():
    huge = 526350009861971515
    clamped = clamp_comfy_seed(huge)
    assert 0 <= clamped < COMFYUI_MAX_SEED


def test_workflow_path_resolves_config_value():
    client = ComfyClient.__new__(ComfyClient)
    client.cfg = {"workflow": "comfy-ui/Final.json"}
    assert client._workflow_path() == repo_root() / "comfy-ui" / "Final.json"


def test_default_workflow_patch_targets_final_json_nodes():
    assert DEFAULT_WORKFLOW_PATCH["prompt"] == ("20", "text")
    assert DEFAULT_WORKFLOW_PATCH["seed"] == ("54", "seed")
    assert DEFAULT_WORKFLOW_PATCH["width"] == ("167", "width")
    assert DEFAULT_WORKFLOW_PATCH["height"] == ("167", "height")
    wf = json.loads((repo_root() / "comfy-ui" / "Final.json").read_text())
    assert "167" in wf
    assert wf["167"]["class_type"] == "EmptySD3LatentImage"



def test_final_workflow_patch_injects_prompt_seed_prefix():
    wf = {
        "167": {"inputs": {"width": 832, "height": 1216, "batch_size": 1}},
        "20": {"inputs": {"text": "old", "clip": ["149", 0]}},
        "54": {"inputs": {"seed": -1}},
        "151": {"inputs": {"filename_prefix": "Z-Image", "images": ["11", 0]}},
        "153": {"inputs": {"text": "old neg", "clip": ["149", 0]}},
    }
    job = ImageJob(
        scene_id=1,
        prompt="A medium shot of an adult farmer, soft daylight, no logos.",
        seed=42,
        filename="0m00s-0m05s_farmer",
        width=1344,
        height=768,
        negative_prompt="lowres, bad anatomy, watermark, text, logo",
    )
    client = ComfyClient.__new__(ComfyClient)
    client.cfg = {"workflow": "comfy-ui/Final.json"}
    patched = ComfyClient._patch(client, wf, job)
    assert patched["20"]["inputs"]["text"] == job.prompt
    assert patched["54"]["inputs"]["seed"] == 42
    assert patched["151"]["inputs"]["filename_prefix"] == job.filename
    assert patched["153"]["inputs"]["text"] == job.negative_prompt
    assert patched["167"]["inputs"]["width"] == 1344
    assert patched["167"]["inputs"]["height"] == 768


def test_patch_leaves_workflow_seed_when_job_seed_none():
    wf = {
        "167": {"inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "20": {"inputs": {"text": "old"}},
        "54": {"inputs": {"seed": 865107063141697}},
        "151": {"inputs": {"filename_prefix": "Z-Image"}},
        "153": {"inputs": {"text": "neg"}},
    }
    job = ImageJob(scene_id=1, prompt="pos", filename="shot")
    assert job.seed is None
    client = ComfyClient.__new__(ComfyClient)
    client.cfg = {"workflow": "comfy-ui/Final.json"}
    patched = ComfyClient._patch(client, wf, job)
    assert patched["54"]["inputs"]["seed"] == 865107063141697


def test_patch_raises_on_missing_node():
    wf = {"20": {"inputs": {"text": "old"}}}
    job = ImageJob(scene_id=1, prompt="pos", seed=1, filename="f")
    client = ComfyClient.__new__(ComfyClient)
    client.cfg = {"workflow": "comfy-ui/Final.json"}
    with pytest.raises(RuntimeError, match="missing required node"):
        ComfyClient._patch(client, wf, job)


def test_patch_optional_prefix_draft():
    wf = {
        "167": {"inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "20": {"inputs": {"text": "old"}},
        "54": {"inputs": {"seed": -1}},
        "151": {"inputs": {"filename_prefix": "main"}},
        "152": {"inputs": {"filename_prefix": "draft"}},
        "153": {"inputs": {"text": "neg"}},
    }
    job = ImageJob(scene_id=1, prompt="pos", seed=1, filename="shot")
    client = ComfyClient.__new__(ComfyClient)
    client.cfg = {
        "workflow": "comfy-ui/Final.json",
        "workflow_patch": {
            "prefix": ("152", "filename_prefix"),
            "prefix_draft": ("151", "filename_prefix"),
        },
    }
    patched = ComfyClient._patch(client, wf, job)
    assert patched["152"]["inputs"]["filename_prefix"] == "shot"
    assert patched["151"]["inputs"]["filename_prefix"] == "shot_draft"


def test_patch_rejects_reference_image():
    wf = {
        "20": {"inputs": {"text": "old"}},
        "54": {"inputs": {"seed": -1}},
        "151": {"inputs": {"filename_prefix": "x"}},
        "153": {"inputs": {"text": "neg"}},
    }
    job = ImageJob(
        scene_id=1,
        prompt="pos",
        seed=1,
        filename="f",
        reference_image="ref.png",
    )
    client = ComfyClient.__new__(ComfyClient)
    client.cfg = {"workflow": "comfy-ui/Final.json"}
    with pytest.raises(ValueError, match="reference_image is not supported"):
        ComfyClient._patch(client, wf, job)


def test_generate_image_queues_and_copies_output(tmp_path, monkeypatch):
    client = ComfyClient.__new__(ComfyClient)
    client.base_url = "http://127.0.0.1:8188"
    client.output_dir = tmp_path
    client.input_dir = tmp_path
    client.cfg = {"workflow": "comfy-ui/Final.json"}

    queued: list[str] = []

    def fake_load():
        return {"20": {"inputs": {"text": ""}}}

    def fake_patch(workflow, job):
        return workflow

    def fake_queue(workflow):
        queued.append("queued")
        return "prompt-1"

    def fake_wait(prompt_id, timeout=7200.0):
        pass

    out_png = tmp_path / "shot_00001_.png"
    out_png.write_bytes(b"png")

    monkeypatch.setattr(client, "_load_workflow", fake_load)
    monkeypatch.setattr(client, "_patch", fake_patch)
    monkeypatch.setattr(client, "queue_prompt", fake_queue)
    monkeypatch.setattr(client, "wait_for_prompt", fake_wait)
    monkeypatch.setattr(client, "find_output_image", lambda prefix: out_png)

    job = ImageJob(scene_id=0, prompt="p", seed=1, filename="shot")
    dest = tmp_path / "dest.png"
    path, _ = client.generate_image(job, dest, force=True)
    assert path == dest
    assert queued == ["queued"]
    assert dest.exists()