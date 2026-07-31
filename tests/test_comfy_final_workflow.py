import json

import pytest

from content_machine.comfy_client import (
    COMFYUI_MAX_SEED,
    DEFAULT_CLIP_PATCH,
    DEFAULT_DIFFUSION_PATCH,
    DEFAULT_VAE_PATCH,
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
                "clip_workflow": "comfy-ui/zimage_clip.json",
                "diffusion_workflow": "comfy-ui/zimage_diffusion.json",
                "vae_workflow": "comfy-ui/zimage_vae.json",
                "clip_patch": dict(DEFAULT_CLIP_PATCH),
                "diffusion_patch": dict(DEFAULT_DIFFUSION_PATCH),
                "vae_patch": dict(DEFAULT_VAE_PATCH),
            },
            "krea2": {
                "clip_workflow": "comfy-ui/krea2_clip.json",
                "diffusion_workflow": "comfy-ui/krea2_diffusion.json",
                "vae_workflow": "comfy-ui/krea2_vae.json",
            },
        },
    }
    client.backend = "zimage"
    client.output_dir = repo_root() / "tmp-out"
    client.input_dir = repo_root() / "tmp-in"
    return client


def test_clamp_comfy_seed_within_bounds():
    huge = 526350009861971515
    clamped = clamp_comfy_seed(huge)
    assert 0 <= clamped < COMFYUI_MAX_SEED


def test_phase_paths_resolve_backend():
    client = _client_with_zimage()
    client.backend = "krea2"
    assert client._phase_workflow_path("clip") == repo_root() / "comfy-ui" / "krea2_clip.json"
    assert (
        client._phase_workflow_path("diffusion")
        == repo_root() / "comfy-ui" / "krea2_diffusion.json"
    )
    assert client._phase_workflow_path("vae") == repo_root() / "comfy-ui" / "krea2_vae.json"


def test_templates_are_three_phase():
    for prefix in ("zimage", "krea2"):
        clip = json.loads((repo_root() / "comfy-ui" / f"{prefix}_clip.json").read_text())
        diff = json.loads(
            (repo_root() / "comfy-ui" / f"{prefix}_diffusion.json").read_text()
        )
        vae = json.loads((repo_root() / "comfy-ui" / f"{prefix}_vae.json").read_text())
        assert clip["149"]["class_type"] == "CLIPLoader"
        assert clip["211"]["class_type"] == "SaveConditioning"
        assert "157" not in clip and "127" not in clip
        assert diff["157"]["class_type"] == "UNETLoader"
        assert diff["209"]["class_type"] == "LoadConditioning"
        assert diff["205"]["class_type"] == "SaveLatent"
        assert "149" not in diff and "127" not in diff
        assert vae["127"]["class_type"] == "VAELoader"
        assert vae["216"]["class_type"] == "LoadLatentUpload"
        assert vae["151"]["class_type"] == "SaveImage"
        assert "149" not in vae and "157" not in vae


def test_build_clip_n3():
    client = _client_with_zimage()
    template = json.loads((repo_root() / "comfy-ui" / "zimage_clip.json").read_text())
    jobs = [
        ImageJob(scene_id=i, prompt=f"P{i}", seed=i, filename=f"scene_{i:03d}")
        for i in range(3)
    ]
    wf = client.build_clip_workflow(jobs, template=template)
    encodes = [n for n in wf.values() if n.get("class_type") == "CLIPTextEncode"]
    saves = [n for n in wf.values() if n.get("class_type") == "SaveConditioning"]
    assert len(encodes) == 3 and len(saves) == 3
    assert {s["inputs"]["filename_prefix"] for s in saves} == {
        "conditionings/scene_000",
        "conditionings/scene_001",
        "conditionings/scene_002",
    }
    assert not any(n.get("class_type") == "SyncBarrierN" for n in wf.values())


def test_build_diffusion_loads_conditionings():
    client = _client_with_zimage()
    template = json.loads(
        (repo_root() / "comfy-ui" / "zimage_diffusion.json").read_text()
    )
    jobs = [
        ImageJob(scene_id=0, prompt="a", seed=1, filename="scene_000", width=1280, height=720),
        ImageJob(scene_id=1, prompt="b", seed=2, filename="scene_001", width=1280, height=720),
    ]
    wf = client.build_diffusion_workflow(
        jobs,
        template=template,
        conditioning_paths={
            "scene_000": "conditionings/scene_000_00001_.conditioning",
            "scene_001": "conditionings/scene_001_00001_.conditioning",
        },
    )
    loads = [n for n in wf.values() if n.get("class_type") == "LoadConditioning"]
    saves = [n for n in wf.values() if n.get("class_type") == "SaveLatent"]
    assert len(loads) == 2 and len(saves) == 2
    assert {n["inputs"]["path"] for n in loads} == {
        "conditionings/scene_000_00001_.conditioning",
        "conditionings/scene_001_00001_.conditioning",
    }
    assert wf["167"]["inputs"]["width"] == 1280


def test_build_vae_loads_latents():
    client = _client_with_zimage()
    template = json.loads((repo_root() / "comfy-ui" / "zimage_vae.json").read_text())
    jobs = [
        ImageJob(scene_id=0, prompt="a", seed=1, filename="scene_000"),
        ImageJob(scene_id=1, prompt="b", seed=2, filename="scene_001"),
    ]
    wf = client.build_vae_workflow(
        jobs,
        template=template,
        latent_paths={
            "scene_000": "latents/scene_000_00001_.latent",
            "scene_001": "latents/scene_001_00001_.latent",
        },
    )
    loads = [n for n in wf.values() if n.get("class_type") == "LoadLatentUpload"]
    saves = [n for n in wf.values() if n.get("class_type") == "SaveImage"]
    assert len(loads) == 2 and len(saves) == 2
    assert {n["inputs"]["path"] for n in loads} == {
        "latents/scene_000_00001_.latent",
        "latents/scene_001_00001_.latent",
    }


def test_patch_rejects_reference_image():
    client = _client_with_zimage()
    template = json.loads((repo_root() / "comfy-ui" / "zimage_clip.json").read_text())
    job = ImageJob(
        scene_id=1,
        prompt="pos",
        seed=1,
        filename="f",
        reference_image="ref.png",
    )
    with pytest.raises(ValueError, match="reference_image is not supported"):
        client.build_clip_workflow([job], template=template)


def test_generate_images_batch_three_phases(tmp_path, monkeypatch):
    client = _client_with_zimage()
    client.output_dir = tmp_path
    client.input_dir = tmp_path / "input"
    client.base_url = "http://127.0.0.1:8188"

    phases: list[tuple[str, int]] = []

    def fake_clip(jobs, template=None):
        return {"phase": "clip", "n": len(jobs)}

    def fake_diff(jobs, conditioning_paths=None, template=None):
        return {"phase": "diffusion", "n": len(jobs)}

    def fake_vae(jobs, latent_paths=None, template=None):
        return {"phase": "vae", "n": len(jobs)}

    def fake_queue(workflow):
        phases.append((workflow["phase"], workflow["n"]))
        return f"p-{len(phases)}"

    def fake_wait(prompt_id, timeout=7200.0):
        pass

    def fake_find_image(prefix):
        p = tmp_path / f"{prefix}_00001_.png"
        p.write_bytes(b"png")
        return p

    cond_files: dict[str, Path] = {}
    lat_files: dict[str, Path] = {}

    def queue_and_materialize(workflow):
        phases.append((workflow["phase"], workflow["n"]))
        if workflow["phase"] == "clip":
            for name in ("scene_000", "scene_001"):
                p = tmp_path / "conditionings" / f"{name}_00001_.conditioning"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"c")
                cond_files[name] = p
        if workflow["phase"] == "diffusion":
            for name in ("scene_000", "scene_001"):
                p = tmp_path / "latents" / f"{name}_00001_.latent"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"l")
                lat_files[name] = p
        return f"p-{len(phases)}"

    monkeypatch.setattr(client, "build_clip_workflow", fake_clip)
    monkeypatch.setattr(client, "build_diffusion_workflow", fake_diff)
    monkeypatch.setattr(client, "build_vae_workflow", fake_vae)
    monkeypatch.setattr(client, "queue_prompt", queue_and_materialize)
    monkeypatch.setattr(client, "wait_for_prompt", fake_wait)
    monkeypatch.setattr(client, "find_output_image", fake_find_image)
    monkeypatch.setattr(client, "find_output_conditioning", lambda f: cond_files.get(f))
    monkeypatch.setattr(client, "find_output_latent", lambda f: lat_files.get(f))

    jobs = [
        ImageJob(scene_id=0, prompt="a", seed=1, filename="scene_000"),
        ImageJob(scene_id=1, prompt="b", seed=2, filename="scene_001"),
    ]
    paths = client.generate_images_batch(jobs, tmp_path / "images", force=True)
    assert phases == [("clip", 2), ("diffusion", 2), ("vae", 2)]
    assert len(paths) == 2
    assert all(p.exists() for p in paths)


def test_generate_images_batch_resume_skips_clip_and_diffusion(tmp_path, monkeypatch):
    client = _client_with_zimage()
    client.output_dir = tmp_path
    client.input_dir = tmp_path / "input"
    client.base_url = "http://127.0.0.1:8188"

    phases: list[str] = []

    def fake_clip(jobs, template=None):
        return {"phase": "clip", "n": len(jobs)}

    def fake_diff(jobs, conditioning_paths=None, template=None):
        return {"phase": "diffusion", "n": len(jobs)}

    def fake_vae(jobs, latent_paths=None, template=None):
        return {"phase": "vae", "n": len(jobs)}

    def fake_queue(workflow):
        phases.append(workflow["phase"])
        return f"p-{len(phases)}"

    def fake_wait(prompt_id, timeout=7200.0):
        pass

    def fake_find_image(prefix):
        p = tmp_path / f"{prefix}_00001_.png"
        p.write_bytes(b"png")
        return p

    def fake_find_cond(filename):
        p = tmp_path / "conditionings" / f"{filename}_00001_.conditioning"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"c")
        return p

    def fake_find_latent(filename):
        p = tmp_path / "latents" / f"{filename}_00001_.latent"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"l")
        return p

    monkeypatch.setattr(client, "build_clip_workflow", fake_clip)
    monkeypatch.setattr(client, "build_diffusion_workflow", fake_diff)
    monkeypatch.setattr(client, "build_vae_workflow", fake_vae)
    monkeypatch.setattr(client, "queue_prompt", fake_queue)
    monkeypatch.setattr(client, "wait_for_prompt", fake_wait)
    monkeypatch.setattr(client, "find_output_image", fake_find_image)
    monkeypatch.setattr(client, "find_output_conditioning", fake_find_cond)
    monkeypatch.setattr(client, "find_output_latent", fake_find_latent)

    jobs = [ImageJob(scene_id=0, prompt="a", seed=1, filename="scene_000")]
    paths = client.generate_images_batch(jobs, tmp_path / "images", force=False)
    assert phases == ["vae"]
    assert paths[0].exists()


def test_generate_images_batch_all_jobs_one_prompt_no_chunking(tmp_path, monkeypatch):
    """20 jobs → one CLIP + one diffusion + one VAE (no batch_size chunking)."""
    client = _client_with_zimage()
    client.output_dir = tmp_path
    client.input_dir = tmp_path / "input"
    client.base_url = "http://127.0.0.1:8188"

    phases: list[tuple[str, int]] = []
    cond_files: dict[str, Path] = {}
    lat_files: dict[str, Path] = {}

    def fake_clip(jobs, template=None):
        return {"phase": "clip", "n": len(jobs)}

    def fake_diff(jobs, conditioning_paths=None, template=None):
        return {"phase": "diffusion", "n": len(jobs)}

    def fake_vae(jobs, latent_paths=None, template=None):
        return {"phase": "vae", "n": len(jobs)}

    def fake_queue(workflow):
        phases.append((workflow["phase"], workflow["n"]))
        if workflow["phase"] == "clip":
            for i in range(20):
                name = f"scene_{i:03d}"
                p = tmp_path / "conditionings" / f"{name}_00001_.conditioning"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"c")
                cond_files[name] = p
        if workflow["phase"] == "diffusion":
            for i in range(20):
                name = f"scene_{i:03d}"
                p = tmp_path / "latents" / f"{name}_00001_.latent"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"l")
                lat_files[name] = p
        return f"p-{len(phases)}"

    def fake_wait(prompt_id, timeout=7200.0):
        pass

    def fake_find_image(prefix):
        p = tmp_path / f"{prefix}_00001_.png"
        p.write_bytes(b"png")
        return p

    monkeypatch.setattr(client, "build_clip_workflow", fake_clip)
    monkeypatch.setattr(client, "build_diffusion_workflow", fake_diff)
    monkeypatch.setattr(client, "build_vae_workflow", fake_vae)
    monkeypatch.setattr(client, "queue_prompt", fake_queue)
    monkeypatch.setattr(client, "wait_for_prompt", fake_wait)
    monkeypatch.setattr(client, "find_output_image", fake_find_image)
    monkeypatch.setattr(client, "find_output_conditioning", lambda f: cond_files.get(f))
    monkeypatch.setattr(client, "find_output_latent", lambda f: lat_files.get(f))

    jobs = [
        ImageJob(scene_id=i, prompt=f"p{i}", seed=i, filename=f"scene_{i:03d}")
        for i in range(20)
    ]
    paths = client.generate_images_batch(jobs, tmp_path / "images", force=True)
    assert phases == [("clip", 20), ("diffusion", 20), ("vae", 20)]
    assert len(paths) == 20
