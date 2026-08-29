import json
import re
from pathlib import Path

import pytest

from content_machine import paths
from content_machine.comfy_client import (
    COMFYUI_MAX_SEED,
    DEFAULT_CLIP_PATCH,
    DEFAULT_DIFFUSION_PATCH,
    DEFAULT_VAE_PATCH,
    ComfyClient,
    clamp_comfy_seed,
    project_conditioning_path,
    project_latent_path,
    project_slug,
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


def test_project_slug_sanitizes():
    slug = project_slug(repo_root() / "projects" / "My Video!")
    assert re.fullmatch(r"My_Video-[0-9a-f]{8}", slug)


def test_project_slug_unique_per_path():
    a = project_slug(repo_root() / "clients" / "a" / "current")
    b = project_slug(repo_root() / "clients" / "b" / "current")
    assert a != b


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
        assert diff["157"]["class_type"] in ("UNETLoader", "UnetLoaderGGUF")
        if prefix == "krea2":
            assert diff["157"]["class_type"] == "UnetLoaderGGUF"
            assert diff["157"]["inputs"]["unet_name"] == "krea2_turbo-Q5_K_M.gguf"
        else:
            assert diff["157"]["class_type"] == "UNETLoader"
        assert diff["209"]["class_type"] == "LoadConditioning"
        assert diff["205"]["class_type"] == "SaveLatent"
        assert "149" not in diff and "127" not in diff
        assert vae["127"]["class_type"] == "VAELoader"
        assert vae["216"]["class_type"] == "LoadLatentUpload"
        assert vae["151"]["class_type"] == "SaveImage"
        assert "149" not in vae and "157" not in vae


def test_build_clip_n3_uses_project_prefix():
    client = _client_with_zimage()
    template = json.loads((repo_root() / "comfy-ui" / "zimage_clip.json").read_text())
    jobs = [
        ImageJob(scene_id=i, prompt=f"P{i}", seed=i, filename=f"scene_{i:03d}")
        for i in range(3)
    ]
    wf = client.build_clip_workflow(jobs, template=template, project_slug="current")
    saves = [n for n in wf.values() if n.get("class_type") == "SaveConditioning"]
    assert {s["inputs"]["filename_prefix"] for s in saves} == {
        "cm/current/conditionings/scene_000",
        "cm/current/conditionings/scene_001",
        "cm/current/conditionings/scene_002",
    }


def test_build_diffusion_loads_project_conditionings():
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
        project_slug="current",
        conditioning_paths={
            "scene_000": "/proj/comfy/conditionings/scene_000.conditioning",
            "scene_001": "/proj/comfy/conditionings/scene_001.conditioning",
        },
    )
    loads = [n for n in wf.values() if n.get("class_type") == "LoadConditioning"]
    saves = [n for n in wf.values() if n.get("class_type") == "SaveLatent"]
    assert {n["inputs"]["path"] for n in loads} == {
        "/proj/comfy/conditionings/scene_000.conditioning",
        "/proj/comfy/conditionings/scene_001.conditioning",
    }
    assert {n["inputs"]["filename_prefix"] for n in saves} == {
        "cm/current/latents/scene_000",
        "cm/current/latents/scene_001",
    }


def test_build_vae_uses_project_image_prefix():
    client = _client_with_zimage()
    template = json.loads((repo_root() / "comfy-ui" / "zimage_vae.json").read_text())
    jobs = [
        ImageJob(scene_id=0, prompt="a", seed=1, filename="scene_000"),
        ImageJob(scene_id=1, prompt="b", seed=2, filename="scene_001"),
    ]
    wf = client.build_vae_workflow(
        jobs,
        template=template,
        project_slug="current",
        latent_paths={
            "scene_000": "/proj/comfy/latents/scene_000.latent",
            "scene_001": "/proj/comfy/latents/scene_001.latent",
        },
    )
    saves = [n for n in wf.values() if n.get("class_type") == "SaveImage"]
    assert {n["inputs"]["filename_prefix"] for n in saves} == {
        "cm/current/images/scene_000",
        "cm/current/images/scene_001",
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


def test_generate_images_batch_requires_project_dir(tmp_path, monkeypatch):
    paths.ensure_project(tmp_path)
    client = _client_with_zimage()
    client.output_dir = tmp_path / "comfy-out"
    client.base_url = "http://127.0.0.1:8188"
    jobs = [ImageJob(scene_id=0, prompt="a", seed=1, filename="scene_000")]
    with pytest.raises(ValueError, match="project_dir is required"):
        client.generate_images_batch(jobs, tmp_path / "images", force=True)


def test_generate_images_batch_three_phases_harvests_into_project(tmp_path, monkeypatch):
    client = _client_with_zimage()
    project_dir = tmp_path / "current"
    project_dir.mkdir()
    paths.ensure_project(project_dir)
    client.output_dir = tmp_path / "comfy-out"
    client.input_dir = tmp_path / "input"
    client.base_url = "http://127.0.0.1:8188"
    slug = project_slug(project_dir)

    phases: list[tuple[str, int]] = []

    def fake_clip(jobs, template=None, project_slug="project"):
        assert project_slug == slug
        return {"phase": "clip", "n": len(jobs)}

    def fake_diff(jobs, conditioning_paths=None, template=None, project_slug="project"):
        assert conditioning_paths
        for path in conditioning_paths.values():
            assert path.endswith(".conditioning")
            assert Path(path).is_file()
        return {"phase": "diffusion", "n": len(jobs)}

    def fake_vae(jobs, latent_paths=None, template=None, project_slug="project"):
        assert latent_paths
        for path in latent_paths.values():
            assert path.endswith(".latent")
            assert Path(path).is_file()
        return {"phase": "vae", "n": len(jobs)}

    def fake_queue(workflow, *, client_id=None):
        phases.append((workflow["phase"], workflow["n"]))
        if workflow["phase"] == "clip":
            for name in ("scene_000", "scene_001"):
                p = (
                    client.output_dir
                    / "cm"
                    / slug
                    / "conditionings"
                    / f"{name}_00001_.conditioning"
                )
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"c")
        if workflow["phase"] == "diffusion":
            for name in ("scene_000", "scene_001"):
                p = (
                    client.output_dir
                    / "cm"
                    / slug
                    / "latents"
                    / f"{name}_00001_.latent"
                )
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"l")
        if workflow["phase"] == "vae":
            for name in ("scene_000", "scene_001"):
                p = (
                    client.output_dir
                    / "cm"
                    / slug
                    / "images"
                    / f"{name}_00001_.png"
                )
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"png")
        return f"p-{len(phases)}"

    def fake_wait(prompt_id, timeout=7200.0, **kwargs):
        pass

    monkeypatch.setattr(client, "build_clip_workflow", fake_clip)
    monkeypatch.setattr(client, "build_diffusion_workflow", fake_diff)
    monkeypatch.setattr(client, "build_vae_workflow", fake_vae)
    monkeypatch.setattr(client, "queue_prompt", fake_queue)
    monkeypatch.setattr(client, "wait_for_prompt", fake_wait)

    jobs = [
        ImageJob(scene_id=0, prompt="a", seed=1, filename="scene_000"),
        ImageJob(scene_id=1, prompt="b", seed=2, filename="scene_001"),
    ]
    outputs = client.generate_images_batch(
        jobs, project_dir / "images", force=True, project_dir=project_dir
    )
    assert phases == [("clip", 2), ("diffusion", 2), ("vae", 2)]
    assert len(outputs) == 2
    assert all(p.exists() for p in outputs)
    assert project_conditioning_path(project_dir, "scene_000").is_file()
    assert project_latent_path(project_dir, "scene_001").is_file()


def test_generate_images_batch_resume_from_project_scratch(tmp_path, monkeypatch):
    client = _client_with_zimage()
    project_dir = tmp_path / "current"
    project_dir.mkdir()
    paths.ensure_project(project_dir)
    client.output_dir = tmp_path / "comfy-out"
    client.base_url = "http://127.0.0.1:8188"
    slug = project_slug(project_dir)

    # Pretend CLIP + diffusion already finished for this project.
    project_conditioning_path(project_dir, "scene_000").parent.mkdir(parents=True)
    project_conditioning_path(project_dir, "scene_000").write_bytes(b"c")
    project_latent_path(project_dir, "scene_000").parent.mkdir(parents=True)
    project_latent_path(project_dir, "scene_000").write_bytes(b"l")

    phases: list[str] = []

    def fake_clip(jobs, template=None, project_slug="project"):
        return {"phase": "clip", "n": len(jobs)}

    def fake_diff(jobs, conditioning_paths=None, template=None, project_slug="project"):
        return {"phase": "diffusion", "n": len(jobs)}

    def fake_vae(jobs, latent_paths=None, template=None, project_slug="project"):
        return {"phase": "vae", "n": len(jobs)}

    def fake_queue(workflow, *, client_id=None):
        phases.append(workflow["phase"])
        p = (
            client.output_dir
            / "cm"
            / slug
            / "images"
            / "scene_000_00001_.png"
        )
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"png")
        return f"p-{len(phases)}"

    def fake_wait(prompt_id, timeout=7200.0, **kwargs):
        pass

    monkeypatch.setattr(client, "build_clip_workflow", fake_clip)
    monkeypatch.setattr(client, "build_diffusion_workflow", fake_diff)
    monkeypatch.setattr(client, "build_vae_workflow", fake_vae)
    monkeypatch.setattr(client, "queue_prompt", fake_queue)
    monkeypatch.setattr(client, "wait_for_prompt", fake_wait)

    jobs = [ImageJob(scene_id=0, prompt="a", seed=1, filename="scene_000")]
    outputs = client.generate_images_batch(
        jobs, project_dir / "images", force=False, project_dir=project_dir
    )
    assert phases == ["vae"]
    assert outputs[0].exists()
