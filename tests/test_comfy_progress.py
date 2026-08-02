from content_machine.comfy_client import (
    ComfyClient,
    _format_duration,
    _format_eta,
    project_latent_path,
)


def test_format_duration():
    assert _format_duration(12) == "12s"
    assert _format_duration(125) == "2m 05s"
    assert _format_duration(3725) == "1h 02m"


def test_format_eta():
    assert _format_eta(600, 0, 10) is None
    assert _format_eta(600, 10, 10) is None
    assert _format_eta(600, 2, 10) == "40m 00s"


def test_progress_line_includes_artifacts_and_steps():
    client = ComfyClient.__new__(ComfyClient)
    client.backend = "krea2"
    line = client._progress_line(
        label="diffusion",
        elapsed=1265,
        queue_state="running",
        done=3,
        total=17,
        latest="scene_002",
        step=4,
        step_max=8,
        node="10017",
    )
    assert "diffusion (krea2)" in line
    assert "3/17 saved (+scene_002)" in line
    assert "step 4/8" in line
    assert "ETA ~" in line


def test_live_artifact_progress_ignores_stale_scratch(tmp_path, monkeypatch):
    client = ComfyClient.__new__(ComfyClient)
    client.backend = "krea2"
    project_dir = tmp_path / "current"
    project_dir.mkdir()
    scratch = tmp_path / "out" / "cm" / "current" / "latents"
    scratch.mkdir(parents=True)
    stale = scratch / "scene_000_00001_.latent"
    stale.write_bytes(b"old")

    def fake_find(slug, filename):
        matches = sorted(scratch.glob(f"{filename}_*.latent"))
        return matches[-1] if matches else None

    monkeypatch.setattr(client, "find_comfy_scratch_latent", fake_find)
    monkeypatch.setattr(
        client, "find_comfy_scratch_conditioning", lambda *a, **k: None
    )
    monkeypatch.setattr(client, "find_comfy_scratch_image", lambda *a, **k: None)

    ready = client._live_artifact_progress(
        project_dir=project_dir,
        slug="current",
        filenames=["scene_000", "scene_001"],
        kind="latent",
    )
    done, total, latest = ready()
    assert (done, total, latest) == (0, 2, None)

    fresh = scratch / "scene_000_00002_.latent"
    fresh.write_bytes(b"new")
    done, total, latest = ready()
    assert done == 1
    assert total == 2
    assert latest == "scene_000"
    assert project_latent_path(project_dir, "scene_000").read_bytes() == b"new"
