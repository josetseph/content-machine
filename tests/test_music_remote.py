"""Music has to know which machine ComfyUI is on. It used to not.

Every other ComfyUI stage was taught this and music was left behind, so a
remote run rendered its cues onto the pod and then failed looking for them on
this disk — a "No conditioning for cue 0" against a directory that was never
going to contain one.

The conditioning is the interesting case. Latents stay pod-side because the
sampler that consumes them runs there, and audio only ever comes home. The
conditioning has to do both: the out-of-range-code repair is a torch load and
so runs here, and the sampler that reads the repaired file runs there.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from content_machine import music_client
from content_machine.models import MusicCue, MusicPlan

COMFY_ROOT = "/workspace/ComfyUI"
POD_MUSIC = f"{COMFY_ROOT}/output/cm/proj/music"


class FakePod:
    id = "pod-1"


class FakeClient:
    """Just the surface music_client uses, with the pod-aware finder real."""

    def __init__(self, remote: bool):
        self.remote = remote
        self.output_dir = Path("/local/comfy/output")
        self.executed: list[str] = []

    def scratch_dir(self, slug, kind):
        if self.remote:
            return Path(f"{COMFY_ROOT}/output/cm/{slug}/{kind}")
        return self.output_dir / "cm" / slug / kind

    def _execute_prompt(self, batch, *, label, timeout):
        self.executed.append(label)


@pytest.fixture
def pod(monkeypatch, tmp_path):
    """A pod that answers, and records every transfer asked of it."""
    moved: dict[str, list] = {"pulled": [], "pushed": []}
    import content_machine.remote as remote

    monkeypatch.setattr(remote, "active_pod", lambda: FakePod(), raising=False)
    monkeypatch.setattr(remote, "comfy_root", lambda: COMFY_ROOT, raising=False)

    def fake_newest(pod, directory, stem):
        return f"{directory}/{stem}_00001_.bin"

    def fake_pull(pod, remote_path, local):
        moved["pulled"].append(remote_path)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(b"x" * 4096)
        return local

    def fake_push(pod, local, remote_rel):
        moved["pushed"].append((Path(local).name, remote_rel))
        return remote_rel

    monkeypatch.setattr(remote, "newest_remote", fake_newest, raising=False)
    monkeypatch.setattr(remote, "pull", fake_pull, raising=False)
    monkeypatch.setattr(remote, "push", fake_push, raising=False)
    return moved


def test_a_repaired_conditioning_goes_back_to_the_machine_that_will_sample_it(pod):
    client = FakeClient(remote=True)
    local = Path("/local/comfy/output/cm/proj/music/cond_000_fixed.conditioning")

    handed = music_client._hand_back(client, local, "proj")

    assert pod["pushed"] == [
        ("cond_000_fixed.conditioning", "cm/proj/music/cond_000_fixed.conditioning")
    ]
    assert str(handed) == f"{COMFY_ROOT}/input/cm/proj/music/cond_000_fixed.conditioning", (
        "the sampler runs on the pod and is handed a local path it cannot open"
    )


def test_locally_the_repaired_file_is_handed_over_untouched(monkeypatch):
    """No pod, no transfer — the sampler reads the same disk we wrote to."""
    import content_machine.remote as remote

    monkeypatch.setattr(remote, "active_pod", lambda: None, raising=False)
    client = FakeClient(remote=False)
    local = Path("/local/out/cond_000_fixed.conditioning")

    assert music_client._hand_back(client, local, "proj") == local


def test_the_music_scratch_directory_follows_comfyui_to_the_pod():
    assert str(FakeClient(remote=True).scratch_dir("proj", "music")) == POD_MUSIC


def test_no_music_phase_reads_the_local_output_directory_directly():
    """The regression guard. Every one of these globbed output_dir, which is
    right until ComfyUI is somewhere else, and then quietly wrong."""
    import inspect

    for name in ("_phase_encode", "_phase_sample", "_phase_decode"):
        src = inspect.getsource(getattr(music_client, name))
        assert "output_dir" not in src, f"{name} still reads the local output dir"
        assert "out_root" not in src, f"{name} still takes a local output root"


def test_each_artifact_travels_only_as_far_as_it_has_to():
    """Pulling a latent home and pushing it back would move gigabytes to hand
    the pod a file it already has."""
    import inspect

    fetches = {}
    for name, stem in (
        # The conditioning lookup lives in _measure, which encode calls once
        # per cue per roll — it is still the only place encode fetches from.
        ("_measure", "conditioning"),
        ("_phase_sample", "latent"),
        ("_phase_decode", "flac"),
    ):
        src = inspect.getsource(getattr(music_client, name))
        line = next(ln for ln in src.splitlines() if f'"{stem}"' in ln and "_find(" in ln)
        fetches[stem] = "fetch=True" in line

    assert fetches == {"conditioning": True, "latent": False, "flac": True}


def test_the_music_weights_are_provisioned_for_a_remote_run():
    """The paths are only half of it — the pod also has to have the models."""
    from content_machine.config import load_config

    weights = load_config()["runpod"]["stage_weights"]["music"]
    dests = {Path(w["dest"]).name for w in weights}

    assert {
        "acestep_v1.5_turbo.safetensors",
        "qwen_4b_ace15.safetensors",
        "qwen_0.6b_ace15.safetensors",
        "ace_1.5_vae.safetensors",
    } <= dests


def test_the_workflows_ask_for_exactly_the_weights_that_get_staged():
    """A model the workflow names and provisioning does not fetch fails on the
    pod, minutes into a billed rental, as a ComfyUI validation error."""
    import json

    from content_machine.config import load_config, resolve_path

    staged = {
        Path(w["dest"]).name
        for w in load_config()["runpod"]["stage_weights"]["music"]
    }
    named = set()
    for phase in ("encode", "sample", "decode"):
        wf = json.loads(Path(resolve_path(f"comfy-ui/ace_{phase}.json")).read_text())
        for node in wf.values():
            for value in (node.get("inputs") or {}).values():
                if isinstance(value, str) and value.endswith(".safetensors"):
                    named.add(Path(value).name)

    assert named <= staged, f"named but never staged: {sorted(named - staged)}"
