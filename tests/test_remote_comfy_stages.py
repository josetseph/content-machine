"""Every ComfyUI stage can run on the pod, inside one rental.

Images, clips and music all go through ComfyClient, and it reads its outputs
off a local filesystem path. That is right exactly while ComfyUI shares a disk
with us; pointed at a rented pod it is silently wrong — the render succeeds, the
files land on the pod, and the finder reports that nothing was produced. So one
run rendered three plates and a thumbnail locally in 55 minutes while a rented
Blackwell sat idle waiting for the clips stage.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from content_machine import targets
from content_machine.comfy_client import ComfyClient


@pytest.fixture(autouse=True)
def _restore():
    yield
    targets.set_active_target(None)


class _Pod:
    id = "p"


def test_scratch_is_local_when_nothing_is_rented(monkeypatch):
    client = ComfyClient()
    monkeypatch.setattr(ComfyClient, "_pod", staticmethod(lambda: None))
    assert client.scratch_dir("slug", "images") == (
        client.output_dir / "cm" / "slug" / "images"
    )


def test_scratch_follows_comfyui_onto_the_pod(monkeypatch):
    client = ComfyClient()
    monkeypatch.setattr(ComfyClient, "_pod", staticmethod(lambda: _Pod()))
    got = client.scratch_dir("slug", "images")
    assert str(got).startswith("/workspace/ComfyUI/output/cm/slug"), got
    assert client.output_dir not in got.parents


def test_a_finished_image_is_brought_home(monkeypatch, tmp_path):
    """The picture is wanted here; it is the deliverable."""
    client = ComfyClient()
    client.output_dir = tmp_path
    monkeypatch.setattr(ComfyClient, "_pod", staticmethod(lambda: _Pod()))
    monkeypatch.setattr(
        "content_machine.remote.newest_remote",
        lambda pod, d, stem: f"{d}/{stem}_00001.png",
    )

    pulled: dict = {}

    def _pull(pod, remote, local):
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(b"\x89PNG" + b"\x00" * 4096)
        pulled["to"] = local
        return local

    monkeypatch.setattr("content_machine.remote.pull", _pull)
    found = client.find_comfy_scratch_image("slug", "plate_x")
    assert found is not None and found.exists()
    assert found == pulled["to"]


def test_a_conditioning_is_left_where_the_next_phase_needs_it(monkeypatch):
    """Pulling it down and pushing it back moves gigabytes to no purpose."""
    client = ComfyClient()
    monkeypatch.setattr(ComfyClient, "_pod", staticmethod(lambda: _Pod()))
    monkeypatch.setattr(
        "content_machine.remote.newest_remote",
        lambda pod, d, stem: f"{d}/{stem}_00001.conditioning",
    )

    def _no_pull(*a, **k):
        raise AssertionError("a conditioning must not be pulled off the pod")

    monkeypatch.setattr("content_machine.remote.pull", _no_pull)
    found = client.find_comfy_scratch_conditioning("slug", "plate_x")
    assert found is not None
    assert str(found).startswith("/workspace/ComfyUI/output")


def test_the_remote_target_upgrades_the_image_model():
    """Local runs a Q5 GGUF because 24 GB holds nothing bigger. A pod does."""
    targets.set_active_target("remote")
    client = ComfyClient(backend="krea2")
    wf = {"157": {"class_type": "UnetLoaderGGUF",
                  "inputs": {"unet_name": "krea2_turbo-Q5_K_M.gguf"}}}
    client._apply_unet_override(wf)
    assert wf["157"]["class_type"] == "UNETLoader"
    assert wf["157"]["inputs"]["unet_name"].endswith("bf16.safetensors")


def test_the_local_target_leaves_the_workflow_alone():
    targets.set_active_target("local")
    client = ComfyClient(backend="krea2")
    wf = {"157": {"class_type": "UnetLoaderGGUF",
                  "inputs": {"unet_name": "krea2_turbo-Q5_K_M.gguf"}}}
    client._apply_unet_override(wf)
    assert wf["157"]["class_type"] == "UnetLoaderGGUF"
    assert wf["157"]["inputs"]["unet_name"] == "krea2_turbo-Q5_K_M.gguf"


def test_the_stage_manifest_names_both_paths():
    """The repo path and ComfyUI's path differ: ACE nests under split_files/."""
    from content_machine.remote import _stage_manifest

    entries = _stage_manifest()
    assert entries, "no stage weights configured"
    ace = [e for e in entries if "ace" in e["repo"].lower()]
    assert ace, "music weights missing"
    for e in ace:
        assert e["file"].startswith("split_files/"), e
        assert not e["dest"].startswith("split_files/"), (
            "ComfyUI looks at the models root, not the repo's own layout"
        )


def test_every_manifest_entry_is_complete():
    from content_machine.remote import _stage_manifest

    for e in _stage_manifest():
        assert e["repo"] and e["file"] and e["dest"]


def test_one_rental_covers_every_comfyui_stage():
    """Renting per stage pays provisioning — 117 GB — three times over."""
    import inspect

    from content_machine import pipeline

    src = inspect.getsource(pipeline.run_pipeline)
    with_at = src.index("with gpu_session():")
    assert src.index("generate_clips_for_project") > with_at
    assert src.index("generate_music_for_project") > with_at
    assert src.index("generate_plates") > with_at
    # ffmpeg is local work; the pod must be given back before it.
    assert src.index('"--- assemble ---"') > src.index("generate_music_for_project")
    assert "with gpu_session():" in src and src.count("gpu_session") == 2


def test_a_stage_run_alone_still_rents_for_itself(monkeypatch):
    """render_clips is also a CLI command; it must work outside a run."""
    import inspect

    from content_machine import pipeline

    assert "gpu_session" in inspect.getsource(pipeline.render_clips)


def test_gpu_session_is_a_no_op_when_local(monkeypatch):
    from content_machine import remote

    targets.set_active_target("local")
    with remote.gpu_session() as pod:
        assert pod is None


def test_gpu_session_reuses_a_pod_that_is_already_up(monkeypatch):
    """Or the clips stage rents a second pod inside the run's own rental."""
    from content_machine import remote

    targets.set_active_target("remote")
    monkeypatch.setattr(remote, "active_pod", lambda: _Pod())

    def _never(*a, **k):
        raise AssertionError("rented a second pod while one was already held")

    monkeypatch.setattr(remote, "rented_gpu", _never)
    with remote.gpu_session() as pod:
        assert isinstance(pod, _Pod)


def test_a_bad_weight_path_is_caught_before_anything_is_rented(monkeypatch):
    """Otherwise it surfaces on the pod, billing, as an indistinguishable 404."""
    import json as _json
    from content_machine import remote

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            return _json.dumps(
                {"siblings": [{"rfilename": "diffusion_models/real.safetensors"}]}
            ).encode()

    monkeypatch.setattr(remote.urllib.request, "urlopen", lambda *a, **k: _Resp())
    with pytest.raises(remote.RemoteError) as exc:
        remote.verify_stage_weights(
            [{"repo": "Some/Repo", "file": "diffusion_models/typo.safetensors",
              "dest": "diffusion_models/typo.safetensors", "stage": "images"}]
        )
    assert "typo.safetensors" in str(exc.value)


def test_being_offline_does_not_block_a_run(monkeypatch):
    """Not reaching the API is not evidence that a filename is wrong."""
    from content_machine import remote

    def _boom(*a, **k):
        raise OSError("no network")

    monkeypatch.setattr(remote.urllib.request, "urlopen", _boom)
    remote.verify_stage_weights(
        [{"repo": "Some/Repo", "file": "a.safetensors", "dest": "a.safetensors",
          "stage": "images"}]
    )


def test_the_preflight_runs_before_the_rental():
    import inspect
    from content_machine import remote

    src = inspect.getsource(remote.gpu_session)
    assert src.index("verify_stage_weights") < src.index("rented_gpu")


def test_each_upload_lands_under_the_name_it_must_have(monkeypatch, tmp_path):
    """The launcher runs /root/provision.sh by name. Sending the file to a
    directory instead put it at /root/provision_pod.sh, so nothing started and
    the pod idled until the state-file check gave up."""
    from content_machine import remote

    seen: list[str] = []

    class _Done:
        returncode = 0
        stderr = ""
        stdout = ""

    def _run(cmd, **kw):
        if cmd and cmd[0] == "scp":
            seen.append(cmd[-1])
        return _Done()

    class _Proc:
        def poll(self): return 0
        def wait(self, timeout=None): return 0

    monkeypatch.setattr(remote.subprocess, "run", _run)
    monkeypatch.setattr(remote.subprocess, "Popen", lambda *a, **k: _Proc())
    monkeypatch.setattr(remote, "_ssh_key", lambda: tmp_path / "key")
    monkeypatch.setattr(remote, "_stage_manifest", lambda: [])
    monkeypatch.setattr(remote, "provisioning_alive", lambda pod: False)
    # The confirmation loop spins on a real deadline; stubbing sleep alone just
    # makes it a busy-wait for the same three minutes.
    clock = {"t": 0.0}

    def _sleep(seconds=0.0):
        clock["t"] += max(float(seconds), 10.0)

    monkeypatch.setattr(remote.time, "sleep", _sleep)
    monkeypatch.setattr(remote.time, "time", lambda: clock["t"])

    class _Pod:
        id = "p"
        def ssh(self): return ("1.2.3.4", 22)

    try:
        remote.provision(_Pod())
    except Exception:
        pass  # the launch step is not what this asserts

    assert seen, "nothing was uploaded"
    assert any(d.endswith(":/root/provision.sh") for d in seen), (
        f"the script must land as /root/provision.sh, got {seen}"
    )
    assert not any(d.endswith(":/root/") for d in seen), (
        "uploading to a directory renames the script to its local filename"
    )


def test_the_gpu_is_rechecked_after_comfyui_replaces_torch():
    """ComfyUI's requirements.txt pins its own torch and uninstalls the image's
    — one run swapped torch 2.9.1+cu129 for 2.13.0. The capability check exists
    to catch "no kernels for this card" BEFORE 117 GB downloads; running it only
    against the image's torch validates a build that is then thrown away."""
    from pathlib import Path

    script = Path("scripts/provision_pod.sh").read_text()
    install = script.index("requirements.txt")
    checks = [i for i in range(len(script)) if script.startswith("gpu_check ", i)]
    assert len(checks) >= 2, "the GPU must be checked again after the torch swap"
    assert any(i > install for i in checks), (
        "every capability check runs before ComfyUI replaces torch"
    )
    assert any(i < install for i in checks), (
        "the first check must still run before anything is downloaded"
    )


def test_a_missing_node_type_is_reported_not_rendered_into(monkeypatch, tmp_path):
    """Weights were checked before renting; node types were not. One run
    downloaded 135 GB, came up, and failed the first image on
    missing_node_type — a custom pack the workflow used and provisioning never
    installed."""
    import json as _json
    from content_machine import remote

    wf = tmp_path / "krea2_diffusion.json"
    wf.write_text(_json.dumps({
        "17": {"class_type": "KSampler", "inputs": {}},
        "54": {"class_type": "Seed (rgthree)", "inputs": {}},
    }))

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return _json.dumps({"KSampler": {}, "VAELoader": {}}).encode()

    logged: list[str] = []
    monkeypatch.setattr(remote.urllib.request, "urlopen", lambda *a, **k: _Resp())
    monkeypatch.setattr(
        remote, "current_reporter",
        lambda: type("R", (), {"log": lambda _self, m: logged.append(m)})(),
    )
    remote.verify_nodes([wf])          # reports, never refuses
    assert any("Seed (rgthree)" in m for m in logged)
    assert any("krea2_diffusion.json" in m for m in logged)


def test_a_workflow_the_pod_can_run_passes(monkeypatch, tmp_path):
    import json as _json
    from content_machine import remote

    wf = tmp_path / "ok.json"
    wf.write_text(_json.dumps({"17": {"class_type": "KSampler", "inputs": {}}}))

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return _json.dumps({"KSampler": {}}).encode()

    monkeypatch.setattr(remote.urllib.request, "urlopen", lambda *a, **k: _Resp())
    remote.verify_nodes([wf])


def test_the_shipped_workflows_need_no_custom_seed_node():
    """The one that caused this: nothing needed it, the seed is patched anyway."""
    import glob
    import json as _json

    for f in glob.glob("comfy-ui/*.json"):
        wf = _json.loads(Path(f).read_text())
        for node in (wf.values() if isinstance(wf, dict) else []):
            if isinstance(node, dict):
                assert "rgthree" not in str(node.get("class_type", "")), f


def test_a_runtime_swapped_loader_is_not_reported_missing(monkeypatch, tmp_path):
    """The file says UnetLoaderGGUF; remote rewrites it to UNETLoader before
    sending. Checking the file failed a perfectly healthy pod in 6m30s."""
    import json as _json
    from content_machine import remote

    wf = tmp_path / "krea2_diffusion.json"
    wf.write_text(_json.dumps({
        "157": {"class_type": "UnetLoaderGGUF",
                "inputs": {"unet_name": "krea2_turbo-Q5_K_M.gguf"}},
        "17": {"class_type": "KSampler", "inputs": {}},
    }))

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            return _json.dumps({"KSampler": {}, "UNETLoader": {}}).encode()

    monkeypatch.setattr(remote.urllib.request, "urlopen", lambda *a, **k: _Resp())
    remote.verify_nodes([wf])  # must not raise


def test_a_genuinely_missing_node_is_still_caught(monkeypatch, tmp_path):
    """The exemption is for loaders chosen at run time, not a blanket pass."""
    import json as _json
    from content_machine import remote

    wf = tmp_path / "w.json"
    wf.write_text(_json.dumps({
        "54": {"class_type": "Seed (rgthree)", "inputs": {}},
        "157": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "x.gguf"}},
    }))

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return _json.dumps({"UNETLoader": {}}).encode()

    logged: list[str] = []
    monkeypatch.setattr(remote.urllib.request, "urlopen", lambda *a, **k: _Resp())
    monkeypatch.setattr(
        remote, "current_reporter",
        lambda: type("R", (), {"log": lambda _self, m: logged.append(m)})(),
    )
    remote.verify_nodes([wf])
    assert any("Seed (rgthree)" in m for m in logged)
    assert not any("UnetLoaderGGUF" in m for m in logged)


def test_the_node_check_never_refuses_a_pod(monkeypatch, tmp_path):
    """It refused two healthy pods in a row before this. The files name nodes
    the client replaces or omits per target, so checking files against a
    rebuilt workflow keeps producing false positives — and each one throws away
    twenty minutes of provisioning. A genuinely missing node still fails at the
    first prompt, seconds later."""
    import inspect
    import json as _json
    from content_machine import remote

    assert "raise" not in inspect.getsource(remote.verify_nodes).split('"""')[2], (
        "verify_nodes must report, not refuse"
    )

    wf = tmp_path / "w.json"
    wf.write_text(_json.dumps({"1": {"class_type": "TotallyUnknown", "inputs": {}}}))

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return _json.dumps({"KSampler": {}}).encode()

    monkeypatch.setattr(remote.urllib.request, "urlopen", lambda *a, **k: _Resp())
    monkeypatch.setattr(
        remote, "current_reporter",
        lambda: type("R", (), {"log": lambda _self, m: None})(),
    )
    remote.verify_nodes([wf])   # must not raise


def test_every_phase_input_resolves_where_comfyui_can_open_it(monkeypatch):
    """A conditioning and a latent both stay wherever ComfyUI wrote them, so on
    a pod both must be handed the pod's path. Only the conditioning was fixed;
    the VAE phase still looked locally, found nothing — by design, nothing is
    ever brought down — and the run died after CLIP and diffusion had already
    succeeded on the pod."""
    client = ComfyClient(backend="krea2")
    monkeypatch.setattr(ComfyClient, "_pod", staticmethod(lambda: _Pod()))
    monkeypatch.setattr(
        "content_machine.remote.newest_remote",
        lambda pod, d, stem: f"{d}/{stem}_00001.bin",
    )
    monkeypatch.setattr(
        "content_machine.remote.pull",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("phase inputs must not be pulled off the pod")
        ),
    )
    for resolve in (client._conditioning_for_node, client._latent_for_node):
        got = resolve(Path("/proj"), "slug", "thumbnail")
        assert got is not None, f"{resolve.__name__} found nothing on the pod"
        assert str(got).startswith("/workspace/ComfyUI/output"), (
            f"{resolve.__name__} returned {got} — a path the pod cannot open"
        )


def test_locally_the_phase_inputs_stay_local(monkeypatch, tmp_path):
    client = ComfyClient(backend="krea2")
    monkeypatch.setattr(ComfyClient, "_pod", staticmethod(lambda: None))
    monkeypatch.setattr(ComfyClient, "find_project_latent", lambda s, d, f: tmp_path / "l")
    monkeypatch.setattr(
        ComfyClient, "find_project_conditioning", lambda s, d, f: tmp_path / "c"
    )
    assert client._latent_for_node(tmp_path, "slug", "x") == tmp_path / "l"
    assert client._conditioning_for_node(tmp_path, "slug", "x") == tmp_path / "c"


def test_the_phases_actually_call_the_pod_aware_resolvers():
    """A resolver nothing calls is the same as no resolver. The first version of
    this test only exercised the helpers, so reverting the VAE call site to the
    local-only lookup still passed — which is exactly the bug it was written
    for."""
    import inspect

    from content_machine.comfy_client import ComfyClient

    src = inspect.getsource(ComfyClient._run_phases)
    assert "self._conditioning_for_node(" in src, (
        "the diffusion phase must resolve its conditioning per machine"
    )
    assert "self._latent_for_node(" in src, (
        "the VAE phase must resolve its latent per machine"
    )
    # And not fall back to the local-only lookups for a workflow input.
    body = src[src.index("if need_vae"):]
    assert "find_project_latent(" not in body, (
        "the VAE phase reads the latent locally again"
    )
