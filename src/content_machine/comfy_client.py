from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from content_machine import paths
from content_machine.config import load_config, resolve_path
from content_machine.models import BenchmarkEntry, ImageJob
from content_machine.progress import current_reporter, format_duration, format_eta
from content_machine.project_log import log_image_job

# Reject empty / truncated phase artifacts (harvest race with torch.save).
_MIN_ARTIFACT_BYTES = 1

# ComfyUI INT seed bounds (rgthree Seed node / KSampler / RandomNoise).
COMFYUI_MAX_SEED = 2**50

# Phase template node maps (single-branch templates; Python clones per job).
DEFAULT_CLIP_PATCH = {
    "prompt": ("20", "text"),
    "save_conditioning": ("211", "filename_prefix"),
}

DEFAULT_DIFFUSION_PATCH = {
    # The sampler owns its seed. It used to come from a "Seed (rgthree)" node,
    # a custom pack installed here and absent on the pod, so every remote image
    # render failed with missing_node_type. Nothing needed the extra node.
    "seed": ("17", "seed"),
    "width": ("167", "width"),
    "height": ("167", "height"),
    "load_conditioning": ("209", "path"),
    "zero_out": ("182", "conditioning"),
    "sampler": ("17", "positive"),
    "save_latent": ("205", "filename_prefix"),
}

DEFAULT_VAE_PATCH = {
    "load_latent": ("216", "path"),
    "decode": ("11", "samples"),
    "save": ("151", "filename_prefix"),
}

_CLIP_BRANCH_KEYS = ("prompt", "save_conditioning")
# Nodes cloned once per job. `seed` is deliberately absent: it is an input on
# the sampler, and listing it here clones whatever node it names a second time.
_DIFFUSION_BRANCH_KEYS = (
    "load_conditioning",
    "zero_out",
    "sampler",
    "save_latent",
)
_VAE_BRANCH_KEYS = ("load_latent", "decode", "save")

_SHARED_DIFFUSION_IDS = frozenset({"2", "157", "167"})

_BRANCH_ID_BASE = 10000
# Per-size EmptyLatent clones live far above the branch id range.
_LATENT_ID_BASE = 900000


def clamp_comfy_seed(seed: int) -> int:
    """Map any integer seed into ComfyUI's accepted range."""
    mod = COMFYUI_MAX_SEED
    return int(seed) % mod


def project_slug(project_dir: Path) -> str:
    """Filesystem-safe slug, unique per resolved path.

    The hash suffix keeps two projects with the same leaf directory name
    (e.g. clients/a/current and clients/b/current) from sharing ComfyUI
    scratch space and harvesting each other's artifacts.
    """
    resolved = Path(project_dir).resolve()
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", resolved.name).strip("_") or "project"
    digest = hashlib.sha256(str(resolved).encode()).hexdigest()[:8]
    return f"{slug}-{digest}"


def project_comfy_root(project_dir: Path) -> Path:
    """Per-project scratch for CLIP/diffusion intermediates (visible in the project)."""
    return paths.cache_dir(project_dir)


def project_conditioning_path(project_dir: Path, filename: str) -> Path:
    return project_comfy_root(project_dir) / "conditionings" / f"{filename}.conditioning"


def project_latent_path(project_dir: Path, filename: str) -> Path:
    return project_comfy_root(project_dir) / "latents" / f"{filename}.latent"


def _as_patch_tuple(value: Any) -> tuple[str, str]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return str(value[0]), str(value[1])
    raise RuntimeError(f"Invalid workflow_patch entry (want [node, field]): {value!r}")


def _branch_node_id(branch_index: int, slot: int) -> str:
    return str(_BRANCH_ID_BASE + branch_index * 10 + slot)


def _conditioning_prefix(slug: str, filename: str) -> str:
    return f"cm/{slug}/conditionings/{filename}"


def _latent_prefix(slug: str, filename: str) -> str:
    return f"cm/{slug}/latents/{filename}"


def _image_prefix(slug: str, filename: str) -> str:
    return f"cm/{slug}/images/{filename}"


def _latest_in_dir(directory: Path, filename: str, ext: str) -> Path | None:
    if not directory.is_dir():
        return None
    suffix = ext.lstrip(".")
    matches = sorted(directory.glob(f"{filename}_*.{suffix}"))
    if not matches:
        matches = sorted(directory.glob(f"{filename}*.{suffix}"))
    return matches[-1] if matches else None


def _artifact_usable(path: Path | None, *, min_bytes: int = _MIN_ARTIFACT_BYTES) -> bool:
    """True when ``path`` exists and is large enough to not be a truncated write."""
    if path is None:
        return False
    try:
        return path.is_file() and path.stat().st_size >= min_bytes
    except OSError:
        return False


def _remove_unusable(path: Path) -> None:
    """Delete empty/truncated project scratch so resume re-runs the phase."""
    try:
        if path.is_file() and not _artifact_usable(path):
            path.unlink()
    except OSError:
        pass


def _format_duration(seconds: float) -> str:
    return format_duration(seconds)


def _format_eta(elapsed: float, done: int, total: int) -> str | None:
    return format_eta(elapsed, done, total)


def _load_path_for_node(path: Path) -> str:
    """Absolute path for ModelPhaseSync Load* ``path`` overrides."""
    return str(path.resolve())


class ComfyClient:
    def __init__(self, backend: str | None = None) -> None:
        cfg = load_config()["comfyui"]
        # COMFY_HOST / COMFY_PORT let a rented pod redirect this at runtime
        # without touching config: the tunnel picks a free local port, and it
        # must not be the one local ComfyUI already occupies.
        host = os.environ.get("COMFY_HOST") or cfg["host"]
        port = os.environ.get("COMFY_PORT") or cfg["port"]
        self.base_url = f"http://{host}:{port}"
        self.output_dir = Path(cfg["output_dir"])
        self.input_dir = Path(cfg["input_dir"])
        self.cfg = cfg
        self.backend = (backend or cfg.get("image_backend") or "krea2").strip().lower()

    def _ensure_backend(self) -> str:
        backend = getattr(self, "backend", None)
        if not backend:
            backend = self.cfg.get("image_backend") or "krea2"
            self.backend = str(backend).strip().lower()
        return self.backend

    def _backend_cfg(self) -> dict[str, Any]:
        backend = self._ensure_backend()
        backends = self.cfg.get("backends") or {}
        if isinstance(backends, dict) and backend in backends:
            entry = backends[backend]
            if not isinstance(entry, dict):
                raise RuntimeError(
                    f"comfyui.backends.{backend} must be a mapping with workflows."
                )
            return entry

        if self.cfg.get("workflow"):
            return {"workflow": self.cfg["workflow"]}
        raise RuntimeError(
            f"Unknown image backend {backend!r}. "
            f"Configure comfyui.backends.{backend} in config/default.yaml."
        )

    def _merge_patch(
        self,
        defaults: dict[str, tuple[str, str]],
        raw: dict[str, Any] | None,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, tuple[str, str]]:
        merged = {**defaults, **(raw or {}), **(overrides or {})}
        return {key: _as_patch_tuple(val) for key, val in merged.items()}

    def _clip_patch_spec(self) -> dict[str, tuple[str, str]]:
        backend = self._backend_cfg()
        return self._merge_patch(
            DEFAULT_CLIP_PATCH,
            backend.get("clip_patch") or {},
            self.cfg.get("clip_patch") or {},
        )

    def _diffusion_patch_spec(self) -> dict[str, tuple[str, str]]:
        backend = self._backend_cfg()
        return self._merge_patch(
            DEFAULT_DIFFUSION_PATCH,
            backend.get("diffusion_patch") or backend.get("workflow_patch") or {},
            self.cfg.get("diffusion_patch") or self.cfg.get("workflow_patch") or {},
        )

    def _vae_patch_spec(self) -> dict[str, tuple[str, str]]:
        backend = self._backend_cfg()
        return self._merge_patch(
            DEFAULT_VAE_PATCH,
            backend.get("vae_patch") or backend.get("decode_patch") or {},
            self.cfg.get("vae_patch") or self.cfg.get("decode_patch") or {},
        )

    def _phase_workflow_path(self, phase: str) -> Path:
        name = self._ensure_backend()
        backend = self._backend_cfg()
        key = f"{phase}_workflow"
        raw = backend.get(key)
        if not raw and phase == "clip":
            raw = backend.get("workflow")
        if not raw and phase == "vae":
            raw = backend.get("decode_workflow")
        if not raw:
            raise RuntimeError(
                f"Set comfyui.backends.{name}.{key} "
                f"(e.g. comfy-ui/{name}_{phase}.json)."
            )
        return resolve_path(raw)

    def _workflow_path(self) -> Path:
        return self._phase_workflow_path("clip")

    def _load_workflow(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"ComfyUI workflow not found: {path}")
        return json.loads(path.read_text())

    def _require_node(self, wf: dict, node: str, field: str) -> None:
        if node not in wf:
            raise RuntimeError(
                f"ComfyUI workflow missing required node {node!r} "
                f"(backend={self.backend}). Update phase patch in config."
            )
        inputs = wf[node].get("inputs")
        if not isinstance(inputs, dict) or field not in inputs:
            raise RuntimeError(
                f"ComfyUI node {node!r} missing required input field {field!r}."
            )

    def _set_input(self, wf: dict, node: str, field: str, value: Any) -> None:
        self._require_node(wf, node, field)
        wf[node]["inputs"][field] = value

    def _clone_branch_nodes(
        self,
        wf: dict[str, Any],
        template: dict[str, Any],
        branch_src: dict[str, str],
        keys: tuple[str, ...],
        branch_index: int,
    ) -> dict[str, str]:
        ids: dict[str, str] = {}
        for slot, key in enumerate(keys):
            src_id = branch_src[key]
            if src_id not in template:
                raise RuntimeError(
                    f"Template missing branch node {src_id!r} for {key} "
                    f"(backend={self.backend})."
                )
            new_id = _branch_node_id(branch_index, slot)
            wf[new_id] = copy.deepcopy(template[src_id])
            ids[key] = new_id
        return ids

    def _require_project_dir(self, project_dir: Path | None) -> Path:
        if project_dir is None:
            raise ValueError(
                "project_dir is required so CLIP/latent scratch stays under "
                "the project (comfy/conditionings, comfy/latents)."
            )
        return Path(project_dir)

    def find_project_conditioning(
        self, project_dir: Path, filename: str
    ) -> Path | None:
        path = project_conditioning_path(project_dir, filename)
        if _artifact_usable(path):
            return path
        _remove_unusable(path)
        return None

    def find_project_latent(self, project_dir: Path, filename: str) -> Path | None:
        path = project_latent_path(project_dir, filename)
        if _artifact_usable(path):
            return path
        _remove_unusable(path)
        return None

    # --- where ComfyUI writes, which is not always this machine -------------
    #
    # output_dir is a local filesystem path, and every finder below used to read
    # it directly. That is correct exactly while ComfyUI shares a disk with us.
    # Pointed at a rented pod it is silently wrong: the render succeeds, the
    # files land on the pod, and the finder reports nothing was produced.

    @staticmethod
    def _pod() -> Any | None:
        from content_machine.remote import active_pod

        return active_pod()

    def scratch_dir(self, slug: str, kind: str) -> Path:
        """Where ComfyUI writes ``kind`` for this project — pod-side if remote."""
        pod = self._pod()
        if pod is not None:
            from content_machine.remote import comfy_root

            return Path(f"{comfy_root()}/output/cm/{slug}/{kind}")
        return self.output_dir / "cm" / slug / kind

    def find_scratch(
        self, slug: str, filename: str, kind: str, ext: str, *, fetch: bool
    ) -> Path | None:
        """Locate one artifact, bringing it home only when it has to come home.

        ``fetch`` is the whole distinction. A finished image is wanted here. A
        conditioning or a latent is wanted by the *next phase*, which runs
        wherever ComfyUI runs — pulling those down and pushing them back would
        move gigabytes across a network to hand the pod what it already has.
        """
        pod = self._pod()
        directory = self.scratch_dir(slug, kind)
        if pod is None:
            found = _latest_in_dir(directory, filename, ext)
            return found if _artifact_usable(found) else None

        from content_machine.remote import newest_remote, pull

        remote = newest_remote(pod, str(directory), filename)
        if remote is None:
            return None
        if not fetch:
            # A pod-side path. Only ever handed back to the pod.
            return Path(remote)
        dest = self.output_dir / "cm" / slug / kind / Path(remote).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if pull(pod, remote, dest) is None:
            return None
        return dest if _artifact_usable(dest) else None

    def find_comfy_scratch_conditioning(
        self, slug: str, filename: str
    ) -> Path | None:
        return self.find_scratch(
            slug, filename, "conditionings", "conditioning", fetch=False
        )

    def find_comfy_scratch_latent(self, slug: str, filename: str) -> Path | None:
        return self.find_scratch(slug, filename, "latents", "latent", fetch=False)

    def find_comfy_scratch_image(self, slug: str, filename: str) -> Path | None:
        return self.find_scratch(slug, filename, "images", "png", fetch=True)

    def _harvest(self, src: Path, dest: Path) -> Path:
        """Copy ``src`` → ``dest`` atomically; refuse empty/truncated sources."""
        if not _artifact_usable(src):
            raise RuntimeError(
                f"Refusing to harvest incomplete artifact: {src} "
                f"(size={src.stat().st_size if src.is_file() else 'missing'})"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + f".partial.{os.getpid()}")
        try:
            shutil.copy2(src, tmp)
            src_size = src.stat().st_size
            tmp_size = tmp.stat().st_size
            if tmp_size != src_size or not _artifact_usable(tmp):
                raise RuntimeError(
                    f"Harvest size mismatch for {src.name}: "
                    f"src={src_size} dest={tmp_size}"
                )
            os.replace(tmp, dest)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return dest

    def _ensure_harvested(
        self,
        *,
        project_dir: Path,
        dest: Path,
        src: Path | None,
        missing_msg: str,
    ) -> None:
        """Make sure ``dest`` is a complete copy of ``src`` (re-copy if truncated).

        A pod-side ``src`` is not copied at all: it is already where the next
        phase needs it, and there is nothing here to copy from.
        """
        if src is not None and self._pod() is not None and not src.exists():
            return
        if src is None:
            if _artifact_usable(dest):
                return
            _remove_unusable(dest)
            raise FileNotFoundError(missing_msg)
        try:
            src_size = src.stat().st_size
            dest_ok = (
                _artifact_usable(dest) and dest.stat().st_size >= src_size
            )
        except OSError:
            dest_ok = False
        if dest_ok:
            return
        _remove_unusable(dest)
        self._harvest(src, dest)
        current_reporter().log(f"    harvested {dest.relative_to(project_dir)}")

    def _clear_project_scratch(self, project_dir: Path, filename: str) -> None:
        for path in (
            project_conditioning_path(project_dir, filename),
            project_latent_path(project_dir, filename),
        ):
            if path.is_file():
                path.unlink()

    def build_clip_workflow(
        self,
        jobs: list[ImageJob],
        *,
        project_slug: str = "project",
        template: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """CLIP phase: shared CLIPLoader → encode → SaveConditioning per job."""
        if not jobs:
            raise ValueError("build_clip_workflow requires at least one ImageJob")
        for job in jobs:
            if job.reference_image:
                raise ValueError(
                    "reference_image is not supported. Stills use txt2img workflows only."
                )

        template = template if template is not None else self._load_workflow(
            self._phase_workflow_path("clip")
        )
        patch = self._clip_patch_spec()
        branch_src = {key: patch[key][0] for key in _CLIP_BRANCH_KEYS if key in patch}
        for key in _CLIP_BRANCH_KEYS:
            if key not in branch_src:
                raise RuntimeError(f"clip_patch missing {key!r}.")

        wf: dict[str, Any] = {}
        if "149" in template:
            wf["149"] = copy.deepcopy(template["149"])

        for i, job in enumerate(jobs):
            ids = self._clone_branch_nodes(
                wf, template, branch_src, _CLIP_BRANCH_KEYS, i
            )
            self._set_input(wf, ids["prompt"], "text", job.prompt)
            wf[ids["prompt"]]["inputs"]["clip"] = ["149", 0]
            self._set_input(
                wf,
                ids["save_conditioning"],
                "filename_prefix",
                _conditioning_prefix(project_slug, job.filename),
            )
            wf[ids["save_conditioning"]]["inputs"]["conditioning"] = [
                ids["prompt"],
                0,
            ]

        return wf

    def _apply_unet_override(self, workflow: dict[str, Any]) -> None:
        """Swap the DiT the workflow names, when the target asks for another.

        The workflow file names the local model, which is a Q5 GGUF because that
        is what a 24 GB M3 can hold. A rented GPU has no such limit, and the
        point of the remote target is that it inherits none of the local
        concessions. Swapping it needs the loader class too, not just the
        filename: a safetensors DiT does not load through UnetLoaderGGUF.
        """
        cfg = self._backend_cfg()
        unet = cfg.get("unet")
        if not unet:
            return
        loader = str(cfg.get("unet_loader") or "UnetLoaderGGUF")
        node_id = str(cfg.get("unet_node") or "")
        if not node_id:
            for nid, node in workflow.items():
                if isinstance(node, dict) and "unet_name" in (node.get("inputs") or {}):
                    node_id = nid
                    break
        node = workflow.get(node_id)
        if not isinstance(node, dict):
            raise RuntimeError(
                f"{self.backend}: no DiT loader node to override "
                f"(looked for {node_id or 'any node with unet_name'})."
            )
        inputs: dict[str, Any] = {"unet_name": str(unet)}
        if loader == "UNETLoader":
            inputs["weight_dtype"] = str(cfg.get("weight_dtype") or "default")
        node["inputs"] = inputs
        node["class_type"] = loader


    def build_diffusion_workflow(
        self,
        jobs: list[ImageJob],
        *,
        project_slug: str = "project",
        conditioning_paths: dict[str, str] | None = None,
        template: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Diffusion phase: LoadConditioning → KSampler → SaveLatent (no CLIP/VAE)."""
        if not jobs:
            raise ValueError("build_diffusion_workflow requires at least one ImageJob")

        template = template if template is not None else self._load_workflow(
            self._phase_workflow_path("diffusion")
        )
        self._apply_unet_override(template)
        patch = self._diffusion_patch_spec()
        branch_src = {
            key: patch[key][0] for key in _DIFFUSION_BRANCH_KEYS if key in patch
        }
        for key in _DIFFUSION_BRANCH_KEYS:
            if key not in branch_src:
                raise RuntimeError(f"diffusion_patch missing {key!r}.")

        produced = conditioning_paths or {}
        wf: dict[str, Any] = {}
        for nid in _SHARED_DIFFUSION_IDS:
            if nid in template:
                wf[nid] = copy.deepcopy(template[nid])

        # One EmptyLatent node per distinct explicit size, so a mixed batch
        # (e.g. 16:9 scenes + 1280x720 thumbnail) renders each job at its own
        # size instead of silently inheriting jobs[0]'s latent.
        latent_ids: dict[tuple[int, int], str] = {}

        def _latent_node_for(job: ImageJob) -> str:
            size = (int(job.width or 0), int(job.height or 0))
            if "167" not in wf or size == (0, 0):
                return "167"  # template default size
            nid = latent_ids.get(size)
            if nid is None:
                nid = str(_LATENT_ID_BASE + len(latent_ids))
                wf[nid] = copy.deepcopy(template["167"])
                wf[nid]["inputs"]["width"] = size[0]
                wf[nid]["inputs"]["height"] = size[1]
                latent_ids[size] = nid
            return nid

        for i, job in enumerate(jobs):
            ids = self._clone_branch_nodes(
                wf, template, branch_src, _DIFFUSION_BRANCH_KEYS, i
            )

            cond_path = produced.get(job.filename)
            if not cond_path:
                raise FileNotFoundError(
                    f"No conditioning path for {job.filename!r} "
                    "(expected under project comfy/conditionings/)."
                )

            load = wf[ids["load_conditioning"]]
            load.setdefault("inputs", {})
            load["inputs"]["path"] = cond_path
            load["inputs"].setdefault("conditioning_file", Path(cond_path).name)

            wf[ids["zero_out"]]["inputs"]["conditioning"] = [
                ids["load_conditioning"],
                0,
            ]

            # The seed is a field on the sampler, not a node of its own. It used
            # to come from a "Seed (rgthree)" node cloned alongside the sampler;
            # removing that pack left `seed` and `sampler` both naming node 17,
            # so the cloner made two copies of the KSampler and wired one's
            # LATENT output into the other's seed input. ComfyUI rejected the
            # prompt: received_type(LATENT) mismatch input_type(INT).
            seed_val = (
                clamp_comfy_seed(job.seed)
                if job.seed is not None
                else int(template[branch_src["sampler"]]["inputs"].get("seed", 0))
            )

            samp = wf[ids["sampler"]]["inputs"]
            samp["seed"] = seed_val
            samp["model"] = ["2", 0]
            samp["positive"] = [ids["load_conditioning"], 0]
            samp["negative"] = [ids["zero_out"], 0]
            samp["latent_image"] = [_latent_node_for(job), 0]

            self._set_input(
                wf,
                ids["save_latent"],
                "filename_prefix",
                _latent_prefix(project_slug, job.filename),
            )
            wf[ids["save_latent"]]["inputs"]["samples"] = [ids["sampler"], 0]

        return wf

    def build_vae_workflow(
        self,
        jobs: list[ImageJob],
        *,
        project_slug: str = "project",
        latent_paths: dict[str, str] | None = None,
        template: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """VAE phase: LoadLatentUpload → VAEDecode → SaveImage."""
        if not jobs:
            raise ValueError("build_vae_workflow requires at least one ImageJob")

        template = template if template is not None else self._load_workflow(
            self._phase_workflow_path("vae")
        )
        patch = self._vae_patch_spec()
        branch_src = {key: patch[key][0] for key in _VAE_BRANCH_KEYS if key in patch}
        for key in _VAE_BRANCH_KEYS:
            if key not in branch_src:
                raise RuntimeError(f"vae_patch missing {key!r}.")

        produced = latent_paths or {}
        wf: dict[str, Any] = {}
        if "127" in template:
            wf["127"] = copy.deepcopy(template["127"])

        for i, job in enumerate(jobs):
            ids = self._clone_branch_nodes(
                wf, template, branch_src, _VAE_BRANCH_KEYS, i
            )

            lat_path = produced.get(job.filename)
            if not lat_path:
                raise FileNotFoundError(
                    f"No latent path for {job.filename!r} "
                    "(expected under project comfy/latents/)."
                )

            load = wf[ids["load_latent"]]
            load.setdefault("inputs", {})
            load["inputs"]["path"] = lat_path
            load["inputs"].setdefault("latent_file", Path(lat_path).name)

            wf[ids["decode"]]["inputs"]["samples"] = [ids["load_latent"], 0]
            wf[ids["decode"]]["inputs"]["vae"] = ["127", 0]
            self._set_input(
                wf, ids["save"], "filename_prefix", _image_prefix(project_slug, job.filename)
            )
            wf[ids["save"]]["inputs"]["images"] = [ids["decode"], 0]

        return wf

    def queue_prompt(
        self, workflow: dict[str, Any], *, client_id: str | None = None
    ) -> str:
        client_id = client_id or str(uuid.uuid4())
        payload = {"prompt": workflow, "client_id": client_id}
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{self.base_url}/prompt", json=payload)
            if resp.is_error:
                detail = resp.text.strip()
                raise RuntimeError(
                    f"ComfyUI rejected prompt ({resp.status_code}): "
                    f"{detail or resp.reason_phrase}"
                )
            return resp.json()["prompt_id"]

    def _ws_url(self, client_id: str) -> str:
        base = self.base_url.rstrip("/")
        if base.startswith("https://"):
            ws_base = "wss://" + base[len("https://") :]
        elif base.startswith("http://"):
            ws_base = "ws://" + base[len("http://") :]
        else:
            ws_base = base
        return f"{ws_base}/ws?clientId={client_id}"

    def _connect_progress_ws(self, client_id: str) -> Any | None:
        try:
            import websocket
        except ImportError:
            return None
        try:
            ws = websocket.WebSocket()
            ws.settimeout(0.4)
            ws.connect(self._ws_url(client_id))
            return ws
        except Exception as exc:
            current_reporter().log(
                f"  (ComfyUI progress WebSocket unavailable: {exc}; "
                "falling back to HTTP + artifact polling)"
            )
            return None

    def _queue_state(self, prompt_id: str, http: httpx.Client) -> str:
        try:
            resp = http.get(f"{self.base_url}/queue")
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            return "unknown"
        for item in data.get("queue_running") or []:
            if len(item) > 1 and str(item[1]) == prompt_id:
                return "running"
        for idx, item in enumerate(data.get("queue_pending") or [], start=1):
            if len(item) > 1 and str(item[1]) == prompt_id:
                return f"queued #{idx}"
        return "waiting"

    def _drain_progress_ws(
        self,
        ws: Any,
        prompt_id: str,
        state: dict[str, Any],
    ) -> None:
        """Update ``state`` from ComfyUI websocket events (non-blocking)."""
        import websocket

        while True:
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                break
            except Exception:
                break
            if isinstance(raw, (bytes, bytearray)):
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            typ = msg.get("type")
            data = msg.get("data") or {}
            if data.get("prompt_id") not in (None, prompt_id):
                continue
            if typ == "progress":
                state["step"] = int(data.get("value") or 0)
                state["step_max"] = int(data.get("max") or 0)
                node = data.get("node")
                if node is not None:
                    state["node"] = str(node)
            elif typ == "executing":
                node = data.get("node")
                state["node"] = None if node is None else str(node)
            elif typ == "execution_error":
                state["error"] = data

    def _progress_line(
        self,
        *,
        label: str,
        elapsed: float,
        queue_state: str,
        done: int | None,
        total: int | None,
        latest: str | None,
        step: int | None,
        step_max: int | None,
        node: str | None,
    ) -> str:
        tag = label or self.backend
        parts = [f"  … {tag} ({self.backend})", queue_state]
        if done is not None and total is not None and total > 0:
            bit = f"{done}/{total} saved"
            if latest:
                bit += f" (+{latest})"
            parts.append(bit)
            eta = _format_eta(elapsed, done, total)
            if eta:
                parts.append(f"ETA ~{eta}")
        if step is not None and step_max:
            parts.append(f"step {step}/{step_max}")
            if node:
                parts.append(f"node {node}")
        parts.append(_format_duration(elapsed))
        return " · ".join(parts)

    def wait_for_prompt(
        self,
        prompt_id: str,
        timeout: float = 7200.0,
        *,
        client_id: str | None = None,
        label: str = "",
        ready_count: Callable[[], tuple[int, int, str | None]] | None = None,
        ws: Any | None = None,
    ) -> None:
        """Block until ComfyUI finishes ``prompt_id``.

        Prefers the progress WebSocket for sampler step updates, and optionally
        ``ready_count`` (done, total, latest_name) for multi-branch artifact
        progress (conditionings / latents / images appearing on disk).
        """
        start = time.time()
        own_ws = False
        if ws is None and client_id is not None:
            ws = self._connect_progress_ws(client_id)
            own_ws = ws is not None
        state: dict[str, Any] = {
            "step": None,
            "step_max": None,
            "node": None,
            "error": None,
        }
        last_print = 0.0
        last_signature = ""
        last_latest: str | None = None
        history_errors = 0
        # With a websocket attached, the tight loop only drains ws events;
        # HTTP /history + /queue polls back off to every ~2.5s.
        http_poll_interval = 2.5 if ws is not None else 1.5
        last_http_poll = 0.0
        queue_state: str = "unknown"
        from content_machine.remote import check_budget

        try:
            with httpx.Client(timeout=30.0) as client:
                while time.time() - start < timeout:
                    if ws is not None:
                        self._drain_progress_ws(ws, prompt_id, state)
                        if state.get("error") is not None:
                            raise RuntimeError(
                                f"ComfyUI execution_error: {state['error']}"
                            )

                    now = time.time()
                    if now - last_http_poll >= http_poll_interval or not last_http_poll:
                        last_http_poll = now
                        try:
                            resp = client.get(f"{self.base_url}/history/{prompt_id}")
                            resp.raise_for_status()
                            history = resp.json()
                            history_errors = 0
                        except (httpx.HTTPError, ValueError) as exc:
                            # Transient hiccups are common while ComfyUI is
                            # saturated; keep polling unless the server stays
                            # unreachable.
                            history_errors += 1
                            if history_errors >= 20:
                                raise RuntimeError(
                                    f"ComfyUI /history unreachable after "
                                    f"{history_errors} consecutive attempts: {exc}"
                                ) from exc
                            history = {}
                        if prompt_id in history:
                            status = history[prompt_id].get("status", {})
                            if status.get("status_str") == "error":
                                raise RuntimeError(
                                    f"ComfyUI prompt failed: {history[prompt_id]}"
                                )
                            if status.get("completed"):
                                return
                        queue_state = self._queue_state(prompt_id, client)

                    now = time.time()
                    elapsed = now - start

                    done = total = None
                    latest: str | None = None
                    if ready_count is not None:
                        done, total, latest = ready_count()
                        if latest:
                            last_latest = latest
                        latest = latest or last_latest
                        # All expected artifacts on disk and prompt left the queue —
                        # succeed even if /history is slow or missing (common on long
                        # multi-branch runs that outlive a stale waiter).
                        if (
                            total > 0
                            and done >= total
                            and elapsed > 5.0
                            and queue_state not in ("running",)
                            and not str(queue_state).startswith("queued")
                        ):
                            current_reporter().log(
                                f"  … {label or self.backend}: all {total} artifacts ready "
                                f"({_format_duration(elapsed)}); continuing"
                            )
                            return

                    # Every stage that runs for hours is a prompt being waited
                    # on, so the rental's budget only has to be checked here.
                    # After ready_count, not before: on a pod that call is also
                    # what copies finished artifacts down, and the last ones to
                    # land should come home before the machine is given back.
                    check_budget()

                    signature = (
                        f"{queue_state}|{done}|{total}|{latest}|"
                        f"{state.get('step')}|{state.get('step_max')}|"
                        f"{state.get('node')}"
                    )
                    # Update live progress on real change, else heartbeat every 15s.
                    if signature != last_signature or now - last_print >= 15.0:
                        reporter = current_reporter()
                        detail_parts = [queue_state]
                        if done is not None and total is not None and total > 0:
                            bit = f"{done}/{total} saved"
                            if latest:
                                bit += f" (+{latest})"
                            detail_parts.append(bit)
                        if state.get("step") is not None and state.get("step_max"):
                            detail_parts.append(
                                f"step {state['step']}/{state['step_max']}"
                            )
                            if state.get("node"):
                                detail_parts.append(f"node {state['node']}")
                        tag = label or self.backend
                        desc = f"{tag} · " + " · ".join(detail_parts)
                        if done is not None and total is not None and total > 0:
                            reporter.update(
                                completed=done, total=total, description=desc
                            )
                        else:
                            reporter.update(description=desc)
                        last_print = now
                        last_signature = signature
                    time.sleep(0.5 if ws is not None else 1.5)
        finally:
            if own_ws and ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
        if ready_count is not None:
            done, total, _ = ready_count()
            if total > 0 and done >= total:
                current_reporter().log(
                    f"  … {label or self.backend}: timed out but all {total} artifacts "
                    "are present; continuing"
                )
                return
        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out")

    def _execute_prompt(
        self,
        workflow: dict[str, Any],
        *,
        label: str = "",
        ready_count: Callable[[], tuple[int, int, str | None]] | None = None,
        timeout: float = 7200.0,
    ) -> str:
        """Queue a prompt with progress WS attached, then wait."""
        client_id = str(uuid.uuid4())
        ws = self._connect_progress_ws(client_id)
        try:
            prompt_id = self.queue_prompt(workflow, client_id=client_id)
            self.wait_for_prompt(
                prompt_id,
                timeout=timeout,
                client_id=client_id,
                label=label,
                ready_count=ready_count,
                ws=ws,
            )
            return prompt_id
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/system_stats")
                return resp.status_code == 200
        except Exception:
            return False

    def _phase_timeout(self, job_count: int) -> float:
        """Scale wait budget with branch count (krea2 ~7–15 min/scene)."""
        return max(7200.0, float(job_count) * 20.0 * 60.0 + 1800.0)

    def _live_artifact_progress(
        self,
        *,
        project_dir: Path,
        slug: str,
        filenames: list[str],
        kind: str,
    ) -> Callable[[], tuple[int, int, str | None]]:
        """Count + harvest artifacts produced by the *current* Comfy prompt.

        Scratch dirs keep older ``scene_000_00001_.png`` etc. from prior runs.
        We snapshot the latest path/mtime at phase start and only treat a file
        as done when a *newer* scratch artifact appears (or the project dest
        was harvested this run).

        Harvest waits until the scratch file size is stable across two polls so
        we never copy a mid-write ``torch.save`` / SaveLatent truncation.
        """
        finders = {
            "conditioning": self.find_comfy_scratch_conditioning,
            "latent": self.find_comfy_scratch_latent,
            "image": self.find_comfy_scratch_image,
        }
        dest_fns = {
            "conditioning": lambda name: project_conditioning_path(project_dir, name),
            "latent": lambda name: project_latent_path(project_dir, name),
            # VAE stills are copied to images/ after the phase; during the wait we
            # only track Comfy scratch appearance for progress.
            "image": None,
        }
        finder = finders[kind]
        dest_fn = dest_fns[kind]
        harvested: set[str] = set()
        # name -> (resolved_path, size) seen on a prior poll; harvest on match.
        pending_stable: dict[str, tuple[str, int]] = {}
        baseline: dict[str, tuple[str, int] | None] = {}
        stale = 0
        for name in filenames:
            src = finder(slug, name)
            if src is None:
                baseline[name] = None
                continue
            try:
                baseline[name] = (str(src.resolve()), src.stat().st_mtime_ns)
            except OSError:
                baseline[name] = None
                continue
            stale += 1
        if stale:
            current_reporter().log(
                f"    (ignoring {stale}/{len(filenames)} pre-existing {kind} "
                "scratch file(s) from earlier runs)"
            )

        def _is_new_scratch(src: Path, name: str) -> bool:
            prev = baseline.get(name)
            if prev is None:
                return True
            prev_path, prev_mtime_ns = prev
            try:
                st = src.stat()
                cur = str(src.resolve())
            except OSError:
                return False
            if cur != prev_path:
                return True
            return st.st_mtime_ns > prev_mtime_ns

        def ready() -> tuple[int, int, str | None]:
            latest: str | None = None
            for name in filenames:
                if name in harvested:
                    continue
                if dest_fn is not None:
                    dest = dest_fn(name)
                    if _artifact_usable(dest):
                        harvested.add(name)
                        latest = name
                        continue
                    _remove_unusable(dest)
                src = finder(slug, name)
                if src is None or not _is_new_scratch(src, name):
                    continue
                try:
                    size = src.stat().st_size
                    resolved = str(src.resolve())
                except OSError:
                    continue
                prev = pending_stable.get(name)
                if prev is None or prev[0] != resolved or prev[1] != size:
                    # Size still changing (or first sight) — wait one more poll.
                    pending_stable[name] = (resolved, size)
                    continue
                if dest_fn is not None:
                    dest = dest_fn(name)
                    self._harvest(src, dest)
                    current_reporter().log(
                        f"    harvested {dest.relative_to(project_dir)}"
                    )
                pending_stable.pop(name, None)
                harvested.add(name)
                latest = name
            return len(harvested), len(filenames), latest

        return ready

    def _latent_for_node(
        self, project_dir: Path, slug: str, filename: str
    ) -> Path | None:
        """The path the VAE workflow should load this latent from.

        The same rule as a conditioning, and it was missed when that one was
        fixed: a latent stays wherever ComfyUI wrote it, so on a pod the VAE
        phase must be given the pod's path. Looking locally finds nothing —
        because nothing was ever brought down, by design — and the run dies
        after CLIP and diffusion have both already succeeded there.
        """
        if self._pod() is None:
            return self.find_project_latent(project_dir, filename)
        found = self.find_comfy_scratch_latent(slug, filename)
        if found is not None:
            return found
        # Sampled on an earlier, local run: send it back up.
        local = self.find_project_latent(project_dir, filename)
        if local is None:
            return None
        from content_machine.remote import push

        push(self._pod(), local, f"cm/{slug}/latents/{local.name}")
        return self.find_comfy_scratch_latent(slug, filename)


    def _conditioning_for_node(
        self, project_dir: Path, slug: str, filename: str
    ) -> Path | None:
        """The path the diffusion workflow should load this conditioning from.

        Whichever machine ComfyUI is on has to be able to open it. Locally that
        is the project's own copy; on a pod it is the pod's scratch, because a
        local path handed to a remote LoadConditioning names a file that machine
        does not have.
        """
        if self._pod() is None:
            return self.find_project_conditioning(project_dir, filename)
        found = self.find_comfy_scratch_conditioning(slug, filename)
        if found is not None:
            return found
        # Encoded on an earlier, local run: send it back up to the pod.
        local = self.find_project_conditioning(project_dir, filename)
        if local is None:
            return None
        from content_machine.remote import push

        pod = self._pod()
        push(pod, local, f"cm/{slug}/conditionings/{local.name}")
        return self.find_comfy_scratch_conditioning(slug, filename)


    def _run_phases(
        self,
        *,
        project_dir: Path,
        need_clip: list[ImageJob],
        need_diffusion: list[ImageJob],
        need_vae: list[ImageJob],
    ) -> float:
        """Queue CLIP → diffusion → VAE; harvest scratch into project ``comfy/``."""
        slug = project_slug(project_dir)
        elapsed = 0.0
        reporter = current_reporter()

        if need_clip:
            names = ", ".join(j.filename for j in need_clip)
            reporter.log(f"  Phase CLIP ({len(need_clip)}): {names}")
            wf = self.build_clip_workflow(need_clip, project_slug=slug)
            t0 = time.time()
            with reporter.task(f"CLIP ({self.backend})", total=len(need_clip)):
                self._execute_prompt(
                    wf,
                    label="CLIP",
                    ready_count=self._live_artifact_progress(
                        project_dir=project_dir,
                        slug=slug,
                        filenames=[j.filename for j in need_clip],
                        kind="conditioning",
                    ),
                    timeout=self._phase_timeout(len(need_clip)),
                )
            elapsed += time.time() - t0
            for job in need_clip:
                dest = project_conditioning_path(project_dir, job.filename)
                src = self.find_comfy_scratch_conditioning(slug, job.filename)
                self._ensure_harvested(
                    project_dir=project_dir,
                    dest=dest,
                    src=src,
                    missing_msg=(
                        f"No Comfy conditioning for {job.filename!r} "
                        f"under {self.output_dir / 'cm' / slug / 'conditionings'}"
                    ),
                )

        if need_diffusion:
            cond_paths: dict[str, str] = {}
            for job in need_diffusion:
                found = self._conditioning_for_node(project_dir, slug, job.filename)
                if found is None:
                    raise FileNotFoundError(
                        f"No conditioning for {job.filename!r} "
                        f"(expected {project_conditioning_path(project_dir, job.filename)})"
                    )
                cond_paths[job.filename] = _load_path_for_node(found)
            names = ", ".join(j.filename for j in need_diffusion)
            reporter.log(f"  Phase diffusion ({len(need_diffusion)}): {names}")
            wf = self.build_diffusion_workflow(
                need_diffusion,
                project_slug=slug,
                conditioning_paths=cond_paths,
            )
            t0 = time.time()
            with reporter.task(f"diffusion ({self.backend})", total=len(need_diffusion)):
                self._execute_prompt(
                    wf,
                    label="diffusion",
                    ready_count=self._live_artifact_progress(
                        project_dir=project_dir,
                        slug=slug,
                        filenames=[j.filename for j in need_diffusion],
                        kind="latent",
                    ),
                    timeout=self._phase_timeout(len(need_diffusion)),
                )
            elapsed += time.time() - t0
            for job in need_diffusion:
                dest = project_latent_path(project_dir, job.filename)
                src = self.find_comfy_scratch_latent(slug, job.filename)
                self._ensure_harvested(
                    project_dir=project_dir,
                    dest=dest,
                    src=src,
                    missing_msg=(
                        f"No Comfy latent for {job.filename!r} "
                        f"under {self.output_dir / 'cm' / slug / 'latents'}"
                    ),
                )

        if need_vae:
            lat_paths: dict[str, str] = {}
            for job in need_vae:
                found = self._latent_for_node(project_dir, slug, job.filename)
                if found is None:
                    raise FileNotFoundError(
                        f"No latent for {job.filename!r} "
                        f"(expected {project_latent_path(project_dir, job.filename)})"
                    )
                lat_paths[job.filename] = _load_path_for_node(found)
            names = ", ".join(j.filename for j in need_vae)
            reporter.log(f"  Phase VAE ({len(need_vae)}): {names}")
            wf = self.build_vae_workflow(
                need_vae,
                project_slug=slug,
                latent_paths=lat_paths,
            )
            t0 = time.time()
            with reporter.task(f"VAE ({self.backend})", total=len(need_vae)):
                self._execute_prompt(
                    wf,
                    label="VAE",
                    ready_count=self._live_artifact_progress(
                        project_dir=project_dir,
                        slug=slug,
                        filenames=[j.filename for j in need_vae],
                        kind="image",
                    ),
                    timeout=self._phase_timeout(len(need_vae)),
                )
            elapsed += time.time() - t0

        return elapsed

    def generate_image(
        self,
        job: ImageJob,
        dest: Path,
        force: bool = False,
        project_dir: Path | None = None,
    ) -> tuple[Path, float]:
        """Render one still through CLIP → diffusion → VAE (single-job batch)."""
        start = time.time()
        produced = self.generate_images_batch(
            [job],
            dest.parent,
            force=force,
            project_dir=project_dir,
            dest_overrides={job.filename: dest},
        )
        return produced[0], time.time() - start

    def generate_images_batch(
        self,
        jobs: list[ImageJob],
        images_dir: Path,
        force: bool = False,
        benchmark: list[BenchmarkEntry] | None = None,
        project_dir: Path | None = None,
        dest_overrides: dict[str, Path] | None = None,
    ) -> list[Path]:
        """Three-phase generation: CLIP → diffusion → VAE with per-project resume.

        Intermediates live under ``{project}/comfy/conditionings/`` and
        ``{project}/comfy/latents/``. Comfy scratch uses ``cm/{slug}/…`` so
        concurrent projects do not overwrite each other.
        """
        project_dir = self._require_project_dir(project_dir)
        slug = project_slug(project_dir)
        images_dir.mkdir(parents=True, exist_ok=True)
        overrides = dest_overrides or {}

        def _dest_for(job: ImageJob) -> Path:
            return overrides.get(job.filename, images_dir / f"{job.filename}.png")

        total = len(jobs)
        pending: list[ImageJob] = []
        paths_by_name: dict[str, Path] = {}

        for job in jobs:
            dest = _dest_for(job)
            if dest.exists() and not force:
                current_reporter().log(f"skip existing {job.filename}")
                log_image_job(
                    filename=job.filename,
                    prompt=job.prompt,
                    seed=job.seed,
                    dest=str(dest),
                    skipped=True,
                    scene_id=job.scene_id,
                    beat_id=job.beat_id,
                )
                paths_by_name[job.filename] = dest
            else:
                pending.append(job)

        if force:
            for job in pending:
                self._clear_project_scratch(project_dir, job.filename)

        need_clip = [
            job
            for job in pending
            if force
            or self.find_project_conditioning(project_dir, job.filename) is None
        ]
        need_diffusion = [
            job
            for job in pending
            if force or self.find_project_latent(project_dir, job.filename) is None
        ]
        need_vae = list(pending)

        current_reporter().log(
            f"ComfyUI backend={self.backend} project={slug} "
            f"scratch={project_comfy_root(project_dir)} "
            f"CLIP={self._phase_workflow_path('clip').name} "
            f"diffusion={self._phase_workflow_path('diffusion').name} "
            f"VAE={self._phase_workflow_path('vae').name} "
            f"({len(pending)} to render / {total} total; "
            f"clip={len(need_clip)} diffusion={len(need_diffusion)} "
            f"vae={len(need_vae)})"
        )

        if not pending:
            return [paths_by_name[job.filename] for job in jobs]

        for job in pending:
            current_reporter().log(f"  {job.filename} (seed={job.seed})")

        try:
            elapsed = self._run_phases(
                project_dir=project_dir,
                need_clip=need_clip,
                need_diffusion=need_diffusion,
                need_vae=need_vae,
            )
            per = elapsed / max(len(pending), 1)
            for job in pending:
                dest = _dest_for(job)
                src = self.find_comfy_scratch_image(slug, job.filename)
                if src is None:
                    raise FileNotFoundError(
                        f"No output image for {job.filename!r} "
                        f"under {self.output_dir / 'cm' / slug / 'images'}"
                    )
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                paths_by_name[job.filename] = dest
                log_image_job(
                    filename=job.filename,
                    prompt=job.prompt,
                    seed=job.seed,
                    dest=str(dest),
                    source=str(src),
                    elapsed_sec=per,
                    scene_id=job.scene_id,
                    beat_id=job.beat_id,
                )
                if benchmark is not None:
                    benchmark.append(
                        BenchmarkEntry(
                            scene_id=job.scene_id,
                            image_sec=per,
                            notes=(
                                f"backend={self.backend} file={job.filename} "
                                f"batch={len(pending)} project={slug}"
                            ),
                        )
                    )
            current_reporter().log(
                f"  done ({len(pending)} images in {elapsed:.1f}s)"
            )
        except Exception as exc:
            for job in pending:
                log_image_job(
                    filename=job.filename,
                    prompt=job.prompt,
                    seed=job.seed,
                    dest=str(_dest_for(job)),
                    error=f"{type(exc).__name__}: {exc}",
                    scene_id=job.scene_id,
                    beat_id=job.beat_id,
                )
            raise

        return [paths_by_name[job.filename] for job in jobs]
