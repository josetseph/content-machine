from __future__ import annotations

import copy
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from content_machine.config import load_config, resolve_path
from content_machine.models import BenchmarkEntry, ImageJob
from content_machine.project_log import log_image_job

# ComfyUI INT seed bounds (rgthree Seed node / KSampler / RandomNoise).
COMFYUI_MAX_SEED = 2**50

# Single-branch template node IDs (zimage / krea2 share this layout).
DEFAULT_ZIMAGE_PATCH = {
    "prompt": ("20", "text"),
    "seed": ("54", "seed"),
    "prefix": ("151", "filename_prefix"),
    "width": ("167", "width"),
    "height": ("167", "height"),
    "zero_out": ("182", "conditioning"),
    "sampler": ("17", "positive"),
    "decode": ("11", "samples"),
    "save": ("151", "images"),
}

# Back-compat alias for older tests/imports.
DEFAULT_WORKFLOW_PATCH = DEFAULT_ZIMAGE_PATCH

# Shared loaders / sampling / latent — kept once across all branches.
_SHARED_NODE_IDS = frozenset({"2", "127", "149", "157", "163", "167"})

# Branch template nodes cloned per job (encode / zero / seed / sampler / decode / save).
_BRANCH_NODE_KEYS = ("prompt", "zero_out", "seed", "sampler", "decode", "save")

# Node IDs for SyncBarrierN when N >= 2.
_CLIP_BARRIER_ID = "9000"
_UNET_BARRIER_ID = "9001"

# Per-branch ID block starts here (branch i uses 10000 + i*10 …).
_BRANCH_ID_BASE = 10000


def clamp_comfy_seed(seed: int) -> int:
    """Map any integer seed into ComfyUI's accepted range."""
    mod = COMFYUI_MAX_SEED
    return int(seed) % mod


def _as_patch_tuple(value: Any) -> tuple[str, str]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return str(value[0]), str(value[1])
    raise RuntimeError(f"Invalid workflow_patch entry (want [node, field]): {value!r}")


def _branch_node_id(branch_index: int, slot: int) -> str:
    return str(_BRANCH_ID_BASE + branch_index * 10 + slot)


class ComfyClient:
    def __init__(self, backend: str | None = None) -> None:
        cfg = load_config()["comfyui"]
        self.base_url = f"http://{cfg['host']}:{cfg['port']}"
        self.output_dir = Path(cfg["output_dir"])
        self.input_dir = Path(cfg["input_dir"])
        self.cfg = cfg
        self.backend = (backend or cfg.get("image_backend") or "zimage").strip().lower()

    def _ensure_backend(self) -> str:
        backend = getattr(self, "backend", None)
        if not backend:
            backend = (self.cfg.get("image_backend") or "zimage")
            self.backend = str(backend).strip().lower()
        return self.backend

    def _backend_cfg(self) -> dict[str, Any]:
        backend = self._ensure_backend()
        backends = self.cfg.get("backends") or {}
        if isinstance(backends, dict) and backend in backends:
            entry = backends[backend]
            if not isinstance(entry, dict):
                raise RuntimeError(
                    f"comfyui.backends.{backend} must be a mapping with workflow/…"
                )
            return entry

        # Legacy single-workflow config (pre-backends).
        if self.cfg.get("workflow"):
            return {
                "workflow": self.cfg["workflow"],
                "workflow_patch": {},
            }
        raise RuntimeError(
            f"Unknown image backend {backend!r}. "
            f"Configure comfyui.backends.{backend} in config/default.yaml."
        )

    def _patch_spec(self) -> dict[str, Any]:
        backend = self._backend_cfg()
        raw = backend.get("workflow_patch") or {}
        # Top-level workflow_patch still overrides for the active backend.
        overrides = self.cfg.get("workflow_patch") or {}
        merged = {**DEFAULT_ZIMAGE_PATCH, **raw, **overrides}
        return {key: _as_patch_tuple(val) for key, val in merged.items()}

    def _workflow_path(self) -> Path:
        name = self._ensure_backend()
        backend = self._backend_cfg()
        raw = backend.get("workflow") or self.cfg.get("workflow")
        if not raw:
            raise RuntimeError(
                f"Set comfyui.backends.{name}.workflow "
                "(e.g. comfy-ui/zimage.json or comfy-ui/krea2.json)."
            )
        return resolve_path(raw)

    def _load_workflow(self) -> dict[str, Any]:
        path = self._workflow_path()
        if not path.exists():
            raise FileNotFoundError(f"ComfyUI workflow not found: {path}")
        return json.loads(path.read_text())

    def _require_node(self, wf: dict, node: str, field: str) -> None:
        if node not in wf:
            raise RuntimeError(
                f"ComfyUI workflow missing required node {node!r} "
                f"(backend={self.backend}). Update workflow_patch in config."
            )
        inputs = wf[node].get("inputs")
        if not isinstance(inputs, dict) or field not in inputs:
            raise RuntimeError(
                f"ComfyUI node {node!r} missing required input field {field!r}."
            )

    def _set_input(self, wf: dict, node: str, field: str, value: Any) -> None:
        self._require_node(wf, node, field)
        wf[node]["inputs"][field] = value

    def _patch(self, workflow: dict, job: ImageJob) -> dict[str, Any]:
        """Legacy single-job patch — prefer ``build_txt2img_workflow`` for new code."""
        return self.build_txt2img_workflow([job], template=workflow)

    def build_txt2img_workflow(
        self,
        jobs: list[ImageJob],
        *,
        template: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a txt2img graph for N jobs.

        N=1: single branch, no SyncBarrierN.
        N>=2: clone branches + SyncBarrierN after CLIP and after KSampler
        (requires ComfyUI-ModelPhaseSync).
        """
        if not jobs:
            raise ValueError("build_txt2img_workflow requires at least one ImageJob")
        for job in jobs:
            if job.reference_image:
                raise ValueError(
                    "reference_image is not supported. Stills use txt2img workflows only."
                )

        template = template if template is not None else self._load_workflow()
        patch = self._patch_spec()

        # Resolve template branch node IDs from patch map.
        branch_src: dict[str, str] = {}
        for key in _BRANCH_NODE_KEYS:
            if key not in patch:
                raise RuntimeError(
                    f"workflow_patch missing {key!r} (needed to clone branches)."
                )
            branch_src[key] = patch[key][0]

        # Shared graph: loaders + sampling + latent (+ optional lora toggle).
        wf: dict[str, Any] = {}
        for nid in _SHARED_NODE_IDS:
            if nid in template:
                wf[nid] = copy.deepcopy(template[nid])

        # Shared size from first job (scene stills share style.yaml dimensions).
        first = jobs[0]
        if "167" in wf:
            if first.width:
                wf["167"]["inputs"]["width"] = int(first.width)
            if first.height:
                wf["167"]["inputs"]["height"] = int(first.height)

        n = len(jobs)
        use_barriers = n >= 2
        encode_ids: list[str] = []
        sampler_ids: list[str] = []
        decode_ids: list[str] = []

        for i, job in enumerate(jobs):
            ids = {
                "prompt": _branch_node_id(i, 0),
                "zero_out": _branch_node_id(i, 1),
                "seed": _branch_node_id(i, 2),
                "sampler": _branch_node_id(i, 3),
                "decode": _branch_node_id(i, 4),
                "save": _branch_node_id(i, 5),
            }
            for key, new_id in ids.items():
                src_id = branch_src[key]
                if src_id not in template:
                    raise RuntimeError(
                        f"Template missing branch node {src_id!r} for {key} "
                        f"(backend={self.backend})."
                    )
                wf[new_id] = copy.deepcopy(template[src_id])

            # Prompt + CLIP wiring.
            self._set_input(wf, ids["prompt"], "text", job.prompt)
            wf[ids["prompt"]]["inputs"]["clip"] = ["149", 0]

            # Zero-out negative from this branch's positive.
            wf[ids["zero_out"]]["inputs"]["conditioning"] = [ids["prompt"], 0]

            # Per-job seed.
            seed_val = (
                clamp_comfy_seed(job.seed)
                if job.seed is not None
                else int(template[branch_src["seed"]]["inputs"].get("seed", 0))
            )
            self._set_input(wf, ids["seed"], "seed", seed_val)

            # KSampler wiring.
            samp = wf[ids["sampler"]]["inputs"]
            samp["seed"] = [ids["seed"], 0]
            samp["model"] = ["2", 0]
            samp["negative"] = [ids["zero_out"], 0]
            samp["latent_image"] = ["167", 0]
            if use_barriers:
                # positive filled after barrier node is created
                pass
            else:
                samp["positive"] = [ids["prompt"], 0]

            # VAE decode + save.
            if use_barriers:
                # samples filled after UNet barrier
                pass
            else:
                wf[ids["decode"]]["inputs"]["samples"] = [ids["sampler"], 0]
            wf[ids["decode"]]["inputs"]["vae"] = ["127", 0]
            self._set_input(wf, ids["save"], "filename_prefix", job.filename)
            wf[ids["save"]]["inputs"]["images"] = [ids["decode"], 0]

            encode_ids.append(ids["prompt"])
            sampler_ids.append(ids["sampler"])
            decode_ids.append(ids["decode"])

        if use_barriers:
            clip_inputs = {
                f"in_{i + 1}": [eid, 0] for i, eid in enumerate(encode_ids)
            }
            wf[_CLIP_BARRIER_ID] = {
                "inputs": clip_inputs,
                "class_type": "SyncBarrierN",
                "_meta": {"title": "CLIP Barrier (N-way)"},
            }
            unet_inputs = {
                f"in_{i + 1}": [sid, 0] for i, sid in enumerate(sampler_ids)
            }
            wf[_UNET_BARRIER_ID] = {
                "inputs": unet_inputs,
                "class_type": "SyncBarrierN",
                "_meta": {"title": "UNet Barrier (N-way)"},
            }
            for i, sid in enumerate(sampler_ids):
                wf[sid]["inputs"]["positive"] = [_CLIP_BARRIER_ID, i]
            for i, did in enumerate(decode_ids):
                wf[did]["inputs"]["samples"] = [_UNET_BARRIER_ID, i]

        return wf

    def queue_prompt(self, workflow: dict[str, Any]) -> str:
        client_id = str(uuid.uuid4())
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

    def wait_for_prompt(self, prompt_id: str, timeout: float = 7200.0) -> None:
        start = time.time()
        last_heartbeat = start
        with httpx.Client(timeout=30.0) as client:
            while time.time() - start < timeout:
                resp = client.get(f"{self.base_url}/history/{prompt_id}")
                resp.raise_for_status()
                history = resp.json()
                if prompt_id in history:
                    status = history[prompt_id].get("status", {})
                    if status.get("completed"):
                        if status.get("status_str") == "error":
                            raise RuntimeError(
                                f"ComfyUI prompt failed: {history[prompt_id]}"
                            )
                        return
                now = time.time()
                if now - last_heartbeat >= 60.0:
                    print(
                        f"  …still waiting on ComfyUI ({self.backend}) "
                        f"({int(now - start)}s)",
                        flush=True,
                    )
                    last_heartbeat = now
                time.sleep(2.0)
        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out")

    def find_output_image(self, prefix: str) -> Path | None:
        matches = sorted(self.output_dir.glob(f"{prefix}_*.png"))
        if not matches:
            matches = sorted(self.output_dir.glob(f"{prefix}*.png"))
        return matches[-1] if matches else None

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/system_stats")
                return resp.status_code == 200
        except Exception:
            return False

    def generate_image(
        self,
        job: ImageJob,
        dest: Path,
        force: bool = False,
        project_dir: Path | None = None,
    ) -> tuple[Path, float]:
        """Render one still (N=1 graph, no SyncBarrier)."""
        del project_dir
        if dest.exists() and not force:
            log_image_job(
                filename=job.filename,
                prompt=job.prompt,
                negative_prompt=job.negative_prompt,
                seed=job.seed,
                dest=str(dest),
                skipped=True,
                scene_id=job.scene_id,
                beat_id=job.beat_id,
            )
            return dest, 0.0

        workflow = self.build_txt2img_workflow([job])
        start = time.time()
        try:
            prompt_id = self.queue_prompt(workflow)
            self.wait_for_prompt(prompt_id)
            elapsed = time.time() - start

            src = self.find_output_image(job.filename)
            if src is None:
                raise FileNotFoundError(f"No output image for prefix {job.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            log_image_job(
                filename=job.filename,
                prompt=job.prompt,
                negative_prompt=job.negative_prompt,
                seed=job.seed,
                dest=str(dest),
                source=str(src),
                elapsed_sec=elapsed,
                scene_id=job.scene_id,
                beat_id=job.beat_id,
            )
            return dest, elapsed
        except Exception as exc:
            log_image_job(
                filename=job.filename,
                prompt=job.prompt,
                negative_prompt=job.negative_prompt,
                seed=job.seed,
                dest=str(dest),
                error=f"{type(exc).__name__}: {exc}",
                scene_id=job.scene_id,
                beat_id=job.beat_id,
            )
            raise

    def generate_images_batch(
        self,
        jobs: list[ImageJob],
        images_dir: Path,
        force: bool = False,
        benchmark: list[BenchmarkEntry] | None = None,
        project_dir: Path | None = None,
        dest_overrides: dict[str, Path] | None = None,
    ) -> list[Path]:
        """Generate stills in one ComfyUI prompt (SyncBarrierN when N>=2).

        ``dest_overrides`` maps ``job.filename`` → output path (e.g. thumbnail.png
        outside ``images/``). Unlisted jobs write to ``images_dir / f"{filename}.png"``.
        """
        del project_dir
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
                print(f"skip existing {job.filename}", flush=True)
                log_image_job(
                    filename=job.filename,
                    prompt=job.prompt,
                    negative_prompt=job.negative_prompt,
                    seed=job.seed,
                    dest=str(dest),
                    skipped=True,
                    scene_id=job.scene_id,
                    beat_id=job.beat_id,
                )
                paths_by_name[job.filename] = dest
            else:
                pending.append(job)

        print(
            f"ComfyUI backend={self.backend} workflow={self._workflow_path().name} "
            f"({len(pending)} to render / {total} total"
            f"{', SyncBarrierN' if len(pending) >= 2 else ', single-branch'})",
            flush=True,
        )

        if pending:
            for i, job in enumerate(pending, start=1):
                print(
                    f"  batch [{i}/{len(pending)}] {job.filename} "
                    f"(seed={job.seed})",
                    flush=True,
                )
            workflow = self.build_txt2img_workflow(pending)
            start = time.time()
            try:
                prompt_id = self.queue_prompt(workflow)
                self.wait_for_prompt(prompt_id)
                elapsed = time.time() - start
                per = elapsed / max(len(pending), 1)
                for job in pending:
                    dest = _dest_for(job)
                    src = self.find_output_image(job.filename)
                    if src is None:
                        raise FileNotFoundError(
                            f"No output image for prefix {job.filename}"
                        )
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
                    paths_by_name[job.filename] = dest
                    log_image_job(
                        filename=job.filename,
                        prompt=job.prompt,
                        negative_prompt=job.negative_prompt,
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
                                stage="image",
                                item=job.filename,
                                elapsed_sec=per,
                                extra={
                                    "backend": self.backend,
                                    "scene_id": job.scene_id,
                                    "batch_size": len(pending),
                                },
                            )
                        )
                print(
                    f"  batch done ({len(pending)} images in {elapsed:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                for job in pending:
                    log_image_job(
                        filename=job.filename,
                        prompt=job.prompt,
                        negative_prompt=job.negative_prompt,
                        seed=job.seed,
                        dest=str(_dest_for(job)),
                        error=f"{type(exc).__name__}: {exc}",
                        scene_id=job.scene_id,
                        beat_id=job.beat_id,
                    )
                raise

        return [paths_by_name[job.filename] for job in jobs]
