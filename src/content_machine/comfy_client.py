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

# Phase template node maps (single-branch templates; Python clones per job).
DEFAULT_CLIP_PATCH = {
    "prompt": ("20", "text"),
    "save_conditioning": ("211", "filename_prefix"),
}

DEFAULT_DIFFUSION_PATCH = {
    "seed": ("54", "seed"),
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

# Back-compat aliases for older tests/imports.
DEFAULT_WORKFLOW_PATCH = DEFAULT_DIFFUSION_PATCH
DEFAULT_ZIMAGE_PATCH = DEFAULT_DIFFUSION_PATCH
DEFAULT_DECODE_PATCH = DEFAULT_VAE_PATCH

_CLIP_BRANCH_KEYS = ("prompt", "save_conditioning")
_DIFFUSION_BRANCH_KEYS = (
    "load_conditioning",
    "zero_out",
    "seed",
    "sampler",
    "save_latent",
)
_VAE_BRANCH_KEYS = ("load_latent", "decode", "save")

_SHARED_DIFFUSION_IDS = frozenset({"2", "157", "167"})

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


def _conditioning_prefix(filename: str) -> str:
    return f"conditionings/{filename}"


def _latent_prefix(filename: str) -> str:
    return f"latents/{filename}"


def _latest_in_dir(directory: Path, filename: str, ext: str) -> Path | None:
    if not directory.is_dir():
        return None
    matches = sorted(directory.glob(f"{filename}_*.{ext.lstrip('.')}"))
    if not matches:
        matches = sorted(directory.glob(f"{filename}*.{ext.lstrip('.')}"))
    return matches[-1] if matches else None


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
            backend = self.cfg.get("image_backend") or "zimage"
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
        # Prefer diffusion_patch; fall back to legacy workflow_patch keys.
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
        # Legacy aliases.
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
        """Back-compat: Part-1 / clip path."""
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

    def find_output_conditioning(self, filename: str) -> Path | None:
        return _latest_in_dir(self.output_dir / "conditionings", filename, "conditioning")

    def find_output_latent(self, filename: str) -> Path | None:
        found = _latest_in_dir(self.output_dir / "latents", filename, "latent")
        if found:
            return found
        return _latest_in_dir(self.output_dir, filename, "latent")

    def find_output_image(self, prefix: str) -> Path | None:
        matches = sorted(self.output_dir.glob(f"{prefix}_*.png"))
        if not matches:
            matches = sorted(self.output_dir.glob(f"{prefix}*.png"))
        return matches[-1] if matches else None

    def _rel_output_path(self, path: Path) -> str:
        """Path relative to Comfy output_dir for Load* ``path`` overrides."""
        try:
            return path.resolve().relative_to(self.output_dir.resolve()).as_posix()
        except ValueError:
            return str(path.resolve())

    def build_clip_workflow(
        self,
        jobs: list[ImageJob],
        *,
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
                _conditioning_prefix(job.filename),
            )
            wf[ids["save_conditioning"]]["inputs"]["conditioning"] = [
                ids["prompt"],
                0,
            ]

        return wf

    def build_diffusion_workflow(
        self,
        jobs: list[ImageJob],
        *,
        conditioning_paths: dict[str, str] | None = None,
        template: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Diffusion phase: LoadConditioning → KSampler → SaveLatent (no CLIP/VAE)."""
        if not jobs:
            raise ValueError("build_diffusion_workflow requires at least one ImageJob")

        template = template if template is not None else self._load_workflow(
            self._phase_workflow_path("diffusion")
        )
        patch = self._diffusion_patch_spec()
        branch_src = {
            key: patch[key][0] for key in _DIFFUSION_BRANCH_KEYS if key in patch
        }
        for key in _DIFFUSION_BRANCH_KEYS:
            if key not in branch_src:
                raise RuntimeError(f"diffusion_patch missing {key!r}.")

        paths = conditioning_paths or {}
        wf: dict[str, Any] = {}
        for nid in _SHARED_DIFFUSION_IDS:
            if nid in template:
                wf[nid] = copy.deepcopy(template[nid])

        first = jobs[0]
        if "167" in wf:
            if first.width:
                wf["167"]["inputs"]["width"] = int(first.width)
            if first.height:
                wf["167"]["inputs"]["height"] = int(first.height)

        for i, job in enumerate(jobs):
            ids = self._clone_branch_nodes(
                wf, template, branch_src, _DIFFUSION_BRANCH_KEYS, i
            )

            cond_path = paths.get(job.filename)
            if not cond_path:
                found = self.find_output_conditioning(job.filename)
                if found is None:
                    raise FileNotFoundError(
                        f"No conditioning for {job.filename!r} "
                        f"(expected under {self.output_dir / 'conditionings'})"
                    )
                cond_path = self._rel_output_path(found)

            load = wf[ids["load_conditioning"]]
            load.setdefault("inputs", {})
            load["inputs"]["path"] = cond_path
            # Dropdown still required by node schema; path override wins at runtime.
            load["inputs"].setdefault("conditioning_file", Path(cond_path).name)

            wf[ids["zero_out"]]["inputs"]["conditioning"] = [
                ids["load_conditioning"],
                0,
            ]

            seed_val = (
                clamp_comfy_seed(job.seed)
                if job.seed is not None
                else int(template[branch_src["seed"]]["inputs"].get("seed", 0))
            )
            self._set_input(wf, ids["seed"], "seed", seed_val)

            samp = wf[ids["sampler"]]["inputs"]
            samp["seed"] = [ids["seed"], 0]
            samp["model"] = ["2", 0]
            samp["positive"] = [ids["load_conditioning"], 0]
            samp["negative"] = [ids["zero_out"], 0]
            samp["latent_image"] = ["167", 0]

            self._set_input(
                wf, ids["save_latent"], "filename_prefix", _latent_prefix(job.filename)
            )
            wf[ids["save_latent"]]["inputs"]["samples"] = [ids["sampler"], 0]

        return wf

    def build_vae_workflow(
        self,
        jobs: list[ImageJob],
        *,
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

        paths = latent_paths or {}
        wf: dict[str, Any] = {}
        if "127" in template:
            wf["127"] = copy.deepcopy(template["127"])

        for i, job in enumerate(jobs):
            ids = self._clone_branch_nodes(
                wf, template, branch_src, _VAE_BRANCH_KEYS, i
            )

            lat_path = paths.get(job.filename)
            if not lat_path:
                found = self.find_output_latent(job.filename)
                if found is None:
                    raise FileNotFoundError(
                        f"No latent for {job.filename!r} "
                        f"(expected under {self.output_dir / 'latents'})"
                    )
                lat_path = self._rel_output_path(found)

            load = wf[ids["load_latent"]]
            load.setdefault("inputs", {})
            load["inputs"]["path"] = lat_path
            load["inputs"].setdefault("latent_file", Path(lat_path).name)

            wf[ids["decode"]]["inputs"]["samples"] = [ids["load_latent"], 0]
            wf[ids["decode"]]["inputs"]["vae"] = ["127", 0]
            self._set_input(wf, ids["save"], "filename_prefix", job.filename)
            wf[ids["save"]]["inputs"]["images"] = [ids["decode"], 0]

        return wf

    # --- Back-compat aliases used by older tests / callers ---

    def build_latent_workflow(
        self,
        jobs: list[ImageJob],
        *,
        template: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.build_clip_workflow(jobs, template=template)

    def build_txt2img_workflow(
        self,
        jobs: list[ImageJob],
        *,
        template: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.build_clip_workflow(jobs, template=template)

    def build_decode_workflow(
        self,
        jobs: list[ImageJob],
        *,
        latent_names: dict[str, str] | None = None,
        template: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        paths = None
        if latent_names:
            paths = {k: v for k, v in latent_names.items()}
        return self.build_vae_workflow(jobs, latent_paths=paths, template=template)

    def _patch(self, workflow: dict, job: ImageJob) -> dict[str, Any]:
        return self.build_clip_workflow([job], template=workflow)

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

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/system_stats")
                return resp.status_code == 200
        except Exception:
            return False

    def _run_phases(
        self,
        *,
        need_clip: list[ImageJob],
        need_diffusion: list[ImageJob],
        need_vae: list[ImageJob],
    ) -> float:
        """Queue CLIP → diffusion → VAE for the given job subsets. Returns elapsed."""
        elapsed = 0.0

        if need_clip:
            print(
                f"  Phase CLIP ({len(need_clip)}): "
                + ", ".join(j.filename for j in need_clip),
                flush=True,
            )
            wf = self.build_clip_workflow(need_clip)
            t0 = time.time()
            prompt_id = self.queue_prompt(wf)
            self.wait_for_prompt(prompt_id)
            elapsed += time.time() - t0

        if need_diffusion:
            cond_paths: dict[str, str] = {}
            for job in need_diffusion:
                found = self.find_output_conditioning(job.filename)
                if found is None:
                    raise FileNotFoundError(
                        f"No conditioning for {job.filename!r} before diffusion"
                    )
                cond_paths[job.filename] = self._rel_output_path(found)
            print(
                f"  Phase diffusion ({len(need_diffusion)}): "
                + ", ".join(j.filename for j in need_diffusion),
                flush=True,
            )
            wf = self.build_diffusion_workflow(
                need_diffusion, conditioning_paths=cond_paths
            )
            t0 = time.time()
            prompt_id = self.queue_prompt(wf)
            self.wait_for_prompt(prompt_id)
            elapsed += time.time() - t0

        if need_vae:
            lat_paths: dict[str, str] = {}
            for job in need_vae:
                found = self.find_output_latent(job.filename)
                if found is None:
                    raise FileNotFoundError(
                        f"No latent for {job.filename!r} before VAE"
                    )
                lat_paths[job.filename] = self._rel_output_path(found)
            print(
                f"  Phase VAE ({len(need_vae)}): "
                + ", ".join(j.filename for j in need_vae),
                flush=True,
            )
            wf = self.build_vae_workflow(need_vae, latent_paths=lat_paths)
            t0 = time.time()
            prompt_id = self.queue_prompt(wf)
            self.wait_for_prompt(prompt_id)
            elapsed += time.time() - t0

        return elapsed

    def generate_image(
        self,
        job: ImageJob,
        dest: Path,
        force: bool = False,
        project_dir: Path | None = None,
    ) -> tuple[Path, float]:
        """Render one still through CLIP → diffusion → VAE."""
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

        need_clip = (
            [job]
            if force or self.find_output_conditioning(job.filename) is None
            else []
        )
        need_diffusion = (
            [job] if force or self.find_output_latent(job.filename) is None else []
        )
        need_vae = [job]

        start = time.time()
        try:
            self._run_phases(
                need_clip=need_clip,
                need_diffusion=need_diffusion,
                need_vae=need_vae,
            )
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
        """Three-phase generation for all jobs: CLIP → diffusion → VAE.

        Each phase is a single ComfyUI prompt covering every job that still
        needs that phase. Intermediate outputs on disk enable resume after a
        crash (conditioning / latent / PNG).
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

        need_clip = [
            job
            for job in pending
            if force or self.find_output_conditioning(job.filename) is None
        ]
        need_diffusion = [
            job
            for job in pending
            if force or self.find_output_latent(job.filename) is None
        ]
        need_vae = list(pending)

        print(
            f"ComfyUI backend={self.backend} "
            f"CLIP={self._phase_workflow_path('clip').name} "
            f"diffusion={self._phase_workflow_path('diffusion').name} "
            f"VAE={self._phase_workflow_path('vae').name} "
            f"({len(pending)} to render / {total} total; "
            f"clip={len(need_clip)} diffusion={len(need_diffusion)} "
            f"vae={len(need_vae)})",
            flush=True,
        )

        if not pending:
            return [paths_by_name[job.filename] for job in jobs]

        for job in pending:
            print(f"  {job.filename} (seed={job.seed})", flush=True)

        try:
            elapsed = self._run_phases(
                need_clip=need_clip,
                need_diffusion=need_diffusion,
                need_vae=need_vae,
            )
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
                                "clip": job in need_clip,
                                "diffusion": job in need_diffusion,
                            },
                        )
                    )
            print(
                f"  done ({len(pending)} images in {elapsed:.1f}s)",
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
