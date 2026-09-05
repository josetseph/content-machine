"""MiniMax H3 reference-to-video via ComfyUI, batched across clips.

Phase-split so each heavy model loads once per phase rather than once per
clip. Two phases and a release between them:

    encode  Qwen3-VL + ClipProj + both VAEs   → conditioning (prompt AND plates)
    free    release the pinned encoder
    render  DiT + turbo LoRA + both VAEs      → mp4 (picture and foley together)

**Why two phases and not three.** The obvious extra split puts sampling and
decoding in separate phases. It cannot work here: what comes out of
``SamplerCustomAdvanced`` is a joint audio-video latent, and that is a nested
tensor — ``SaveLatentAtomic`` writes ``samples`` and nothing else, so the audio
half would be silently dropped and every clip would come back mute. The decode
is folded into the render phase instead, which costs nothing: both VAEs are
small next to the DiT and are already resident there.

**Why the free phase exists.** ``ClipProjLoader`` runs with ``mode: resident``
so the encoder is not reloaded for every clip in the batch. That pin has to be
released before the render phase or the DiT loads alongside 8 GB of encoder on a
machine that has no room for both.

**Where the references come in.** Each clip's conditioning is built from its
shot document plus the character plates that document names. ``<Picture 1>`` in
the prompt is ``ref_images.ref_image_0`` on the node — one fact expressed twice,
which is why :func:`prompt_builder.build_ref_prompt` returns the text and the
ordered plate list together and this module never re-derives one from the other.

Two things about that node input, both learned expensively. It is a
``COMFY_AUTOGROW_V3`` field, so it is addressed by dotted path
(``ref_images.ref_image_0``); the nested-dictionary form is accepted and then
*silently ignored*, dropping the reference with no error anywhere. And the count
is per clip, so the branch cannot be cloned by node id alone the way every other
phase in this codebase is — the LoadImage nodes are built per reference.
"""

from __future__ import annotations

import subprocess

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from content_machine import paths
from content_machine.comfy_client import (
    ComfyClient,
    _load_path_for_node,
    clamp_comfy_seed,
    project_slug,
)
from content_machine.config import load_config, resolve_path
from content_machine.models import MotionBeat, MotionPlan
from content_machine.phase_batch import (
    PhaseArtifacts,
    clone_branch,
    phase_timeout,
    shared_nodes,
    store_artifact,
    stored_is_current,
)
from content_machine.progress import current_reporter
from content_machine.project_log import log_event

# Per-clip nodes; loaders stay shared (that IS the batching). The LoadImage
# nodes are absent from both sets on purpose — there is one per reference, not
# one per clip, so they are constructed rather than cloned.
_ENCODE_BRANCH = {"7", "211"}
_ENCODE_SHARED = {"1", "4", "5"}
_RENDER_BRANCH = {"209", "6", "7", "10", "11", "12", "13", "14", "15"}
_RENDER_SHARED = {"34", "35", "3", "8", "9", "4", "5"}

# Measured at 1024x576: 86.8 min per 3.04 s clip. Budgets are deliberately loose
# — a timeout mid-phase throws away finished work that costs hours to redo.
_ENCODE_MINUTES_PER_CLIP = 5.0
_RENDER_MINUTES_PER_CLIP = 120.0

# MiniMax accepts only lengths where n % 17 == 5.
_FRAME_MODULUS = 17
_FRAME_REMAINDER = 5


def motion_dir(project_dir: Path) -> Path:
    """Generated clips for the active profile.

    Scoped because clips are the expensive artifact — re-rendering a profile's
    worth of them is hours — and because the signature includes the render size,
    so an unscoped layout would overwrite one profile's clips with the other's.
    """
    return paths.clips_dir(project_dir)


def clip_path(project_dir: Path, scene_id: int) -> Path:
    return paths.clip(project_dir, scene_id)


def clip_meta_path(project_dir: Path, scene_id: int) -> Path:
    return paths.clip_meta(project_dir, scene_id)


def motion_scratch_dir(project_dir: Path) -> Path:
    """Project-side store for this profile's conditionings and latents.

    Mirrors ``comfy_client``'s ``{project}/comfy/`` intermediates, for a reason
    that matters far more here: sampling is seven of the nine hours a run takes,
    so a failure in the decode phase must not throw it away. Each artifact is
    stamped with the signature it was made from, so a re-run reuses only what is
    still valid and re-derives the rest.
    """
    return paths.motion_cache_dir(project_dir)


def _clip_is_current(project_dir: Path, beat: MotionBeat, signature: str) -> bool:
    out = clip_path(project_dir, beat.scene_id)
    meta = clip_meta_path(project_dir, beat.scene_id)
    if not out.exists() or out.stat().st_size == 0 or not meta.exists():
        return False
    return meta.read_text().strip() == signature


def preview_beats(plan: MotionPlan, count: int) -> list[MotionBeat]:
    """A spread sample of beats, for looking before committing to a night.

    Spread rather than the first N: consecutive beats share a location and cast,
    so they would answer the same question three times. The point is to see the
    style, a crowd and a different set of characters.
    """
    beats = plan.beats
    n = max(1, min(int(count), len(beats)))
    if n == len(beats):
        return list(beats)
    step = (len(beats) - 1) / (n - 1) if n > 1 else 0
    picked = sorted({int(round(i * step)) for i in range(n)})
    return [beats[i] for i in picked]


def ref_cfg() -> dict[str, Any]:
    return (load_config().get("video") or {}).get("motion") or {}


def ref_frame_count(
    seconds: float,
    *,
    fps: int,
    min_seconds: float | None,
    max_seconds: float | None,
) -> int:
    """Frames for one MiniMax clip covering ``seconds`` of timeline.

    MiniMax accepts only lengths where ``n % 17 == 5`` (73f/3.04s, 90f/3.75s,
    107f/4.46s at 24 fps). Anything off that grid is rejected at sample time.

    Rounded UP: the leftover is trimmed invisibly at the cut, where padding a
    short clip would freeze a frame on screen.

    ``max_seconds`` is a hardware ceiling and ``None`` removes it. There is no
    efficiency penalty for going long: cost tracks total frames, so one 10 s clip
    costs about what two 5 s clips cost. Longer is in fact better — every cut is
    a chance for the cast to drift, and the model is documented up to 15 s.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    lo = 0.0 if min_seconds is None else float(min_seconds)
    hi = None if max_seconds is None else float(max_seconds)
    if hi is not None and lo > hi:
        raise ValueError(f"min_seconds {lo} exceeds max_seconds {hi}")

    def _up(sec: float) -> int:
        want = max(_FRAME_REMAINDER, int(-(-(sec * fps) // 1)))
        return want + (_FRAME_REMAINDER - want) % _FRAME_MODULUS

    def _down(sec: float) -> int:
        n = _up(sec)
        return n - _FRAME_MODULUS if n / fps > sec and n > _FRAME_REMAINDER else n

    want = max(float(seconds), lo) if hi is None else min(max(float(seconds), lo), hi)
    frames = max(_FRAME_REMAINDER, _up(want))
    return frames if hi is None else min(_down(hi), frames)


def ref_clip_signature(
    beat: MotionBeat,
    plates: list[Path],
    *,
    width: int,
    height: int,
    prompt: str,
    steps: int,
    voices: list[Path] | None = None,
) -> str:
    """Everything that would change the clip. A mismatch forces a re-render.

    Plates are signed by name and size: a re-generated plate is a different
    character, and every clip that references it is stale.
    """
    payload = {
        "prompt": prompt,
        "frames": beat.frames,
        "seed": beat.seed,
        "size": f"{width}x{height}",
        "steps": int(steps),
        "plates": [
            f"{p.name}:{p.stat().st_size}" if p.exists() else f"{p.name}:missing"
            for p in plates
        ],
        # Re-cut narration is a different performance, and the mouth was matched
        # to the old one.
        "voices": [
            f"{v.name}:{v.stat().st_size}" if v.exists() else f"{v.name}:missing"
            for v in (voices or [])
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()[:32]


def _workflow(name: str) -> dict[str, Any]:
    raw = ref_cfg().get(f"{name}_workflow") or f"comfy-ui/mmh3_{name}.json"
    path = resolve_path(str(raw))
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing MiniMax {name} workflow: {path}")
    return json.loads(Path(path).read_text())


def _ref_resolution(profile: Any) -> tuple[int, int]:
    """Render size for this profile, validated against MiniMax's latent grid.

    Below the finished timeline and scaled at assembly, because rendering at
    1080p costs far more than upscaling to it. Must sit on MiniMax's 32-pixel
    latent grid: 1280x720 is the near-miss to watch for, since 720/32 is 22.5
    and the model rejects it at sample time.
    """
    raw = getattr(profile, "ref_resolution", None) or ref_cfg().get("resolution")
    if not raw:
        raise RuntimeError(
            f"Profile {profile.name!r} has no ref_resolution and "
            "video.motion.minimax.resolution is unset."
        )
    try:
        w, h = (int(part) for part in str(raw).lower().split("x", 1))
    except ValueError as exc:
        raise RuntimeError(f"ref_resolution must look like 1024x576, got {raw!r}") from exc
    for label, value in (("width", w), ("height", h)):
        if value % 32:
            raise RuntimeError(
                f"MiniMax {label} {value} is not a multiple of 32 "
                f"(profile {profile.name}). It will be rejected at sample time."
            )
    return w, h


def _stage_inputs(
    client: ComfyClient, slug: str, files: list[Path], kind: str
) -> str:
    """Copy references where ComfyUI's loaders can see them; return the subfolder.

    Both LoadImage and LoadAudio resolve a name under the input directory rather
    than a path, so plates and voice tracks are copied there. Plates are staged
    once per run — the same handful is referenced by every beat.
    """
    from content_machine.remote import active_pod, push

    pod = active_pod()
    subfolder = f"cm/{slug}/{kind}"
    if pod is not None:
        # ComfyUI is on the pod, so its input directory is too. The tunnel
        # carries the API, not the filesystem — staging locally puts the plates
        # on the wrong machine and every LoadImage fails validation.
        for src in files:
            push(pod, src, f"{subfolder}/{src.name}")
        current_reporter().log(f"  uploaded {len(files)} reference(s) to the pod")
        return subfolder

    root = Path(client.input_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"ComfyUI input directory {root} does not exist. Point "
            "comfyui.input_dir at the --input-directory ComfyUI was started with "
            "— every plate and voice track is read from there."
        )
    dest_dir = root / subfolder
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        dest = dest_dir / src.name
        if (
            dest.exists()
            and dest.stat().st_size == src.stat().st_size
            and dest.stat().st_mtime_ns >= src.stat().st_mtime_ns
        ):
            continue
        shutil.copy2(src, dest)
    return subfolder


def _load_audio_node(name: str) -> dict[str, Any]:
    """LoadAudio resolves a name under ComfyUI's input directory, exactly as
    LoadImage does — its ``audio`` input is a COMBO over that directory, not a
    path — so voice tracks are staged there like plates."""
    return {
        "inputs": {"audio": name},
        "class_type": "LoadAudio",
        "_meta": {"title": "Recorded line (lip sync)"},
    }


def _load_image_node(image: str) -> dict[str, Any]:
    return {
        "inputs": {"image": image},
        "class_type": "LoadImage",
        "_meta": {"title": "Character reference"},
    }


def _encoder_node() -> dict[str, Any]:
    """The text encoder, which is a different node class on each target.

    Locally this is ``ClipProjLoader``: Qwen3-VL 32B is 64 GB and does not fit
    in 24 GB, so a 4B model runs and a fitted linear projection maps its output
    into the 32B conditioning space — measured at cos 0.82 against the real
    thing, which is good and is not the same. With room for the real encoder
    there is no projection and no approximation, so the node changes with it.
    """
    cfg = ref_cfg()
    name = str(cfg.get("text_encoder") or "qwen3vl_4b_bf16.safetensors")
    projection = cfg.get("clip_projection")
    if projection:
        return {
            "inputs": {
                "clip_name": name,
                "type": "auto",
                "projection": projection,
                # Resident so the encoder is not reloaded per clip in the batch;
                # released by the free phase before the DiT loads.
                "device": "cpu",
                "mode": "resident",
            },
            "class_type": "ClipProjLoader",
            "_meta": {"title": "Encoder + projection (shared)"},
        }
    return {
        "inputs": {"clip_name": name, "type": "minimax", "device": "default"},
        "class_type": "CLIPLoader",
        "_meta": {"title": "MiniMax H3 text encoder (shared)"},
    }


def _model_nodes() -> dict[str, dict[str, Any]]:
    """DiT loader plus the optional turbo LoRA, wired to feed the sigma shift.

    The LoRA is a speed-for-quality trade that only makes sense beside a low
    step count; at fifty steps it is pure loss, so when it is unset the node is
    absent rather than loaded at strength zero — and the sigma shift takes its
    model straight from the loader.
    """
    cfg = ref_cfg()
    unet = str(cfg.get("unet") or "minimax_h3_ref2va_pruned-Q5_0.gguf")
    loader = str(cfg.get("unet_loader") or "UnetLoaderGGUF")
    override = os.environ.get("CM_UNET")
    if override:
        # Set once the pod is up, from what it actually downloaded. The card is
        # chosen from a prioritised list because the good ones are scarce, so
        # the tier is not known until we have one — and assuming it is how a run
        # loads a 66 GB model onto a 48 GB card.
        unet = override
        loader = os.environ.get("CM_UNET_LOADER") or loader
    inputs: dict[str, Any] = {"unet_name": unet}
    if loader == "UNETLoader":
        inputs["weight_dtype"] = str(cfg.get("weight_dtype") or "default")
    nodes: dict[str, dict[str, Any]] = {
        "34": {"inputs": inputs, "class_type": loader, "_meta": {"title": "DiT (shared)"}}
    }
    lora = cfg.get("turbo_lora")
    if lora:
        nodes["35"] = {
            "inputs": {"lora_name": lora, "strength_model": 1, "model": ["34", 0]},
            "class_type": "LoraLoaderModelOnly",
            "_meta": {"title": "Turbo LoRA (shared)"},
        }
    return nodes


def _model_source() -> list[Any]:
    """Whatever the sigma shift should read its model from."""
    return ["35", 0] if ref_cfg().get("turbo_lora") else ["34", 0]


def _encode_batch(
    wf: dict[str, Any],
    beats: list[MotionBeat],
    shots: dict[int, Any],
    *,
    slug: str,
    subfolder: str,
    voice_dir: str = "",
    width: int,
    height: int,
) -> dict[str, Any]:
    """One encode graph covering every pending clip.

    The only place in this codebase where a branch is not fully described by a
    set of node ids: the LoadImage nodes are per *reference*, and a clip may
    stage one figure or four.
    """
    batch = shared_nodes(wf, _ENCODE_SHARED, "encode")
    batch["1"] = _encoder_node()
    for i, beat in enumerate(beats):
        shot = shots[beat.scene_id]
        b = clone_branch(wf, _ENCODE_BRANCH, i)
        node = b[f"7_{i}"]
        # The template ships one reference wired to the un-cloned LoadImage.
        # Every ref_images.* key has to go before this clip's own are added, or
        # that dangling link survives into the batch and the prompt fails to
        # queue — or worse, resolves to whatever the template pointed at.
        for key in [k for k in node["inputs"] if k.startswith("ref_images.")]:
            del node["inputs"][key]
        node["inputs"].update(
            prompt=shot.prompt,
            width=width,
            height=height,
            length=beat.frames,
        )
        for j, plate in enumerate(shot.plates):
            nid = f"2_{i}_{j}"
            batch[nid] = _load_image_node(f"{subfolder}/{Path(plate).name}")
            # Dotted path, NOT a nested dict. The nested form is accepted and
            # then silently ignored, which drops the reference with no error
            # anywhere and renders a clip that ignores its cast.
            node["inputs"][f"ref_images.ref_image_{j}"] = [nid, 0]
        for key in [k for k in node["inputs"] if k.startswith("ref_audios.")]:
            del node["inputs"][key]
        for j, track in enumerate(shot.audios):
            nid = f"audio_{i}_{j}"
            batch[nid] = _load_audio_node(f"{voice_dir}/{Path(track).name}")
            # <Audio 1> is ref_audio_0, the same off-by-one as the pictures.
            node["inputs"][f"ref_audios.ref_audio_{j}"] = [nid, 0]
        b[f"211_{i}"]["inputs"]["filename_prefix"] = (
            f"cm/{slug}/motion/refcond_{beat.scene_id:04d}"
        )
        batch.update(b)
    return batch


def _render_batch(
    wf: dict[str, Any],
    beats: list[MotionBeat],
    conds: dict[int, Path],
    *,
    slug: str,
    fps: int,
    width: int,
    height: int,
    steps: int,
    shift_video: int,
    shift_audio: int,
) -> dict[str, Any]:
    """One render graph covering every pending clip; DiT and LoRA load once."""
    batch = shared_nodes(wf, _RENDER_SHARED, "render")
    batch.pop("35", None)
    batch.update(_model_nodes())
    batch["3"]["inputs"]["model"] = _model_source()
    batch["9"]["inputs"]["steps"] = int(steps)
    batch["3"]["inputs"].update(shift_video=int(shift_video), shift_audio=int(shift_audio))
    for i, beat in enumerate(beats):
        b = clone_branch(wf, _RENDER_BRANCH, i)
        b[f"209_{i}"]["inputs"]["path"] = _load_path_for_node(conds[beat.scene_id])
        b[f"6_{i}"]["inputs"].update(width=width, height=height, length=beat.frames)
        b[f"10_{i}"]["inputs"]["noise_seed"] = clamp_comfy_seed(beat.seed)
        b[f"14_{i}"]["inputs"]["fps"] = float(fps)
        b[f"15_{i}"]["inputs"]["filename_prefix"] = (
            f"cm/{slug}/motion/clip_{beat.scene_id:04d}"
        )
        batch.update(b)
    return batch


def _shot_for(
    beat: MotionBeat,
    project_dir: Path,
    plates: dict[str, Path],
    voice: "list[Any] | None" = None,
    locations: "dict[str, Path] | None" = None,
):
    """The shot document and its ordered plate list, built together.

    Never split these apart. The numbering in the prompt and the order of the
    ``ref_image_N`` inputs are the same fact, and a drift between them binds the
    action to the wrong character with nothing raised anywhere.
    """
    from content_machine.characters import load_character_prompt_map
    from content_machine.project_style import load_project_style
    from content_machine.prompt_builder import build_ref_prompt

    return build_ref_prompt(
        beat,
        style=load_project_style(project_dir),
        characters=load_character_prompt_map(project_dir),
        plates=plates,
        voice=voice,
        locations=locations,
    )


def _resolve_conditionings(
    client: ComfyClient,
    beats: list[MotionBeat],
    slug: str,
    scratch: Path,
    project_dir: Path,
    *,
    shots: dict[int, Any],
    signatures: dict[int, str],
    width: int,
    height: int,
) -> dict[int, Path]:
    """One conditioning per clip, encoded only if stale.

    There is no negative to encode: MiniMaxH3ReferenceToVideo takes no negative
    input at all, because the model is distilled and runs at CFG 1.0.
    """
    store = motion_scratch_dir(project_dir)
    resolved: dict[int, Path] = {}
    todo: list[MotionBeat] = []
    for beat in beats:
        dest = store / f"refcond_{beat.scene_id:04d}.conditioning"
        if stored_is_current(dest, signatures[beat.scene_id]):
            resolved[beat.scene_id] = dest
        else:
            todo.append(beat)

    reporter = current_reporter()
    if resolved:
        reporter.log(
            f"  encode: reusing {len(resolved)}/{len(beats)} conditioning(s) from disk."
        )
    if not todo:
        return resolved

    staged = sorted({p for b in todo for p in shots[b.scene_id].plates})
    subfolder = _stage_inputs(client, slug, staged, "plates") if staged else ""
    voices = sorted({a for b in todo for a in shots[b.scene_id].audios})
    voice_dir = _stage_inputs(client, slug, voices, "voice") if voices else ""

    wf = _workflow("text")
    batch = _encode_batch(
        wf, todo, shots, slug=slug, subfolder=subfolder, voice_dir=voice_dir,
        width=width, height=height,
    )

    stems = [f"refcond_{b.scene_id:04d}" for b in todo]
    watch = PhaseArtifacts(scratch, stems)
    with reporter.task("motion: encode (Qwen3-VL + plates)", total=len(stems)):
        client._execute_prompt(
            batch,
            label="motion-encode",
            ready_count=watch.ready,
            timeout=phase_timeout(len(stems), _ENCODE_MINUTES_PER_CLIP),
        )

    from content_machine.remote import active_pod, newest_remote

    pod = active_pod()
    for beat in todo:
        stem = f"refcond_{beat.scene_id:04d}"
        if pod is not None:
            # Written on the pod and read on the pod, so it never needs to make
            # the round trip. Only the finished clips come home.
            found = newest_remote(pod, str(scratch), stem)
            if found is None:
                raise RuntimeError(
                    f"No conditioning for scene {beat.scene_id} on the pod."
                )
            resolved[beat.scene_id] = Path(found)
        else:
            resolved[beat.scene_id] = store_artifact(
                watch.require(stem, "conditioning"),
                store / f"{stem}.conditioning",
                signatures[beat.scene_id],
            )
    return resolved


def _phase_free(client: ComfyClient) -> None:
    """Release the encoder pinned by ``mode: resident`` in the encode phase.

    Without this the DiT loads alongside 8 GB of resident encoder, on a machine
    that has room for one of them.
    """
    if not ref_cfg().get("clip_projection"):
        # ClipProjFree releases an encoder that ClipProj pinned. With the real
        # 32B encoder there is no projection and nothing pinned, and the node is
        # not even installed — so calling it only produces a 400 to apologise for.
        return
    try:
        client._execute_prompt(
            _workflow("free"), label="motion-free", timeout=600.0
        )
    except Exception as exc:  # noqa: BLE001 - never fail a run over a hint
        current_reporter().log(f"  (could not free the pinned encoder: {exc})")


def _phase_render(
    client: ComfyClient,
    beats: list[MotionBeat],
    slug: str,
    scratch: Path,
    conds: dict[int, Path],
    project_dir: Path,
    fps: int,
    signatures: dict[int, str],
    *,
    width: int,
    height: int,
) -> None:
    """Sample and decode in one phase — the joint AV latent cannot leave it."""
    cfg = ref_cfg()
    batch = _render_batch(
        _workflow("render"), beats, conds,
        slug=slug, fps=fps, width=width, height=height,
        steps=int(cfg.get("steps", 4)),
        shift_video=int(cfg.get("sigma_shift_video", 12)),
        shift_audio=int(cfg.get("sigma_shift_audio", 6)),
    )

    from content_machine.remote import active_pod

    reporter = current_reporter()
    stems = [f"clip_{b.scene_id:04d}" for b in beats]
    watch = PhaseArtifacts(scratch, stems)
    ready = watch.ready
    if active_pod() is not None:
        # Progress and collection are the same act on a pod run. Harvesting only
        # after the batch means a pod that dies at clip nine loses all nine —
        # they exist, on a machine that is about to be deleted. Pulling each one
        # as it appears makes every finished clip survive whatever happens next,
        # which is the whole point of stamping them individually.
        def ready() -> tuple[int, int, str | None]:
            pod = active_pod()
            if pod is None:
                return 0, len(beats), None
            latest: str | None = None
            for beat in beats:
                dest = clip_path(project_dir, beat.scene_id)
                if dest.exists() and dest.stat().st_size:
                    continue
                if _collect_clip(pod, watch, beat, project_dir, signatures, reporter):
                    latest = f"clip_{beat.scene_id:04d}"
            done = sum(
                1 for b in beats
                if clip_path(project_dir, b.scene_id).exists()
                and clip_path(project_dir, b.scene_id).stat().st_size
            )
            return done, len(beats), latest

    with reporter.task("motion: render (MiniMax H3)", total=len(beats)):
        client._execute_prompt(
            batch,
            label="motion-render",
            ready_count=ready,
            timeout=phase_timeout(len(beats), _RENDER_MINUTES_PER_CLIP),
        )

    missing = _harvest(beats, watch, project_dir, signatures, reporter)
    if missing:
        # One clip that did not land must not cost the others a re-render, and
        # must not cost itself one either if the failure was transient. Retry
        # just those, once, in their own batch.
        reporter.log(
            f"  {len(missing)} clip(s) did not land (scenes "
            f"{', '.join(str(b.scene_id) for b in missing)}) — retrying once."
        )
        retry = _render_batch(
            _workflow("render"), missing, conds,
            slug=slug, fps=fps, width=width, height=height,
            steps=int(cfg.get("steps", 4)),
            shift_video=int(cfg.get("sigma_shift_video", 12)),
            shift_audio=int(cfg.get("sigma_shift_audio", 6)),
        )
        watch2 = PhaseArtifacts(scratch, [f"clip_{b.scene_id:04d}" for b in missing])
        with reporter.task("motion: render (retry)", total=len(missing)):
            client._execute_prompt(
                batch=retry,
                label="motion-render-retry",
                ready_count=watch2.ready,
                timeout=phase_timeout(len(missing), _RENDER_MINUTES_PER_CLIP),
            )
        missing = _harvest(missing, watch2, project_dir, signatures, reporter)

    if missing:
        raise RuntimeError(
            f"{len(missing)} clip(s) did not render after a retry (scenes "
            f"{', '.join(str(b.scene_id) for b in missing)}). Every other clip is "
            "stored and stamped, so re-running generate-clips picks up only these."
        )


def _clip_is_complete(path: Path, beat: MotionBeat) -> bool:
    """Is this file a playable clip of about the length the beat asked for?

    Probed rather than sized: a truncated mp4 can be any size, and the only
    reliable question is whether a decoder will open it and agree about how long
    it is. Tolerance is deliberately loose — the frame grid rounds durations, so
    this is checking for a stub, not auditing the encoder.
    """
    from content_machine.audio_utils import find_ffprobe

    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        out = subprocess.run(
            [
                find_ffprobe(), "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=nw=1:nk=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (subprocess.SubprocessError, OSError, RuntimeError):
        return False
    if out.returncode != 0:
        return False
    try:
        seconds = float((out.stdout or "").strip())
    except ValueError:
        return False
    expected = float(beat.seconds)
    if seconds <= 0:
        return False
    return abs(seconds - expected) <= max(0.75, expected * 0.25)


def _collect_clip(
    pod: Any,
    watch: PhaseArtifacts,
    beat: MotionBeat,
    project_dir: Path,
    signatures: dict[int, str],
    reporter: Any,
) -> bool:
    """Bring one finished clip home and stamp it. False if it is not ready.

    Called while the batch is still running, so each clip is safe the moment it
    exists rather than at the end — a pod is deleted the instant anything goes
    wrong, and a clip left on it is ninety minutes of work that has to happen
    again.
    """
    from content_machine.remote import newest_remote, pull

    stem = f"clip_{beat.scene_id:04d}"
    try:
        found = newest_remote(pod, str(watch.directory), stem)
        if found is None:
            return False
        dest = clip_path(project_dir, beat.scene_id)
        if pull(pod, found, dest) is None:
            return False
        # A clip is "there" the instant ComfyUI creates the container, well
        # before it writes the moov atom that makes it playable. Collection used
        # to pull on existence alone and stamp the signature immediately, so two
        # 48-byte stubs were recorded as finished clips — logged at "0.0 MB",
        # marked current so a resume would skip them, and found only at
        # assembly, an hour after the pod that could have re-rendered them was
        # deleted. Unreadable means not ready: drop it and try again next poll.
        if not _clip_is_complete(dest, beat):
            dest.unlink(missing_ok=True)
            return False
    except Exception as exc:  # noqa: BLE001 - collection must not end a render
        reporter.log(f"    (could not collect scene {beat.scene_id} yet: {exc})")
        return False
    clip_meta_path(project_dir, beat.scene_id).write_text(signatures[beat.scene_id])
    reporter.log(
        f"    scene {beat.scene_id} → {dest.name} "
        f"({beat.seconds:.2f}s, {dest.stat().st_size / 2**20:.1f} MB)"
    )
    log_event(
        "motion_clip",
        message=f"scene {beat.scene_id} → {dest.name}",
        data={
            "scene_id": beat.scene_id,
            "frames": beat.frames,
            "seconds": beat.seconds,
            "dest": str(dest),
            "source": str(found),
        },
    )
    return True


def _harvest(
    beats: list[MotionBeat],
    watch: PhaseArtifacts,
    project_dir: Path,
    signatures: dict[int, str],
    reporter: Any,
) -> list[MotionBeat]:
    """Store every clip that landed; return the beats whose clip did not.

    Deliberately does not stop at the first gap. A clip that rendered but was
    not collected is a clip that renders again next time, and at roughly ninety
    minutes each that is the most expensive kind of bookkeeping mistake.
    """
    from content_machine.remote import active_pod, newest_remote, pull

    pod = active_pod()
    missing: list[MotionBeat] = []
    for beat in beats:
        stem = f"clip_{beat.scene_id:04d}"
        dest = clip_path(project_dir, beat.scene_id)
        # Bound on both branches. It was not, and the shared log line below read
        # it — so a finished clip downloaded, the logging raised, and the run
        # died holding eight more on a pod that was then torn down.
        src: Path | str
        if pod is not None:
            # Most will already be here: the progress callback collects each one
            # as it appears. This catches whatever landed after the last poll.
            if dest.exists() and dest.stat().st_size:
                continue
            found = newest_remote(pod, str(watch.directory), stem)
            if found is None or pull(pod, found, dest) is None:
                missing.append(beat)
                continue
            src = found
        else:
            src = watch.find(stem)
            if src is None:
                missing.append(beat)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        # Stamped as each clip lands, not at the end: a render that dies at clip
        # 17 must leave the first sixteen resumable.
        clip_meta_path(project_dir, beat.scene_id).write_text(signatures[beat.scene_id])
        reporter.log(
            f"    scene {beat.scene_id} → {dest.name} "
            f"({beat.seconds:.2f}s, {dest.stat().st_size / 2**20:.1f} MB)"
        )
        log_event(
            "motion_clip",
            message=f"scene {beat.scene_id} → {dest.name}",
            data={
                "scene_id": beat.scene_id,
                "frames": beat.frames,
                "seconds": beat.seconds,
                "dest": str(dest),
                "source": str(src),
            },
        )
    return missing


def generate_ref_clips(
    project_dir: Path,
    plan: MotionPlan | None = None,
    force: bool = False,
    preview: bool = False,
) -> list[Path]:
    """Render every beat to ``{project}/motion/<profile>/clip_NNNN.mp4``."""
    from content_machine.motion_planner import load_motion_plan
    from content_machine.plates import load_plate_map, missing_plates
    from content_machine.profiles import active_profile

    # Resolved up front: ComfyUI runs from its own working directory, so a
    # relative project path would reach it as one it cannot find.
    project_dir = Path(project_dir).resolve()
    plan = plan or load_motion_plan(project_dir)
    if not plan.beats:
        raise RuntimeError("Motion plan has no beats. Run plan-motion first.")

    profile = active_profile()
    reporter = current_reporter()
    width, height = _ref_resolution(profile)

    if preview:
        sample = preview_beats(plan, int(ref_cfg().get("preview_beats", 3)))
        reporter.log(
            f"  Preview: {len(sample)} of {len(plan.beats)} beats "
            f"(scenes {', '.join(str(b.scene_id) for b in sample)}) — "
            "look at these before committing to the full run."
        )
        plan = plan.model_copy(update={"beats": sample})

    # A beat with no blocking is only wrong when its scene has a cast. An
    # establishing frame planned with characters=[] has nobody to place, and
    # the planner already accepts that — this check is its twin in the render
    # path, and fixing only the planner left the run to die here instead.
    cast_by_scene: dict[int, bool] = {}
    try:
        from content_machine.models import SceneManifest

        manifest = SceneManifest.model_validate_json(paths.scenes(project_dir).read_text())
        cast_by_scene = {int(s.id): bool(s.characters) for s in manifest.scenes}
    except Exception:  # noqa: BLE001 - no manifest: fall back to demanding blocking
        cast_by_scene = {}

    unblocked = [
        b.scene_id for b in plan.beats
        if not b.blocking and cast_by_scene.get(b.scene_id, True)
    ]
    if unblocked:
        raise RuntimeError(
            f"{len(unblocked)} beat(s) have no blocking (scenes "
            f"{', '.join(str(i) for i in unblocked[:5])}"
            f"{'…' if len(unblocked) > 5 else ''}). Reference-to-video has no "
            "start frame, so the prompt has to place the figures itself. "
            f"Re-plan: content-machine plan-motion {project_dir} --force"
        )

    plates = load_plate_map(project_dir)
    from content_machine.locations import load_location_map, missing_locations

    locations = load_location_map(project_dir)
    absent_places = missing_locations(project_dir)
    if absent_places:
        reporter.log(
            f"  {len(absent_places)} location(s) have no plate and will be "
            f"re-invented per shot: {', '.join(absent_places)}. "
            "Run generate-plates to hold them still."
        )
    # Same canonicalisation the prompt uses, or this warns about spellings
    # rather than about characters: one run listed eight "missing" plates for
    # three characters that all had one.
    from content_machine.characters import load_character_prompt_map
    from content_machine.prompt_builder import canonical_character

    _known = load_character_prompt_map(project_dir)
    staged = {
        canonical_character(f.character, _known)
        for b in plan.beats
        for f in b.blocking
        if f.character
    }
    absent = [n for n in missing_plates(project_dir, sorted(staged))]
    if absent:
        # Not fatal: an unplated figure falls back to its sheet, which is the
        # text-to-video behaviour. It is worth saying out loud, because losing a
        # plate is losing the one thing this pipeline exists to provide.
        reporter.log(
            f"  {len(absent)} staged character(s) have no plate and will fall back "
            f"to prose: {', '.join(absent)}. Run generate-plates to lock them."
        )

    voices: dict[int, list[Any]] = {}
    if bool(ref_cfg().get("lip_sync", True)):
        from content_machine.lipsync import prepare_lip_sync

        voices = prepare_lip_sync(project_dir, plan.beats)

    shots = {
        b.scene_id: _shot_for(
            b, project_dir, plates, voices.get(b.scene_id), locations
        )
        for b in plan.beats
    }
    steps = int(ref_cfg().get("steps", 4))
    signatures = {
        b.scene_id: ref_clip_signature(
            b,
            shots[b.scene_id].plates,
            width=width,
            height=height,
            prompt=shots[b.scene_id].prompt,
            steps=steps,
            voices=[c.track for c in voices.get(b.scene_id, [])],
        )
        for b in plan.beats
    }

    resume = bool(ref_cfg().get("resume", True)) and not force
    pending = [
        b
        for b in plan.beats
        if not (resume and _clip_is_current(project_dir, b, signatures[b.scene_id]))
    ]
    done = len(plan.beats) - len(pending)
    if done:
        reporter.log(f"  {done}/{len(plan.beats)} clips already rendered — resuming.")
    if not pending:
        return [clip_path(project_dir, b.scene_id) for b in plan.beats]

    bad = [b.scene_id for b in pending if b.frames % _FRAME_MODULUS != _FRAME_REMAINDER]
    if bad:
        raise RuntimeError(
            f"{len(bad)} beat(s) have a frame count MiniMax will reject (scenes "
            f"{', '.join(str(i) for i in bad[:5])}): it accepts only n % 17 == 5, "
            "so a plan built on another grid has to be redone. Re-plan: "
            f"content-machine plan-motion {project_dir} --force"
        )

    client = ComfyClient()
    if not client.health_check():
        raise RuntimeError(
            "ComfyUI is not reachable. Start ComfyUI before generate-clips."
        )

    motion_dir(project_dir).mkdir(parents=True, exist_ok=True)
    slug = project_slug(project_dir)
    from content_machine.remote import active_pod, comfy_root

    pod = active_pod()
    # Where ComfyUI writes, which is wherever ComfyUI is. config's output_dir is
    # this machine's; a pod has its own and nothing local can see it.
    scratch = (
        Path(f"{comfy_root()}/output/cm/{slug}/motion")
        if pod is not None
        else client.output_dir / "cm" / slug / "motion"
    )
    seconds = sum(b.seconds for b in pending)
    reporter.log(
        f"  {len(pending)} clips, {seconds:.0f}s of video @ {width}x{height} "
        f"(profile {profile.name}, engine minimax, {steps} steps); "
        f"roughly {len(pending) * _RENDER_MINUTES_PER_CLIP / 60:.1f} h"
    )

    conds = _resolve_conditionings(
        client, pending, slug, scratch, project_dir,
        shots=shots, signatures=signatures, width=width, height=height,
    )
    _phase_free(client)
    _phase_render(
        client, pending, slug, scratch, conds, project_dir, plan.fps, signatures,
        width=width, height=height,
    )
    return [clip_path(project_dir, b.scene_id) for b in plan.beats]
