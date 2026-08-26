"""LTX-2.5 image-to-video via ComfyUI, batched across clips.

A sibling to ``comfy_client._run_phases`` and ``music_client``: the graph is
split so each heavy model loads ONCE per phase instead of once per clip.

    text    Gemma 14.6 GB   every motion prompt   → conditionings
    sample  transformer + upsampler + video VAE   → video + audio latents
    decode  video VAE + audio VAE                 → mp4 (picture and foley)

**Why three phases and not four.** The obvious split puts the start-frame VAE
encode in its own phase and passes its latent on. It cannot work: that latent
carries a ``noise_mask`` (which is what makes it image-to-video at all), and the
joint AV latent is a nested tensor — ``SaveLatentAtomic`` writes ``samples`` and
nothing else, so both would be silently dropped and every clip would ignore its
start frame. The encode is folded into the sample phase instead, which costs one
single-frame VAE encode per clip; the video VAE is already loaded there for the
upsampler and the second pass. The latents that DO cross a phase boundary are
the two plain tensors coming out of the final ``LTXVSeparateAVLatent``, which
round-trip exactly. Details: docs/motion-plan.md.

Resume matters far more here than it does for stills, and it is per *artifact*,
not per run. On a measured 44-second video the sample phase was 7h11m of a 9h
total, so it is protected in its own right: every conditioning and latent is
harvested into ``{project}/comfy/motion/<profile>/`` and stamped with the
signature it was made from, and the finished clip gets the same treatment in
``motion/<profile>/``. A re-run re-derives only what a changed prompt, seed,
frame count, still or render size actually invalidated.

The distinction matters: a failure in the decode phase used to mean re-sampling
everything, because "what still needs doing" was read from the finished mp4s
alone. Sampling is the phase you cannot afford to repeat.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from content_machine.comfy_client import (
    ComfyClient,
    _load_path_for_node,
    clamp_comfy_seed,
    project_comfy_root,
    project_slug,
)
from content_machine.config import load_config, resolve_path
from content_machine.models import MotionBeat, MotionPlan
from content_machine.progress import current_reporter
from content_machine.project_log import log_event

# Per-clip nodes cloned per branch; loaders stay shared (that IS the batching).
_TEXT_BRANCH = {"20", "211"}
_SAMPLE_BRANCH = {
    "209", "210", "365", "395", "351", "350", "356", "357", "366", "377",
    "339", "388", "344", "367", "348", "349", "340", "338", "391", "368",
    "369", "205", "206",
}
# Text-to-video drops the start-frame chain (load / resize / preprocess) and both
# LTXVImgToVideoInplace nodes; the empty latent feeds the AV concat directly.
_T2V_ONLY_DROPPED = {"395", "351", "350", "357", "349"}
_SAMPLE_BRANCH_T2V = _SAMPLE_BRANCH - _T2V_ONLY_DROPPED
_DECODE_BRANCH = {"216", "217", "374", "358", "370", "75"}

_TEXT_SHARED = {"149"}
_SAMPLE_SHARED = {"405", "371", "385", "386", "352", "341", "397", "396"}
_DECODE_SHARED = {"127", "128"}

# Wall-clock budgets per clip, generous against the measured 39.3 min tuned
# figure — a timeout mid-phase throws away hours of real work.
_TEXT_MINUTES_PER_CLIP = 3.0
_SAMPLE_MINUTES_PER_CLIP = 60.0
_DECODE_MINUTES_PER_CLIP = 30.0


def motion_dir(project_dir: Path) -> Path:
    """Generated clips for the active profile.

    Scoped because clips are the expensive artifact — re-rendering a profile's
    worth of them is hours — and because the signature includes the render size,
    so an unscoped layout would overwrite one profile's clips with the other's.
    """
    from content_machine.profiles import scoped_artifact_dir

    return scoped_artifact_dir(
        Path(project_dir) / "motion",
        legacy_patterns=("clip_*.mp4", "clip_*.meta"),
    )


def clip_path(project_dir: Path, scene_id: int) -> Path:
    return motion_dir(project_dir) / f"clip_{int(scene_id):04d}.mp4"


def clip_meta_path(project_dir: Path, scene_id: int) -> Path:
    return motion_dir(project_dir) / f"clip_{int(scene_id):04d}.meta"


def motion_scratch_dir(project_dir: Path) -> Path:
    """Project-side store for this profile's conditionings and latents.

    Mirrors ``comfy_client``'s ``{project}/comfy/`` intermediates, for a reason
    that matters far more here: sampling is seven of the nine hours a run takes,
    so a failure in the decode phase must not throw it away. Each artifact is
    stamped with the signature it was made from, so a re-run reuses only what is
    still valid and re-derives the rest.
    """
    from content_machine.profiles import scoped_artifact_dir

    return scoped_artifact_dir(project_comfy_root(Path(project_dir)) / "motion")


def _meta_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta")


def _stored_is_current(path: Path, signature: str) -> bool:
    """True when ``path`` exists and was made from exactly this signature."""
    meta = _meta_path(path)
    try:
        if not path.is_file() or path.stat().st_size == 0 or not meta.is_file():
            return False
        return meta.read_text().strip() == signature
    except OSError:
        return False


def _store(src: Path, dest: Path, signature: str) -> Path:
    """Copy a Comfy scratch artifact into the project and stamp it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    _meta_path(dest).write_text(signature)
    return dest


def _text_signature(prompt: str) -> str:
    """Conditioning depends on its prompt and nothing else."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:32]


def _cfg() -> dict[str, Any]:
    return (load_config().get("video") or {}).get("motion") or {}


def motion_source() -> str:
    from content_machine.motion_planner import motion_source as _source

    return _source()


def _workflow(name: str) -> dict[str, Any]:
    cfg = _cfg()
    if name == "sample" and motion_source() == "text":
        name = "sample_t2v"
    raw = cfg.get(f"{name}_workflow") or f"comfy-ui/ltx_{name}.json"
    path = resolve_path(str(raw))
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing LTX {name} workflow: {path}")
    return json.loads(Path(path).read_text())


def _branch(wf: dict[str, Any], ids: set[str], i: int) -> dict[str, Any]:
    """Clone the per-clip nodes with an index suffix, rewiring internal links."""
    out: dict[str, Any] = {}
    for nid, node in wf.items():
        if nid not in ids:
            continue
        clone = json.loads(json.dumps(node))
        for field, value in clone["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and value[0] in ids:
                clone["inputs"][field] = [f"{value[0]}_{i}", value[1]]
        out[f"{nid}_{i}"] = clone
    return out


def _shared(wf: dict[str, Any], ids: set[str], phase: str) -> dict[str, Any]:
    missing = sorted(ids - set(wf))
    if missing:
        raise RuntimeError(
            f"LTX {phase} workflow is missing shared node(s) {missing}. "
            "The phase workflows in comfy-ui/ use fixed node ids."
        )
    return {nid: json.loads(json.dumps(wf[nid])) for nid in ids}


def _newest(directory: Path, stem: str) -> Path | None:
    """Newest ComfyUI artifact for ``stem`` (it appends its own _00001_ counter)."""
    if not directory.is_dir():
        return None
    files = sorted(directory.glob(f"{stem}_*"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


class _PhaseArtifacts:
    """Watch one phase's outputs in Comfy scratch, ignoring older runs' files.

    ComfyUI never overwrites: it appends a counter, so a failed clip from a
    previous run leaves a file behind with the same stem. Resolving by "newest"
    alone would happily decode a stale latent into the wrong clip, so every
    stem is snapshotted at phase start and only a strictly newer file counts.
    """

    def __init__(
        self,
        directory: Path,
        stems: list[str],
        *,
        progress_stems: list[str] | None = None,
    ) -> None:
        self.directory = directory
        self.stems = stems
        # What the progress bar counts, when one artifact stands for a clip
        # (a sample branch writes a video and an audio latent together).
        self.progress_stems = progress_stems or stems
        self._baseline: dict[str, int] = {}
        self._seen: set[str] = set()
        stale = 0
        for stem in stems:
            found = _newest(directory, stem)
            if found is None:
                continue
            try:
                self._baseline[stem] = found.stat().st_mtime_ns
            except OSError:
                continue
            stale += 1
        if stale:
            current_reporter().log(
                f"    (ignoring {stale}/{len(stems)} pre-existing scratch "
                "artifact(s) from earlier runs)"
            )

    def find(self, stem: str) -> Path | None:
        found = _newest(self.directory, stem)
        if found is None:
            return None
        baseline = self._baseline.get(stem)
        try:
            if baseline is not None and found.stat().st_mtime_ns <= baseline:
                return None
        except OSError:
            return None
        return found

    def require(self, stem: str, what: str) -> Path:
        found = self.find(stem)
        if found is None:
            raise FileNotFoundError(
                f"No {what} for {stem!r} in {self.directory} "
                "(nothing newer than this run's start)."
            )
        return found

    def ready(self) -> tuple[int, int, str | None]:
        latest: str | None = None
        for stem in self.progress_stems:
            if stem in self._seen:
                continue
            if self.find(stem) is not None:
                self._seen.add(stem)
                latest = stem
        return len(self._seen), len(self.progress_stems), latest


def clip_signature(
    beat: MotionBeat,
    still: Path | None,
    *,
    width: int,
    height: int,
    prompt: str | None = None,
    source: str = "image",
) -> str:
    """Everything that would change the clip. A mismatch forces a re-render.

    ``prompt`` is passed in rather than read off the beat because the two sources
    build different text from the same beat — signing the wrong one would let a
    changed shot document reuse a stale latent.
    """
    cfg = _cfg()
    payload = {
        "source": source,
        "prompt": prompt if prompt is not None else beat.prompt,
        "frames": beat.frames,
        "seed": beat.seed,
        "size": f"{width}x{height}",
        "negative": str(cfg.get("negative_prompt", "")),
    }
    if source == "text":
        # No start frame, and strength only applies to one.
        payload["still"] = "none"
    else:
        payload["strength"] = float(cfg.get("strength", 0.7))
        payload["still"] = (
            f"{still.name}:{still.stat().st_size}"
            if still is not None and still.exists()
            else "missing"
        )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()[:32]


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


def generate_clips(
    project_dir: Path,
    plan: MotionPlan | None = None,
    force: bool = False,
    preview: bool = False,
) -> list[Path]:
    """Render every beat in ``plan`` to ``{project}/motion/clip_NNNN.mp4``."""
    from content_machine.motion_planner import load_motion_plan
    from content_machine.profiles import active_profile
    from content_machine.timing import resolve_image_png, scene_image_basename
    from content_machine.video_assembler import images_dir_for

    # Resolved up front: ComfyUI runs from its own working directory, so a
    # relative project path (the normal way to type one) would reach it as a
    # path it cannot find.
    project_dir = Path(project_dir).resolve()
    plan = plan or load_motion_plan(project_dir)
    if not plan.beats:
        raise RuntimeError("Motion plan has no beats. Run plan-motion first.")

    profile = active_profile()
    reporter = current_reporter()
    if preview:
        sample = preview_beats(plan, int(_cfg().get("preview_beats", 3)))
        reporter.log(
            f"  Preview: {len(sample)} of {len(plan.beats)} beats "
            f"(scenes {', '.join(str(b.scene_id) for b in sample)}) — "
            "look at these before committing to the full run."
        )
        plan = plan.model_copy(update={"beats": sample})
    images = images_dir_for(project_dir)
    motion_dir(project_dir).mkdir(parents=True, exist_ok=True)

    source = motion_source()
    if source == "text":
        # A plan made under source=image carries no blocking, and rendering it as
        # text would quietly produce a prompt with no staging in it at all.
        unblocked = [b.scene_id for b in plan.beats if not b.blocking]
        if unblocked:
            raise RuntimeError(
                f"{len(unblocked)} beat(s) have no blocking (scenes "
                f"{', '.join(str(i) for i in unblocked[:5])}"
                f"{'…' if len(unblocked) > 5 else ''}). With no start image the "
                "prompt has to place the figures itself. Re-plan with the current "
                f"source: content-machine plan-motion {project_dir} --force"
            )

    stills: dict[int, Path] = {}
    if source != "text":
        for beat in plan.beats:
            still = resolve_image_png(images, scene_image_basename(beat.scene_id))
            if not still.exists():
                raise FileNotFoundError(
                    f"Missing start frame {still} for scene {beat.scene_id}. "
                    "Run generate-images before generate-clips — every clip starts "
                    "from its scene still."
                )
            stills[beat.scene_id] = still

    signatures = {
        b.scene_id: clip_signature(
            b,
            stills.get(b.scene_id),
            width=profile.motion_width,
            height=profile.motion_height,
            prompt=_positive(b, project_dir),
            source=source,
        )
        for b in plan.beats
    }
    resume = bool(_cfg().get("resume", True)) and not force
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

    client = ComfyClient()
    if not client.health_check():
        raise RuntimeError(
            "ComfyUI is not reachable. Start ComfyUI before generate-clips."
        )

    slug = project_slug(project_dir)
    scratch = client.output_dir / "cm" / slug / "motion"
    seconds = sum(b.seconds for b in pending)
    reporter.log(
        f"  {len(pending)} clips, {seconds:.0f}s of video @ "
        f"{profile.motion_width}x{profile.motion_height} "
        f"(profile {profile.name}, source {source}); "
        f"roughly {len(pending) * 39.3 / 60:.1f} h"
    )

    lats = _resolve_latents(
        client,
        pending,
        slug,
        scratch,
        stills=stills,
        profile=profile,
        project_dir=project_dir,
        signatures=signatures,
    )
    _phase_decode(
        client, pending, slug, scratch, lats, project_dir, plan.fps, signatures
    )
    return [clip_path(project_dir, b.scene_id) for b in plan.beats]


def _positive(beat: MotionBeat, project_dir: Path) -> str:
    """The prompt for one clip: a motion note for image-to-video, a whole shot
    document for text-to-video, where nothing exists until it is described."""
    if motion_source() != "text":
        return beat.prompt

    from content_machine.characters import load_character_prompt_map
    from content_machine.prompt_builder import build_shot_prompt
    from content_machine.project_style import load_project_style

    return build_shot_prompt(
        beat,
        style=load_project_style(project_dir),
        characters=load_character_prompt_map(project_dir),
    )


def _resolve_conditionings(
    client: ComfyClient,
    beats: list[MotionBeat],
    slug: str,
    scratch: Path,
    project_dir: Path,
) -> dict[int, Path]:
    """Conditioning per clip plus the shared negative, encoded only if stale.

    The negative never varies per clip, so it is encoded once for the batch —
    Gemma is 14.6 GB, and that is model time not spent N times.
    """
    store = motion_scratch_dir(project_dir)
    base_negative = str(_cfg().get("negative_prompt", "")).strip()
    source = motion_source()

    wanted: list[tuple[int, str, str]] = []
    for beat in beats:
        wanted.append((beat.scene_id, f"cond_{beat.scene_id:04d}", _positive(beat, project_dir)))
        if source == "text":
            # Per-shot negative: a duplicate guard naming the figures staged here.
            # Measured as no lever on style, so it guards the cast, not the look.
            from content_machine.prompt_builder import shot_negative

            wanted.append(
                (
                    -1000 - beat.scene_id,
                    f"neg_{beat.scene_id:04d}",
                    shot_negative(beat, base_negative),
                )
            )
    if source != "text":
        # One negative for the whole batch: it never varies per clip, and encoding
        # it once is 14.6 GB of model time not spent N times.
        wanted.append((-1, "cond_negative", base_negative))

    resolved: dict[int, Path] = {}
    todo: list[tuple[int, str, str, str, Path]] = []
    for key, stem, text in wanted:
        if not text.strip():
            raise RuntimeError(f"Empty prompt for {stem!r} — refusing to encode it.")
        signature = _text_signature(text)
        dest = store / f"{stem}.conditioning"
        if _stored_is_current(dest, signature):
            resolved[key] = dest
        else:
            todo.append((key, stem, text, signature, dest))

    reporter = current_reporter()
    if resolved:
        reporter.log(
            f"  text: reusing {len(resolved)}/{len(wanted)} conditioning(s) from disk."
        )
    if not todo:
        return resolved

    wf = _workflow("text")
    batch = _shared(wf, _TEXT_SHARED, "text")
    for i, (_key, stem, text, _sig, _dest) in enumerate(todo):
        b = _branch(wf, _TEXT_BRANCH, i)
        b[f"20_{i}"]["inputs"]["text"] = text
        b[f"20_{i}"]["inputs"]["clip"] = ["149", 0]
        b[f"211_{i}"]["inputs"]["filename_prefix"] = f"cm/{slug}/motion/{stem}"
        batch.update(b)

    stems = [stem for _key, stem, _text, _sig, _dest in todo]
    watch = _PhaseArtifacts(scratch, stems)
    with reporter.task("motion: text (Gemma)", total=len(stems)):
        client._execute_prompt(
            batch,
            label="motion-text",
            ready_count=watch.ready,
            timeout=_timeout(len(stems), _TEXT_MINUTES_PER_CLIP),
        )

    for key, stem, _text, signature, dest in todo:
        resolved[key] = _store(watch.require(stem, "conditioning"), dest, signature)
    return resolved


def _resolve_latents(
    client: ComfyClient,
    beats: list[MotionBeat],
    slug: str,
    scratch: Path,
    *,
    stills: dict[int, Path],
    profile: Any,
    project_dir: Path,
    signatures: dict[int, str],
) -> dict[int, tuple[Path, Path]]:
    """Both sampler passes, skipping clips whose latents are already on disk.

    This is the phase worth protecting: it is roughly three quarters of a run's
    wall-clock, so a clip that has been sampled once is never sampled again
    unless something it depends on actually changed.
    """
    store = motion_scratch_dir(project_dir)
    resolved: dict[int, tuple[Path, Path]] = {}
    todo: list[MotionBeat] = []
    for beat in beats:
        video = store / f"vlat_{beat.scene_id:04d}.latent"
        audio = store / f"alat_{beat.scene_id:04d}.latent"
        signature = signatures[beat.scene_id]
        if _stored_is_current(video, signature) and _stored_is_current(audio, signature):
            resolved[beat.scene_id] = (video, audio)
        else:
            todo.append(beat)

    reporter = current_reporter()
    if resolved:
        reporter.log(
            f"  sample: reusing {len(resolved)}/{len(beats)} already-sampled clip(s) "
            "— the expensive phase is not repeated."
        )
    if not todo:
        return resolved

    conds = _resolve_conditionings(client, todo, slug, scratch, project_dir)

    cfg = _cfg()
    source = motion_source()
    branch_ids = _SAMPLE_BRANCH_T2V if source == "text" else _SAMPLE_BRANCH
    wf = _workflow("sample")
    batch = _shared(wf, _SAMPLE_SHARED, "sample")
    fps = int((load_config().get("video") or {}).get("fps", 24))
    strength = float(cfg.get("strength", 0.7))
    longer_side = int(cfg.get("image_longer_side", 1536))
    compression = int(cfg.get("img_compression", 18))

    # Pass 1 samples at half size; the upsampler takes it back to full. Both
    # dimensions divide by 64 (validated when the profile loads), so halving
    # stays on the 32-pixel latent grid.
    half_w, half_h = profile.motion_width // 2, profile.motion_height // 2

    # Nothing to stage when the prompt is the only input.
    input_root = (
        _stage_start_frames(client, slug, todo, stills) if source != "text" else ""
    )

    for i, beat in enumerate(todo):
        b = _branch(wf, branch_ids, i)
        b[f"209_{i}"]["inputs"]["path"] = _load_path_for_node(conds[beat.scene_id])
        b[f"210_{i}"]["inputs"]["path"] = _load_path_for_node(
            conds[-1000 - beat.scene_id] if source == "text" else conds[-1]
        )
        b[f"365_{i}"]["inputs"]["frame_rate"] = float(fps)
        if source != "text":
            b[f"395_{i}"]["inputs"]["image"] = f"{input_root}/{_still_name(beat)}"
            b[f"351_{i}"]["inputs"]["resize_type.longer_size"] = longer_side
            b[f"350_{i}"]["inputs"]["img_compression"] = compression
            b[f"357_{i}"]["inputs"]["strength"] = strength
        b[f"356_{i}"]["inputs"].update(width=half_w, height=half_h, length=beat.frames)
        b[f"366_{i}"]["inputs"].update(frames_number=beat.frames, frame_rate=fps)
        b[f"339_{i}"]["inputs"]["noise_seed"] = clamp_comfy_seed(beat.seed)
        # Pass 2 refines pass 1 — a second independent seed would fight it.
        b[f"338_{i}"]["inputs"]["noise_seed"] = clamp_comfy_seed(beat.seed + 1)
        b[f"205_{i}"]["inputs"]["filename_prefix"] = (
            f"cm/{slug}/motion/vlat_{beat.scene_id:04d}"
        )
        b[f"206_{i}"]["inputs"]["filename_prefix"] = (
            f"cm/{slug}/motion/alat_{beat.scene_id:04d}"
        )
        batch.update(b)

    stems = [f"vlat_{b.scene_id:04d}" for b in todo]
    watch = _PhaseArtifacts(
        scratch,
        [*stems, *(f"alat_{b.scene_id:04d}" for b in todo)],
        progress_stems=stems,
    )
    with reporter.task("motion: sample (LTX, 2 passes)", total=len(todo)):
        client._execute_prompt(
            batch,
            label="motion-sample",
            ready_count=watch.ready,
            timeout=_timeout(len(todo), _SAMPLE_MINUTES_PER_CLIP),
        )

    for beat in todo:
        signature = signatures[beat.scene_id]
        resolved[beat.scene_id] = (
            _store(
                watch.require(f"vlat_{beat.scene_id:04d}", "video latent"),
                store / f"vlat_{beat.scene_id:04d}.latent",
                signature,
            ),
            _store(
                watch.require(f"alat_{beat.scene_id:04d}", "audio latent"),
                store / f"alat_{beat.scene_id:04d}.latent",
                signature,
            ),
        )
    return resolved


def _phase_decode(
    client: ComfyClient,
    beats: list[MotionBeat],
    slug: str,
    scratch: Path,
    lats: dict[int, tuple[Path, Path]],
    project_dir: Path,
    fps: int,
    signatures: dict[int, str],
) -> None:
    """Decode picture and foley to mp4 — no transformer resident, tiled decode."""
    cfg = _cfg()
    wf = _workflow("decode")
    batch = _shared(wf, _DECODE_SHARED, "decode")
    tiling = list(cfg.get("decode_tiling") or [1024, 32, 64, 8])
    if len(tiling) != 4:
        raise RuntimeError(
            "video.motion.decode_tiling must be "
            "[tile_size, overlap, temporal_size, temporal_overlap]."
        )

    for i, beat in enumerate(beats):
        b = _branch(wf, _DECODE_BRANCH, i)
        video_lat, audio_lat = lats[beat.scene_id]
        b[f"216_{i}"]["inputs"]["path"] = _load_path_for_node(video_lat)
        b[f"217_{i}"]["inputs"]["path"] = _load_path_for_node(audio_lat)
        b[f"374_{i}"]["inputs"].update(
            tile_size=int(tiling[0]),
            overlap=int(tiling[1]),
            temporal_size=int(tiling[2]),
            temporal_overlap=int(tiling[3]),
        )
        b[f"370_{i}"]["inputs"]["fps"] = float(fps)
        b[f"75_{i}"]["inputs"]["filename_prefix"] = (
            f"cm/{slug}/motion/clip_{beat.scene_id:04d}"
        )
        batch.update(b)

    reporter = current_reporter()
    stems = [f"clip_{b.scene_id:04d}" for b in beats]
    watch = _PhaseArtifacts(scratch, stems)
    with reporter.task("motion: decode (VAE + mux)", total=len(beats)):
        client._execute_prompt(
            batch,
            label="motion-decode",
            ready_count=watch.ready,
            timeout=_timeout(len(beats), _DECODE_MINUTES_PER_CLIP),
        )

    for beat in beats:
        src = watch.require(f"clip_{beat.scene_id:04d}", "rendered clip")
        dest = clip_path(project_dir, beat.scene_id)
        shutil.copy2(src, dest)
        # Stamp each clip as it lands, not at the end of the run: a decode that
        # dies at clip 17 must leave the first sixteen resumable.
        clip_meta_path(project_dir, beat.scene_id).write_text(
            signatures[beat.scene_id]
        )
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


def _still_name(beat: MotionBeat) -> str:
    return f"scene_{beat.scene_id:04d}.png"


def _stage_start_frames(
    client: ComfyClient,
    slug: str,
    beats: list[MotionBeat],
    stills: dict[int, Path],
) -> str:
    """Copy start frames where LoadImage can see them; return their subfolder.

    ``LoadImage`` only resolves names under ComfyUI's input directory, so the
    project's stills are staged there under a per-project subfolder.
    """
    root = Path(client.input_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"ComfyUI input directory {root} does not exist. Point "
            "comfyui.input_dir at the --input-directory ComfyUI was started "
            "with — LTX reads every start frame from there."
        )
    subfolder = f"cm/{slug}/motion"
    dest_dir = root / subfolder
    dest_dir.mkdir(parents=True, exist_ok=True)
    for beat in beats:
        src = stills[beat.scene_id]
        dest = dest_dir / _still_name(beat)
        if (
            dest.exists()
            and dest.stat().st_size == src.stat().st_size
            and dest.stat().st_mtime_ns >= src.stat().st_mtime_ns
        ):
            continue
        shutil.copy2(src, dest)
    return subfolder


def _timeout(count: int, minutes_per_clip: float) -> float:
    """Wall-clock budget for a phase. Deliberately loose: a timeout here throws
    away hours of finished sampling, and every clip's artifact is already on
    disk when the phase ends anyway."""
    return max(3600.0, count * minutes_per_clip * 60.0 * 1.5 + 1800.0)
