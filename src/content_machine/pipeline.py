from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from content_machine import paths
from content_machine.align import align_script_to_whisper
from content_machine.characters import plan_characters_from_script
from content_machine.image_client import get_image_client, resolve_image_backend
from content_machine.config import default_motion_mode, load_config, repo_root
from content_machine.llm_client import unload_llm_models
from content_machine.models import AlignedTiming, BenchmarkEntry, ImageJob, WhisperRaw
from content_machine.progress import current_reporter
from content_machine.style_planner import ensure_project_style
from content_machine.voice_client import QwenTtsClient
from content_machine.prompt_builder import (
    MOTION_MODE,
    build_image_jobs,
    select_job,
    update_image_manifest_entry,
    write_image_manifest,
)
from content_machine.scene_planner import plan_scenes
from content_machine.description_planner import plan_description
from content_machine.music_client import music_enabled
from content_machine.motion_planner import plan_motion
from content_machine.music_planner import plan_music
from content_machine.thumbnail_planner import plan_thumbnail
from content_machine.title_planner import plan_title
from content_machine.transcribe import find_audio, split_sentences, transcribe_audio
from content_machine.video.benchmark import log_run, summarize
from content_machine.video_assembler import assemble_video, images_dir_for


def align_project(project_dir: Path, force: bool = False, proportional: bool = False) -> AlignedTiming:
    # Align against what was SPOKEN. Dialogue tags are dropped before synthesis,
    # so script.txt contains words the audio does not — aligning to it would
    # place timings for words nobody said, and captions would show them.
    script = paths.spoken_script(project_dir)
    if not script.exists():
        script = paths.script(project_dir)
    if not script.exists():
        raise FileNotFoundError(f"Missing {script}")
    audio = find_audio(project_dir)
    whisper_path = paths.whisper_raw(project_dir)
    aligned_path = paths.aligned(project_dir)
    log = current_reporter().log

    requested_method = "proportional" if proportional else "whisper_sequence"
    if not force and aligned_path.exists():
        existing = AlignedTiming.model_validate_json(aligned_path.read_text())
        if existing.alignment_method == requested_method:
            log(f"Skipping align (exists): {aligned_path}")
            return existing
        log(
            f"Re-aligning: existing timing is {existing.alignment_method!r}, "
            f"requested {requested_method!r}"
        )

    if proportional:
        from content_machine.align import align_script_proportional

        log("Aligning with proportional word-count timing...")
        result = align_script_proportional(script, audio, aligned_path)
        log(f"Align complete: {aligned_path}")
        return result

    if force or not whisper_path.exists():
        with current_reporter().indeterminate(
            f"Transcribing audio with Whisper: {audio.name}"
        ):
            raw = transcribe_audio(audio, whisper_path)
        log(f"Whisper done → {whisper_path}")
    else:
        log(f"Reusing existing Whisper transcript: {whisper_path}")
        raw = WhisperRaw.model_validate_json(whisper_path.read_text())
    log("Aligning script to Whisper timings...")
    from content_machine.audio_utils import get_audio_duration

    audio_duration = get_audio_duration(audio)
    result = align_script_to_whisper(
        script, raw, aligned_path, audio_duration=audio_duration
    )
    log(f"Align complete: {aligned_path}")
    return result


def generate_images(
    project_dir: Path,
    motion_mode: str | None = None,
    force: bool = False,
    benchmark: list[BenchmarkEntry] | None = None,
) -> list[Path]:
    motion_mode = motion_mode or default_motion_mode()
    backend_name = resolve_image_backend()
    jobs = _build_image_jobs(project_dir)

    client = get_image_client()
    if not client.health_check():
        raise RuntimeError("ComfyUI is not reachable. Start ComfyUI before generate-images.")

    current_reporter().log(
        f"=== generate-images ({backend_name}, {motion_mode}, {len(jobs)} jobs) ==="
    )
    images_dir = images_dir_for(project_dir)
    produced = client.generate_images_batch(
        jobs, images_dir, force=force, benchmark=benchmark, project_dir=project_dir
    )
    write_image_manifest(project_dir, motion_mode, jobs, produced)
    return produced


def load_scene_manifest(project_dir: Path):
    from content_machine.models import SceneManifest

    return SceneManifest.model_validate_json(
        (paths.scenes(project_dir)).read_text()
    )


def _build_image_jobs(project_dir: Path) -> list[ImageJob]:
    return build_image_jobs(project_dir, load_scene_manifest(project_dir))


def list_image_jobs(project_dir: Path) -> list[ImageJob]:
    """All image jobs in scene order (for listing / single-scene testing)."""
    return _build_image_jobs(project_dir)


def show_image_prompt(project_dir: Path, image_name: str) -> ImageJob:
    """Resolve one scene's image job WITHOUT generating anything."""
    jobs = _build_image_jobs(project_dir)
    return select_job(jobs, image_name)


def regenerate_image(
    project_dir: Path,
    image_name: str,
    motion_mode: str | None = None,
    seed: int | None = None,
) -> Path:
    """Regenerate one scene image by #index or filename prefix (e.g. #3 or scene_003)."""
    motion_mode = motion_mode or default_motion_mode()
    backend_name = resolve_image_backend()
    jobs = _build_image_jobs(project_dir)
    job = select_job(jobs, image_name)
    if seed is not None:
        job = job.model_copy(update={"seed": seed})

    client = get_image_client()
    if not client.health_check():
        raise RuntimeError("ComfyUI is not reachable. Start ComfyUI before regenerate-image.")

    images_dir = images_dir_for(project_dir)
    dest = images_dir / f"{job.filename}.png"
    label = f"{job.filename} (scene #{job.scene_id}, {backend_name})"
    print(f"Regenerating {label}...", flush=True)
    path, elapsed = client.generate_image(job, dest, force=True, project_dir=project_dir)
    update_image_manifest_entry(project_dir, motion_mode, job, path)
    print(f"Done {label} ({elapsed:.1f}s)", flush=True)
    return path


def existing_audio(project_dir: Path) -> Path | None:
    """Return an existing project audio file, if any."""
    from content_machine.transcribe import AUDIO_SUFFIXES

    stem = paths.narration(project_dir)
    for suffix in AUDIO_SUFFIXES:
        path = stem.with_suffix(suffix)
        if path.exists():
            return path
    return None


def generate_voice_for_project(
    project_dir: Path,
    force: bool = False,
    seed: int | None = None,
) -> Path:
    """Synthesize narration audio from script.txt via multi-voice dialogue turns.

    Auto-plans ``dialogue_script.json`` when missing, casts unique gendered
    samples from ``voice samples/{male,female}/`` into ``voices/``, restores
    pause punctuation with NAS-local FullStop (does not rewrite ``script.txt``),
    then clones.
    """
    from content_machine.dialogue_planner import (
        NARRATOR_SPEAKER,
        ensure_dialogue_script,
    )
    from content_machine.speaker_voices import (
        resolve_speaker_voice,
        unique_speakers,
    )
    from content_machine.voice_samples import ensure_voice_sample_cast

    dest = paths.narration(project_dir)
    existing = existing_audio(project_dir)
    if existing is not None and not force:
        print(f"Skipping generate-voice (audio exists): {existing}", flush=True)
        return existing

    script_path = paths.script(project_dir)
    if not script_path.exists():
        raise FileNotFoundError(f"Missing {script_path}")
    script = script_path.read_text().strip()
    if not script:
        raise RuntimeError(f"{script_path} is empty.")

    # Keep LLM loaded for dialogue → gender cast.
    dialogue = ensure_dialogue_script(project_dir, force=False, unload_after=False)
    turns_raw = dialogue.get("turns") or []
    if not turns_raw:
        raise RuntimeError("dialogue_script.json has no turns.")

    # What will actually be spoken: dialogue tags dropped, because the voice
    # change already says who spoke, and each speaker's runs merged so every
    # unit can be synthesised whole instead of as a fragment between two other
    # voices. Written down because it no longer matches script.txt, and
    # alignment, captions and lip sync all have to key off what was said.
    from content_machine.spoken import build_spoken_units, spoken_text

    tts_cfg = load_config().get("tts") or {}
    if bool(tts_cfg.get("drop_dialogue_tags", True)):
        units = build_spoken_units(turns_raw)
        if units and len(units) < len(turns_raw):
            print(
                f"Spoken script: {len(turns_raw)} turns → {len(units)} unit(s) "
                "(dialogue tags dropped; the voice is the attribution).",
                flush=True,
            )
        turns_raw = units
        paths.spoken_script(project_dir).write_text(
            spoken_text(units).rstrip() + "\n", encoding="utf-8"
        )

    speakers = unique_speakers(turns_raw)
    print(
        f"Resolving voices for {len(speakers)} speaker(s): {speakers}",
        flush=True,
    )
    try:
        ensure_voice_sample_cast(project_dir, speakers, script)
        voice_by_key: dict[str, Any] = {}
        for sp in speakers:
            sv = resolve_speaker_voice(
                project_dir,
                sp,
                seed_override=seed if sp.lower() == NARRATOR_SPEAKER.lower() else None,
            )
            voice_by_key[sp.lower()] = sv
    finally:
        unload_llm_models()

    from content_machine.punctuate import punctuation_enabled, punctuate_turns

    turn_texts = [str(turn.get("text") or "").strip() for turn in turns_raw]
    if punctuation_enabled():
        print(
            f"Restoring TTS punctuation ({len(turn_texts)} turn(s), FullStop on NAS)…",
            flush=True,
        )
        turn_texts = punctuate_turns(turn_texts)

    client = QwenTtsClient()
    try:
        base_path = client.require_base_model_path()
    except RuntimeError as exc:
        raise RuntimeError(
            f"TTS Base model unavailable ({exc}). "
            "Set tts.base_model_path or install Base next to tts.model_path."
        ) from exc
    if not client.health_check():
        raise RuntimeError(
            f"TTS Base model not found at {base_path}. "
            "Set tts.base_model_path in config/default.yaml."
        )

    turn_jobs: list[dict] = []
    for i, turn in enumerate(turns_raw):
        sp = str(turn.get("speaker") or NARRATOR_SPEAKER)
        sv = voice_by_key[sp.lower()]
        text = turn_texts[i]
        if not text:
            raise RuntimeError(
                f"dialogue_script.json turn {i} (speaker {sp!r}) has no text."
            )
        turn_jobs.append(
            {
                "speaker": sv.speaker,
                "text": text,
                "ref_cache_dir": sv.ref_cache_dir,
                "language": sv.language,
                "seed": sv.seed,
            }
        )

    print(
        f"Generating multi-voice audio ({len(turn_jobs)} turns)…",
        flush=True,
    )
    path, elapsed = client.generate_voice_turns(
        turns=turn_jobs,
        dest=dest,
        force=True,
    )
    print(f"Wrote {path} (synthesised in {elapsed:.1f}s)", flush=True)
    return path


def initialize_project(
    project_dir: Path, force: bool = False, template: str | None = None
) -> None:
    """Load the LLM once for plan-style (skips existing outputs)."""
    print("=== initialize-project (LLM: style) ===", flush=True)
    try:
        print("--- plan-style ---", flush=True)
        ensure_project_style(
            project_dir, force=force, unload_after=False, template=template
        )
    finally:
        unload_llm_models()
    print("=== initialize-project complete ===", flush=True)


def prepare_project(
    project_dir: Path,
    force: bool = False,
    max_scenes: int | None = None,
    *,
    characters_fresh: bool = False,
) -> None:
    """Load the LLM once for characters, scenes, title, description, thumbnail plan.

    ``characters_fresh`` marks characters as just planned by the caller, so a
    forced run does not regenerate them (which would desync voice casting).
    """
    print(
        "=== prepare-project (LLM: characters + scenes + publish plans) ===",
        flush=True,
    )
    try:
        print("--- plan-characters ---", flush=True)
        plan_characters_from_script(
            project_dir, force=force and not characters_fresh, unload_after=False
        )
        print("--- plan-scenes ---", flush=True)
        plan_scenes(
            project_dir,
            max_scenes=max_scenes,
            force=force,
            unload_after=False,
        )
        print("--- plan-title ---", flush=True)
        plan_title(project_dir, force=force, unload_after=False)
        print("--- plan-description ---", flush=True)
        plan_description(project_dir, force=force, unload_after=False)
        print("--- plan-thumbnail ---", flush=True)
        plan_thumbnail(project_dir, force=force, unload_after=False)
        if music_enabled():
            print("--- plan-music ---", flush=True)
            plan_music(project_dir, force=force, unload_after=False)
        if motion_enabled():
            print("--- plan-motion ---", flush=True)
            plan_motion(project_dir, force=force, unload_after=False)
    finally:
        unload_llm_models()
    print("=== prepare-project complete ===", flush=True)


def generate_music_for_project(project_dir: Path, force: bool = False) -> Path:
    """Render scored cues, then mix narration + ducked music into soundtrack.flac."""
    from content_machine.music_client import generate_music
    from content_machine.music_mixer import build_soundtrack

    cues = generate_music(project_dir, force=force)
    current_reporter().log(f"  {len(cues)} cues rendered")
    return build_soundtrack(project_dir, force=force)


def motion_enabled(motion_mode: str | None = None) -> bool:
    """True when this run animates every beat instead of holding stills."""
    from content_machine.video_assembler import MOTION_MOTION_MODE

    return (motion_mode or default_motion_mode()) == MOTION_MOTION_MODE


def stills_needed_for_scenes(motion_mode: str | None = None) -> bool:
    """False on a motion run: clips render from character plates and a prompt,
    so a per-scene still is roughly ten minutes of dead work each.

    The thumbnail and end-card plate still come from the image backend, so this
    is about scene stills only, not about switching the backend off.
    """
    return not motion_enabled(motion_mode)


def generate_clips_for_project(
    project_dir: Path,
    force: bool = False,
    preview: bool = False,
) -> list[Path]:
    """Plan motion (if needed) and render every beat's clip."""
    from content_machine.motion_planner import (
        load_motion_plan,
        motion_plan_path,
        motion_render_estimate,
    )
    if not motion_plan_path(project_dir).exists():
        print("--- plan-motion ---", flush=True)
        plan_motion(project_dir, force=force)
    plan = load_motion_plan(project_dir)
    print(f"--- generate-clips ({motion_render_estimate(plan)}) ---", flush=True)
    return render_clips(project_dir, plan=plan, force=force, preview=preview)



def render_clips(
    project_dir: Path,
    plan=None,
    force: bool = False,
    preview: bool = False,
    sessions: int = 1,
) -> list[Path]:
    """Render every beat through MiniMax H3 reference-to-video.

    On a remote target the GPU is rented around the work and given back after
    it, including when the work raises or is interrupted. Clips are copied down
    as each one lands, so a pod that dies mid-run has already delivered what it
    made and a re-run picks up exactly what is left.

    ``sessions`` is that re-run, automated: a long story is more clip-hours than
    one rental may run, so each rental works until its budget, hands the pod
    back, and the next one starts from the clips the last one stamped. Only when
    this call owns the rental — inside a pipeline run the session belongs to the
    caller, and the budget stop propagates for it to decide about.
    """
    from content_machine.remote import BudgetExceeded, active_pod, gpu_session
    from content_machine.video_client import generate_ref_clips

    owns_rental = active_pod() is None
    reporter = current_reporter()
    limit = max(1, int(sessions)) if owns_rental else 1
    for attempt in range(1, limit + 1):
        try:
            # gpu_session rents only if the target is remote and nothing is
            # rented yet, so this still stands alone from the CLI and still
            # reuses the run's pod.
            with gpu_session():
                return generate_ref_clips(
                    project_dir, plan=plan, force=force, preview=preview
                )
        except BudgetExceeded as exc:
            if attempt == limit:
                raise
            reporter.log(f"  {exc} Renting again ({attempt + 1}/{limit}).")
    raise AssertionError("unreachable")


def generate_all_images(
    project_dir: Path,
    force: bool = False,
    motion_mode: str | None = None,
) -> tuple[list[Path], Path]:
    """Generate scene stills + thumbnail via CLIP → diffusion → VAE phases."""
    from content_machine.thumbnail_generator import (
        apply_overlay_text,
        build_thumbnail_job,
        thumbnail_image_path,
        thumbnail_render_path,
    )
    from content_machine.thumbnail_planner import (
        load_thumbnail_plan,
        thumbnail_plan_path,
    )

    motion_mode = motion_mode or default_motion_mode()
    backend_name = resolve_image_backend()
    if not thumbnail_plan_path(project_dir).exists():
        raise FileNotFoundError(
            f"Missing {thumbnail_plan_path(project_dir)}. Run plan-thumbnail first."
        )

    scene_jobs = _build_image_jobs(project_dir)
    thumb_job = build_thumbnail_job(project_dir)
    jobs = [*scene_jobs, thumb_job]
    thumb_dest = thumbnail_image_path(project_dir)
    thumb_render = thumbnail_render_path(project_dir)

    client = get_image_client()
    if not client.health_check():
        raise RuntimeError(
            "ComfyUI is not reachable. Start ComfyUI before generate-all-images."
        )

    print(
        f"=== generate-all-images ({backend_name}, {motion_mode}, "
        f"{len(scene_jobs)} scenes + thumbnail) ===",
        flush=True,
    )
    images_dir = images_dir_for(project_dir)
    produced = client.generate_images_batch(
        jobs,
        images_dir,
        force=force,
        project_dir=project_dir,
        dest_overrides={"thumbnail": thumb_render},
    )
    scene_paths = produced[:-1]
    # Caption goes on after the render so it is spelled by a font, not the model.
    apply_overlay_text(project_dir, load_thumbnail_plan(project_dir), produced[-1])
    write_image_manifest(project_dir, motion_mode, scene_jobs, scene_paths)
    print(
        f"=== generate-all-images complete "
        f"({len(scene_paths)} scenes + thumbnail) ===",
        flush=True,
    )
    return scene_paths, thumb_dest


def run_pipeline(
    project_dir: Path,
    motion_mode: str | None = None,
    max_scenes: int | None = None,
    force: bool = False,
    output_name: str | None = None,
) -> Path:
    motion_mode = motion_mode or default_motion_mode()
    backend_name = resolve_image_backend()
    # Before anything is generated or rented. A moved models directory used to
    # present as a FileNotFoundError from inside llama.cpp four stages deep.
    from content_machine.config import check_model_paths

    check_model_paths()
    # A pod that outlived an earlier run is billing right now. Say so before
    # this run rents another beside it.
    from content_machine.targets import active_target

    if active_target().remote:
        from content_machine.remote import warn_about_orphans

        warn_about_orphans()
    print(f"=== pipeline start ({motion_mode}, images={backend_name}) ===", flush=True)
    initialize_project(project_dir, force=force)
    # Characters before voice so dialogue speaker naming has a known cast list.
    # Keep the LLM loaded: generate-voice needs it next for dialogue + casting.
    print("--- plan-characters ---", flush=True)
    plan_characters_from_script(project_dir, force=force, unload_after=False)
    print("--- generate-voice ---", flush=True)
    generate_voice_for_project(project_dir, force=force)
    # Free the LLM before Whisper loads (generate-voice skips its unload when
    # audio already exists).
    unload_llm_models()
    print("--- align ---", flush=True)
    align_project(project_dir, force=force)
    prepare_project(
        project_dir, force=force, max_scenes=max_scenes, characters_fresh=True
    )
    # Images, clips and music are the three stages that need ComfyUI, and
    # they are consecutive. One rental covers all three: renting per stage
    # would pay provisioning — 117 GB and several billed minutes — three
    # times over for work a single pod does. Local runs open nothing.
    from content_machine.remote import gpu_session

    with gpu_session():
        if stills_needed_for_scenes(motion_mode):
            generate_all_images(project_dir, force=force, motion_mode=motion_mode)
        elif motion_enabled(motion_mode):
            # One batch for every image this run needs. Clips render from the
            # character plates and a prompt, so per-scene stills would be ~10.5 min
            # each of dead work — but the plates and the thumbnail both still come
            # from the image backend, and putting them through together is one model
            # load instead of two. That is what the phase split is for.
            print(
                "--- generate-plates + locations + thumbnail (one image batch) ---",
                flush=True,
            )
            from content_machine.plates import generate_plates
            from content_machine.thumbnail_generator import (
                build_thumbnail_job,
                finish_thumbnail,
                thumbnail_image_path,
                thumbnail_render_path,
            )

            extra: list = []
            if force or not thumbnail_image_path(project_dir).exists():
                extra = [(build_thumbnail_job(project_dir), thumbnail_render_path(project_dir))]
            generate_plates(project_dir, force=force, extra=extra)
            if extra:
                finish_thumbnail(project_dir)
        else:
            print("--- generate-thumbnail ---", flush=True)
            from content_machine.thumbnail_generator import generate_thumbnail

            generate_thumbnail(project_dir, force=force)

        if motion_enabled(motion_mode):
            # Clips come before the mix: their foley is a third input to it.
            generate_clips_for_project(project_dir, force=force)
        if music_enabled():
            print("--- generate-music ---", flush=True)
            generate_music_for_project(project_dir, force=force)
    print("--- assemble ---", flush=True)
    video_path = assemble_video(
        project_dir,
        motion_mode=motion_mode,
        output_name=output_name,
    )
    print(f"=== pipeline complete → {video_path} ===", flush=True)
    return video_path


def run_benchmark(
    project_dir: Path,
    scenes: int = 5,
    force: bool = False,
    images_only: bool = False,
    assemble_only: bool = False,
) -> None:
    motion_modes = [MOTION_MODE]  # scene-still only

    if not assemble_only:
        align_project(project_dir, force=force)
        ensure_project_style(project_dir, force=force, unload_after=False)
        plan_characters_from_script(project_dir, force=force, unload_after=False)
        plan_scenes(project_dir, max_scenes=scenes, force=force, unload_after=False)
        unload_llm_models()

    if not assemble_only:
        for mode in motion_modes:
            print(f"=== Generating images: {mode} ===", flush=True)
            entries: list[BenchmarkEntry] = []
            generate_images(
                project_dir,
                motion_mode=mode,
                force=force,
                benchmark=entries,
            )
            for e in entries:
                e.motion_mode = mode
            if entries:
                log_run(project_dir, f"{mode}_images", "images", entries)

    if images_only:
        print(summarize(project_dir))
        return

    print("=== Assembling videos ===", flush=True)
    for mode in motion_modes:
        out_name = f"output_{mode}.mp4"
        assemble_video(
            project_dir,
            motion_mode=mode,
            output_name=out_name,
        )
        print(f"Assembled {out_name}", flush=True)
        log_run(project_dir, mode, out_name, [])

    print(summarize(project_dir))


def init_sample_benchmark(
    dest: Path | None = None,
    max_sentences: int = 5,
) -> Path:
    """Create a trimmed benchmark project from repo sample/."""
    from content_machine.audio_utils import get_audio_duration, trim_audio
    from content_machine.timing import estimate_speech_duration

    dest = dest or repo_root() / "projects" / "sample-benchmark"
    dest.mkdir(parents=True, exist_ok=True)

    sample_script = repo_root() / "sample" / "script.txt"
    sentences = split_sentences(sample_script.read_text())[:max_sentences]
    trimmed = " ".join(sentences)
    (dest / "script.txt").write_text(trimmed)

    audio_src = repo_root() / "sample" / "audio.ogg"
    if audio_src.exists():
        align_cfg = load_config().get("alignment", {})
        wpm = align_cfg.get("words_per_minute", 150.0)
        word_count = sum(max(1, len(s.split())) for s in sentences)
        estimated = estimate_speech_duration(word_count, wpm) * 1.1
        full_duration = get_audio_duration(audio_src)
        if full_duration > estimated * 1.5:
            trim_audio(audio_src, estimated, dest / "audio.ogg")
        else:
            shutil.copy2(audio_src, dest / "audio.ogg")

    sample_brief = repo_root() / "sample" / "style_brief.txt"
    if sample_brief.exists():
        shutil.copy2(sample_brief, dest / "style_brief.txt")
    return dest
