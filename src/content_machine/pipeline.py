from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from content_machine.align import align_script_to_whisper
from content_machine.characters import plan_characters_from_script
from content_machine.image_client import get_image_client, resolve_image_backend
from content_machine.config import default_motion_mode, load_config, repo_root
from content_machine.llm_client import unload_llm_models
from content_machine.models import AlignedTiming, BenchmarkEntry, ImageJob, WhisperRaw
from content_machine.style_planner import ensure_project_style
from content_machine.voice_planner import ensure_project_voice
from content_machine.project_style import load_project_style
from content_machine.voice_client import QwenTtsClient
from content_machine.prompt_builder import (
    MOTION_MODE,
    build_image_jobs,
    resolve_negative_prompt,
    select_job,
    update_image_manifest_entry,
    write_image_manifest,
)
from content_machine.scene_planner import plan_scenes
from content_machine.description_planner import plan_description
from content_machine.thumbnail_planner import plan_thumbnail
from content_machine.title_planner import plan_title
from content_machine.transcribe import find_audio, split_sentences, transcribe_audio
from content_machine.video.benchmark import log_run, summarize
from content_machine.video_assembler import assemble_video, images_dir_for


def align_project(project_dir: Path, force: bool = False, proportional: bool = False) -> AlignedTiming:
    script = project_dir / "script.txt"
    if not script.exists():
        raise FileNotFoundError(f"Missing {script}")
    audio = find_audio(project_dir)
    whisper_path = project_dir / "whisper_raw.json"
    aligned_path = project_dir / "aligned_timing.json"

    if not force and aligned_path.exists():
        print(f"Skipping align (exists): {aligned_path}", flush=True)
        return AlignedTiming.model_validate_json(aligned_path.read_text())

    if proportional:
        from content_machine.align import align_script_proportional

        print("Aligning with proportional word-count timing...", flush=True)
        result = align_script_proportional(script, audio, aligned_path)
        print(f"Align complete: {aligned_path}", flush=True)
        return result

    if force or not whisper_path.exists():
        print(f"Transcribing audio with Whisper: {audio.name}...", flush=True)
        raw = transcribe_audio(audio, whisper_path)
        print(f"Whisper done → {whisper_path}", flush=True)
    else:
        print(f"Reusing existing Whisper transcript: {whisper_path}", flush=True)
        raw = WhisperRaw.model_validate_json(whisper_path.read_text())
    print("Aligning script to Whisper timings...", flush=True)
    from content_machine.audio_utils import get_audio_duration

    audio_duration = get_audio_duration(audio)
    result = align_script_to_whisper(
        script, raw, aligned_path, audio_duration=audio_duration
    )
    print(f"Align complete: {aligned_path}", flush=True)
    return result


def generate_images(
    project_dir: Path,
    motion_mode: str | None = None,
    force: bool = False,
    benchmark: list[BenchmarkEntry] | None = None,
) -> list[Path]:
    from content_machine.models import SceneManifest

    motion_mode = motion_mode or default_motion_mode()
    backend_name = resolve_image_backend()
    manifest = SceneManifest.model_validate_json(
        (project_dir / "scene_manifest.json").read_text()
    )
    jobs = build_image_jobs(project_dir, manifest)

    client = get_image_client()
    if not client.health_check():
        raise RuntimeError("ComfyUI is not reachable. Start ComfyUI before generate-images.")

    print(
        f"=== generate-images ({backend_name}, {motion_mode}, {len(jobs)} jobs) ===",
        flush=True,
    )
    images_dir = images_dir_for(project_dir)
    paths = client.generate_images_batch(
        jobs, images_dir, force=force, benchmark=benchmark, project_dir=project_dir
    )
    write_image_manifest(project_dir, motion_mode, jobs, paths)
    return paths


def _build_image_jobs(project_dir: Path) -> list[ImageJob]:
    from content_machine.models import SceneManifest

    manifest = SceneManifest.model_validate_json(
        (project_dir / "scene_manifest.json").read_text()
    )
    return build_image_jobs(project_dir, manifest)


def list_image_jobs(
    project_dir: Path,
    motion_mode: str | None = None,
) -> list[ImageJob]:
    """All image jobs in scene order (for listing / single-scene testing)."""
    del motion_mode
    return _build_image_jobs(project_dir)


def show_image_prompt(
    project_dir: Path,
    image_name: str,
    motion_mode: str | None = None,
) -> tuple[ImageJob, str]:
    """Resolve one scene and return (job, negative_prompt) WITHOUT generating anything."""
    from content_machine.project_style import load_project_style

    del motion_mode
    jobs = _build_image_jobs(project_dir)
    job = select_job(jobs, image_name)
    negative = job.negative_prompt or resolve_negative_prompt(load_project_style(project_dir))
    return job, negative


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
    for name in ("audio.mp3", "audio.wav", "audio.ogg", "audio.m4a"):
        path = project_dir / name
        if path.exists():
            return path
    return None


def generate_voice_for_project(
    project_dir: Path,
    force: bool = False,
    seed: int | None = None,
) -> Path:
    """Synthesize narration audio from script.txt via multi-voice dialogue turns.

    Auto-plans ``dialogue_script.json`` when missing. When ``voice samples/``
    has male/female clips, casts unique gendered refs into ``voices/``; otherwise
    Narrator uses ``voices/voice_ref.*`` / ``voice.yaml`` and quoted speakers use
    ``voices/<slug>/`` (user ref or auto VoiceDesign).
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

    dest = project_dir / "audio.mp3"
    existing = existing_audio(project_dir)
    if existing is not None and not force:
        print(f"Skipping generate-voice (audio exists): {existing}", flush=True)
        return existing

    script_path = project_dir / "script.txt"
    if not script_path.exists():
        raise FileNotFoundError(f"Missing {script_path}")
    script = script_path.read_text().strip()
    if not script:
        raise RuntimeError(f"{script_path} is empty.")

    # Keep LLM loaded for dialogue → gender cast → optional character voice plan.
    dialogue = ensure_dialogue_script(project_dir, force=False, unload_after=False)
    turns_raw = dialogue.get("turns") or []
    if not turns_raw:
        raise RuntimeError("dialogue_script.json has no turns.")

    speakers = unique_speakers(turns_raw)
    print(
        f"Resolving voices for {len(speakers)} speaker(s): {speakers}",
        flush=True,
    )
    try:
        if ensure_voice_sample_cast(project_dir, speakers, script):
            print("Using gendered voice-sample cast from voice samples/", flush=True)
        voice_by_key: dict[str, Any] = {}
        for sp in speakers:
            sv = resolve_speaker_voice(
                project_dir,
                sp,
                script=script,
                seed_override=seed if sp.lower() == NARRATOR_SPEAKER.lower() else None,
                unload_llm_after_plan=False,
            )
            voice_by_key[sp.lower()] = sv
    finally:
        unload_llm_models()

    client = QwenTtsClient()
    try:
        model_path = client.model_path()
    except (RuntimeError, FileNotFoundError) as exc:
        raise RuntimeError(
            f"TTS model unavailable ({exc}). Set tts.model_path in config/default.yaml."
        ) from exc
    if not client.health_check():
        raise RuntimeError(
            f"TTS model not found at {model_path}. "
            "Set tts.model_path in config/default.yaml."
        )

    turn_jobs: list[dict] = []
    for turn in turns_raw:
        sp = str(turn.get("speaker") or NARRATOR_SPEAKER)
        sv = voice_by_key[sp.lower()]
        turn_jobs.append(
            {
                "speaker": sv.speaker,
                "text": turn["text"],
                "ref_cache_dir": sv.ref_cache_dir,
                "instruct": sv.instruct,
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
    print(f"Wrote {path} ({elapsed:.1f}s)", flush=True)
    return path


def initialize_project(project_dir: Path, force: bool = False) -> None:
    """Load the LLM once for plan-style + plan-voice (skips existing outputs)."""
    print("=== initialize-project (LLM: style + voice) ===", flush=True)
    try:
        print("--- plan-style ---", flush=True)
        ensure_project_style(project_dir, force=force, unload_after=False)
        print("--- plan-voice ---", flush=True)
        ensure_project_voice(project_dir, force=force, unload_after=False)
    finally:
        unload_llm_models()
    print("=== initialize-project complete ===", flush=True)


def prepare_project(
    project_dir: Path,
    force: bool = False,
    max_scenes: int | None = None,
) -> None:
    """Load the LLM once for characters, scenes, title, description, thumbnail plan."""
    print(
        "=== prepare-project (LLM: characters + scenes + publish plans) ===",
        flush=True,
    )
    try:
        print("--- plan-characters ---", flush=True)
        plan_characters_from_script(project_dir, force=force, unload_after=False)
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
    finally:
        unload_llm_models()
    print("=== prepare-project complete ===", flush=True)


def generate_all_images(
    project_dir: Path,
    force: bool = False,
    motion_mode: str | None = None,
) -> tuple[list[Path], Path]:
    """Generate scene stills + thumbnail via CLIP → diffusion → VAE phases."""
    from content_machine.models import SceneManifest
    from content_machine.thumbnail_generator import (
        build_thumbnail_job,
        thumbnail_image_path,
    )
    from content_machine.thumbnail_planner import thumbnail_plan_path

    motion_mode = motion_mode or default_motion_mode()
    backend_name = resolve_image_backend()
    if not thumbnail_plan_path(project_dir).exists():
        raise FileNotFoundError(
            f"Missing {thumbnail_plan_path(project_dir)}. Run plan-thumbnail first."
        )

    manifest = SceneManifest.model_validate_json(
        (project_dir / "scene_manifest.json").read_text()
    )
    scene_jobs = build_image_jobs(project_dir, manifest)
    thumb_job = build_thumbnail_job(project_dir)
    jobs = [*scene_jobs, thumb_job]
    thumb_dest = thumbnail_image_path(project_dir)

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
    paths = client.generate_images_batch(
        jobs,
        images_dir,
        force=force,
        project_dir=project_dir,
        dest_overrides={"thumbnail": thumb_dest},
    )
    scene_paths = paths[:-1]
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
    output_name: str = "output.mp4",
) -> Path:
    motion_mode = motion_mode or default_motion_mode()
    backend_name = resolve_image_backend()
    print(f"=== pipeline start ({motion_mode}, images={backend_name}) ===", flush=True)
    initialize_project(project_dir, force=force)
    print("--- generate-voice ---", flush=True)
    generate_voice_for_project(project_dir, force=force)
    print("--- align ---", flush=True)
    align_project(project_dir, force=force)
    prepare_project(project_dir, force=force, max_scenes=max_scenes)
    generate_all_images(project_dir, force=force, motion_mode=motion_mode)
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
    motion_modes: list[str] | None = None,
    force: bool = False,
    images_only: bool = False,
    assemble_only: bool = False,
) -> None:
    cfg = load_config()["benchmark"]
    motion_modes = motion_modes or cfg.get("default_motion_modes", [MOTION_MODE])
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
