from __future__ import annotations

from functools import wraps
from pathlib import Path
from typing import Any, Callable, TypeVar

import click

from content_machine.characters import plan_characters_from_script
from content_machine.config import default_motion_mode
from content_machine.prompt_builder import MOTION_MODE
from content_machine.pipeline import (
    align_project,
    assemble_video,
    generate_all_images,
    generate_images,
    generate_voice_for_project,
    init_sample_benchmark,
    initialize_project,
    list_image_jobs,
    prepare_project,
    regenerate_image,
    run_benchmark,
    run_pipeline,
    show_image_prompt,
)
from content_machine.project_log import log_artifact, project_logging
from content_machine.project_cleanup import cleanup_project
from content_machine.style_planner import plan_style_from_brief
from content_machine.voice_planner import plan_voice_from_brief
from content_machine.thumbnail_generator import generate_thumbnail
from content_machine.thumbnail_planner import plan_thumbnail
from content_machine.title_planner import plan_title
from content_machine.description_planner import plan_description
from content_machine.scene_planner import plan_scenes, regenerate_scene_prompt
from content_machine.script_preview import preview_script_duration
from content_machine.video.benchmark import summarize
from content_machine.wattpad import write_wattpad_script
from content_machine.youtube_upload import upload_project

MOTION_MODES = [MOTION_MODE]

F = TypeVar("F", bound=Callable[..., Any])


def _with_project_log(stage: str) -> Callable[[F], F]:
    """Wrap a Click command so project_dir activity is logged under logs/."""

    def decorator(fn: F) -> F:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            project_dir = kwargs.get("project_dir")
            if project_dir is None and args:
                project_dir = args[0] if isinstance(args[0], Path) else None
            if project_dir is None:
                return fn(*args, **kwargs)
            with project_logging(Path(project_dir), stage) as session:
                result = fn(*args, **kwargs)
                click.echo(f"Log: {session}", err=True)
                return result

        return wrapper  # type: ignore[return-value]

    return decorator


@click.group()
def main() -> None:
    """YouTube video creation pipeline."""


@main.command()
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--proportional",
    is_flag=True,
    help="Manual alternate mode: estimate timing from word count instead of Whisper",
)
@click.option("--force", is_flag=True)
@_with_project_log("align")
def align(project_dir: Path, proportional: bool, force: bool) -> None:
    """Align script timing with Whisper (default) or proportional word-count mode."""
    align_project(project_dir, force=force, proportional=proportional)
    log_artifact(project_dir / "aligned_timing.json")
    click.echo(f"Wrote {project_dir / 'aligned_timing.json'}")


@main.command("preview-duration")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
def preview_duration_cmd(project_dir: Path) -> None:
    """Estimate script narration duration from word count (no alignment output)."""
    info = preview_script_duration(project_dir)
    click.echo(
        f"Words: {info['word_count']} @ {info['words_per_minute']} wpm → "
        f"~{info['estimated_seconds']}s ({info['estimated_minutes']} min), "
        f"{info['sentence_count']} sentences"
    )


@main.command("fetch-wattpad")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("url")
@click.option(
    "--out",
    "output_name",
    default="script.txt",
    show_default=True,
    help="Filename under the project dir (e.g. script.txt or next_script.txt)",
)
@_with_project_log("fetch-wattpad")
def fetch_wattpad_cmd(project_dir: Path, url: str, output_name: str) -> None:
    """Download a Wattpad chapter into the project as narration text.

    Paste a chapter/part URL (not only the story hub). Multi-page chapters are
    fetched automatically.
    """
    path = write_wattpad_script(project_dir, url, output_name=output_name)
    log_artifact(path)
    click.echo(f"Wrote {path}")


@main.command("initialize-project")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Redo plan-style and plan-voice even if outputs exist")
@_with_project_log("initialize-project")
def initialize_project_cmd(project_dir: Path, force: bool) -> None:
    """Load the LLM once: plan-style + plan-voice (skips existing outputs)."""
    initialize_project(project_dir, force=force)
    log_artifact(project_dir / "style.yaml")
    log_artifact(project_dir / "voice.yaml")
    click.echo(f"Initialized style + voice for {project_dir}")


@main.command("prepare-project")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--max-scenes", type=int, default=None)
@click.option("--force", is_flag=True, help="Redo all prepare stages even if outputs exist")
@_with_project_log("prepare-project")
def prepare_project_cmd(
    project_dir: Path,
    max_scenes: int | None,
    force: bool,
) -> None:
    """Load the LLM once: characters, scenes, title, description, thumbnail plan."""
    prepare_project(project_dir, force=force, max_scenes=max_scenes)
    log_artifact(project_dir / "scene_manifest.json")
    log_artifact(project_dir / "title.txt")
    log_artifact(project_dir / "description.txt")
    log_artifact(project_dir / "thumbnail_plan.json")
    click.echo(f"Prepared characters / scenes / publish plans for {project_dir}")


@main.command("generate-all-images")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate scene stills and thumbnail even if they exist")
@_with_project_log("generate-all-images")
def generate_all_images_cmd(project_dir: Path, force: bool) -> None:
    """Generate scene stills, then thumbnail.png (ComfyUI stays warm)."""
    scene_paths, thumb_path = generate_all_images(
        project_dir,
        force=force,
        motion_mode=default_motion_mode(),
    )
    log_artifact(thumb_path)
    click.echo(f"Generated {len(scene_paths)} scene images + {thumb_path.name}")


@main.command("plan-style")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--brief",
    default=None,
    help="Inline style brief (default: read projects/.../style_brief.txt)",
)
@click.option("--force", is_flag=True, help="Regenerate style.yaml from the brief")
@_with_project_log("plan-style")
def plan_style_cmd(
    project_dir: Path,
    brief: str | None,
    force: bool,
) -> None:
    """Expand style_brief.txt into a detailed project style.yaml via LLM."""
    style = plan_style_from_brief(
        project_dir,
        brief=brief,
        force=force,
    )
    log_artifact(project_dir / "style.yaml", note=f"style name={style.get('name')}")
    click.echo(
        f"Wrote {project_dir / 'style.yaml'} (name={style.get('name')})"
    )


@main.command("plan-voice")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--brief",
    default=None,
    help="Inline voice brief (default: read projects/.../voice_brief.txt)",
)
@click.option("--force", is_flag=True, help="Regenerate voice.yaml from the brief")
@_with_project_log("plan-voice")
def plan_voice_cmd(
    project_dir: Path,
    brief: str | None,
    force: bool,
) -> None:
    """Expand voice_brief.txt into voice.yaml (Qwen3-TTS instruct) via LLM."""
    voice = plan_voice_from_brief(project_dir, brief=brief, force=force)
    log_artifact(project_dir / "voice.yaml", note=f"voice name={voice.get('name')}")
    click.echo(f"Wrote {project_dir / 'voice.yaml'} (name={voice.get('name')})")
    click.echo(f"Instruct: {voice.get('instruct')}")


@main.command("plan-dialogue")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate dialogue_script.json from script")
@_with_project_log("plan-dialogue")
def plan_dialogue_cmd(project_dir: Path, force: bool) -> None:
    """Segment script into Narrator + quoted-dialogue turns for multi-voice TTS."""
    from content_machine.dialogue_planner import plan_dialogue

    plan = plan_dialogue(project_dir, force=force)
    turns = plan.get("turns") or []
    speakers = sorted({t.get("speaker", "?") for t in turns})
    log_artifact(
        project_dir / "dialogue_script.json",
        note=f"{len(turns)} turns, speakers={speakers}",
    )
    click.echo(f"Wrote {project_dir / 'dialogue_script.json'} ({len(turns)} turns)")
    for t in turns[:12]:
        preview = " ".join(str(t.get("text", "")).split())[:72]
        click.echo(f"  [{t.get('speaker')}] {preview}")
    if len(turns) > 12:
        click.echo(f"  … +{len(turns) - 12} more")


@main.command("generate-voice")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate audio.mp3 even if audio already exists")
@click.option("--seed", type=int, default=None, help="Override voice seed from voice.yaml")
@_with_project_log("generate-voice")
def generate_voice_cmd(
    project_dir: Path,
    force: bool,
    seed: int | None,
) -> None:
    """Synthesize narration from script.txt via Qwen3-TTS.

    Auto-plans dialogue_script.json when missing, then synthesizes per speaker
    turn (Narrator + quoted dialogue). Prefers gendered clips from
    voice samples/{male,female}/ (unique cast → voices/cast.yaml + voice_ref.*);
    otherwise uses per-speaker voice_ref.* or VoiceDesign. --force regenerates
    audio.mp3 and keeps cast/voice_ref intact.
    """
    path = generate_voice_for_project(project_dir, force=force, seed=seed)
    log_artifact(path)
    click.echo(f"Wrote {path}")


@main.command("plan-characters")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate character YAML files from script")
@_with_project_log("plan-characters")
def plan_characters_cmd(project_dir: Path, force: bool) -> None:
    """Extract characters from script.txt into project/characters/*.yaml."""
    chars = plan_characters_from_script(project_dir, force=force)
    for path in sorted((project_dir / "characters").glob("*.yaml")):
        log_artifact(path)
    click.echo(f"Planned {len(chars)} characters in {project_dir / 'characters'}")


@main.command("plan-scenes")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--max-scenes", type=int, default=None)
@click.option("--force", is_flag=True)
@_with_project_log("plan-scenes")
def plan_scenes_cmd(project_dir: Path, max_scenes: int | None, force: bool) -> None:
    """Plan visual scenes + image prompts (see comfyui.image_backend in config)."""
    manifest = plan_scenes(project_dir, max_scenes=max_scenes, force=force)
    log_artifact(
        project_dir / "scene_manifest.json",
        note=f"{len(manifest.scenes)} scenes",
    )
    click.echo(f"Planned {len(manifest.scenes)} scenes -> {project_dir / 'scene_manifest.json'}")


@main.command("plan")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--max-scenes", type=int, default=None)
@click.option("--force", is_flag=True)
@click.pass_context
def plan_alias_cmd(
    ctx: click.Context,
    project_dir: Path,
    max_scenes: int | None,
    force: bool,
) -> None:
    """Alias for plan-scenes."""
    ctx.invoke(plan_scenes_cmd, project_dir=project_dir, max_scenes=max_scenes, force=force)


@main.command("generate-images")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate scene images even if they exist")
@_with_project_log("generate-images")
def generate_images_cmd(
    project_dir: Path,
    force: bool,
) -> None:
    """Generate one still per scene into images/ (backend from config)."""
    paths = generate_images(
        project_dir,
        motion_mode=default_motion_mode(),
        force=force,
    )
    click.echo(f"Generated {len(paths)} images")


@main.command("regenerate-image")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("image_name")
@click.option("--seed", type=int, default=None, help="Override the generation seed")
@_with_project_log("regenerate-image")
def regenerate_image_cmd(
    project_dir: Path,
    image_name: str,
    seed: int | None,
) -> None:
    """Regenerate a single scene image by #index (see list-scenes) or filename prefix."""
    path = regenerate_image(
        project_dir,
        image_name,
        motion_mode=default_motion_mode(),
        seed=seed,
    )
    log_artifact(path)
    click.echo(f"Wrote {path}")


@main.command("regenerate-scene-prompt")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("scene_name")
@click.option(
    "--note",
    default=None,
    help="Revision feedback for the LLM (e.g. anatomy issues from the last image)",
)
@click.option(
    "--generate",
    "also_generate",
    is_flag=True,
    help="Also regenerate the scene image after updating the prompt",
)
@click.option("--seed", type=int, default=None, help="Override image seed (with --generate)")
@_with_project_log("regenerate-scene-prompt")
def regenerate_scene_prompt_cmd(
    project_dir: Path,
    scene_name: str,
    note: str | None,
    also_generate: bool,
    seed: int | None,
) -> None:
    """Re-LLM the Z-Image prompt for ONE scene (keeps timings/boundaries).

    SCENE_NAME: #9, 9, or scene_008 (same selectors as regenerate-image).
    """
    scene = regenerate_scene_prompt(project_dir, scene_name, note=note)
    log_artifact(
        project_dir / "scene_manifest.json",
        note=f"scene {scene.id} prompt refreshed",
    )
    click.echo(f"Updated scene {scene.id} positive_prompt ({len(scene.positive_prompt)} chars)")
    click.echo(f"NEGATIVE: {scene.negative_prompt}")
    click.echo("--- POSITIVE ---")
    click.echo(scene.positive_prompt)
    if also_generate:
        # Prefer stable filename so we hit the right PNG even if list order shifts.
        from content_machine.timing import scene_image_basename

        path = regenerate_image(
            project_dir,
            scene_image_basename(scene.id),
            motion_mode=default_motion_mode(),
            seed=seed,
        )
        log_artifact(path)
        click.echo(f"Wrote {path}")


@main.command("list-scenes")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
def list_scenes_cmd(project_dir: Path) -> None:
    """List every scene image job (with #index) so you can test single scenes."""
    from content_machine.models import SceneManifest

    jobs = list_image_jobs(project_dir)
    if not jobs:
        click.echo("No scenes found. Run plan-scenes first.")
        return
    cues: dict[int, str] = {}
    manifest_path = project_dir / "scene_manifest.json"
    if manifest_path.exists():
        sm = SceneManifest.model_validate_json(manifest_path.read_text())
        cues = {s.id: s.cue_text for s in sm.scenes}
    for i, job in enumerate(jobs, start=1):
        loc = f"scene {job.scene_id}"
        span = f"{job.start:6.2f}-{job.end:6.2f}s"
        cue = cues.get(job.scene_id, "")
        cue_bit = f'  cue="{cue}"' if cue else ""
        click.echo(f"#{i:<3} [{span}] {loc:<18} {job.filename}{cue_bit}")
    click.echo(f"\n{len(jobs)} scenes. Inspect one: show-prompt {project_dir} '#N'")


@main.command("list-beats")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.pass_context
def list_beats_alias(ctx: click.Context, project_dir: Path) -> None:
    """Alias for list-scenes (beats were removed)."""
    ctx.invoke(list_scenes_cmd, project_dir=project_dir)


@main.command("show-prompt")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("image_name")
def show_prompt_cmd(project_dir: Path, image_name: str) -> None:
    """Print the resolved positive + negative prompt for one scene (no generation)."""
    job, negative = show_image_prompt(project_dir, image_name)
    click.echo(f"=== {job.filename} ({len(job.prompt)} chars) ===\n")
    click.echo("POSITIVE:")
    click.echo(job.prompt)
    click.echo("\nNEGATIVE:")
    click.echo(negative)


@main.command("plan-title")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate title from script")
@_with_project_log("plan-title")
def plan_title_cmd(project_dir: Path, force: bool) -> None:
    """LLM pass: catchy YouTube title from script.txt."""
    plan = plan_title(project_dir, force=force)
    log_artifact(project_dir / "title.txt", note=plan.title)
    click.echo(f"Title: {plan.title}")
    click.echo(f"Wrote {project_dir / 'title.txt'}")


@main.command("plan-description")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate description from script")
@_with_project_log("plan-description")
def plan_description_cmd(project_dir: Path, force: bool) -> None:
    """LLM pass: YouTube description + hashtags (chapters from LLM story beats)."""
    plan = plan_description(project_dir, force=force)
    log_artifact(
        project_dir / "description.txt",
        note=f"{len(plan.description)} chars, {len(plan.hashtags)} hashtags",
    )
    click.echo(plan.description)
    click.echo(f"Wrote {project_dir / 'description.txt'}")


@main.command("plan-thumbnail")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate thumbnail plan from script")
@_with_project_log("plan-thumbnail")
def plan_thumbnail_cmd(project_dir: Path, force: bool) -> None:
    """LLM pass: thumbnail overlay text + image prompt (run plan-title first)."""
    plan = plan_thumbnail(project_dir, force=force)
    log_artifact(
        project_dir / "thumbnail_plan.json",
        note=f"overlay={plan.overlay_text!r}",
    )
    click.echo(
        f"Overlay: {plan.overlay_text!r} -> {project_dir / 'thumbnail_plan.json'}"
    )


@main.command("generate-thumbnail")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate thumbnail.png even if it exists")
@click.option("--seed", type=int, default=None, help="Override thumbnail seed (also updates thumbnail_plan.json)")
@_with_project_log("generate-thumbnail")
def generate_thumbnail_cmd(
    project_dir: Path,
    force: bool,
    seed: int | None,
) -> None:
    """Generate thumbnail.png via ComfyUI from thumbnail_plan.json."""
    path = generate_thumbnail(project_dir, force=force, seed=seed)
    log_artifact(path)
    click.echo(f"Wrote {path}")


@main.command()
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--output", "output_name", default="output.mp4", help="Video filename under the project dir")
@click.option(
    "--reauth",
    is_flag=True,
    help="Force a fresh browser OAuth login (rewrites secrets/youtube_token.json)",
)
def upload(
    project_dir: Path,
    output_name: str,
    reauth: bool,
) -> None:
    """Upload output.mp4 + title/description/thumbnail to YouTube as PUBLIC.

    Separate from `run` so you can review artifacts first. Requires:
      pip install -e '.[youtube]'
      secrets/client_secret.json  (Desktop OAuth client from Google Cloud)
    First run opens a browser; later runs reuse secrets/youtube_token.json.

    Does not delete project files — use `cleanup-project` when you are done.
    """
    with project_logging(project_dir, "upload") as session:
        result = upload_project(
            project_dir,
            output_name=output_name,
            force_reauth=reauth,
        )
        log_artifact(project_dir / "youtube_upload.json", note=result.url)
        click.echo(f"Public: {result.url}")
        click.echo(f"Log: {session}", err=True)


@main.command("cleanup-project")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
def cleanup_project_cmd(project_dir: Path) -> None:
    """Remove generated artifacts; keep script, style, voice briefs/yaml, and voices/."""
    removed = cleanup_project(project_dir)
    if not removed:
        click.echo("Nothing to clean.")
        return
    click.echo(f"Removed: {', '.join(removed)}")
    click.echo("Kept: script.txt, style.yaml, style_brief.txt, voice.yaml, voice_brief.txt, voices/")


@main.command()
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--output", "output_name", default="output.mp4")
@_with_project_log("assemble")
def assemble(project_dir: Path, output_name: str) -> None:
    """Assemble final video with audio."""
    out = assemble_video(
        project_dir,
        motion_mode=default_motion_mode(),
        output_name=output_name,
    )
    log_artifact(out)
    click.echo(f"Wrote {out}")


@main.command()
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--max-scenes", type=int, default=None)
@click.option("--force", is_flag=True)
@_with_project_log("run")
def run(
    project_dir: Path,
    max_scenes: int | None,
    force: bool,
) -> None:
    """Run full pipeline."""
    out = run_pipeline(
        project_dir,
        motion_mode=default_motion_mode(),
        max_scenes=max_scenes,
        force=force,
    )
    log_artifact(out)
    click.echo(f"Wrote {out}")


@main.command()
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--scenes", type=int, default=5)
@click.option("--force", is_flag=True)
@click.option("--images-only", is_flag=True, help="Generate images, no assembly")
@click.option("--assemble-only", is_flag=True, help="Assemble only (images must exist)")
@_with_project_log("benchmark")
def benchmark(
    project_dir: Path,
    scenes: int,
    force: bool,
    images_only: bool,
    assemble_only: bool,
) -> None:
    """Run benchmark: generate scene stills, then assemble."""
    run_benchmark(
        project_dir,
        scenes=scenes,
        motion_modes=[MOTION_MODE],
        force=force,
        images_only=images_only,
        assemble_only=assemble_only,
    )
    click.echo(summarize(project_dir))


@main.command("init-sample-benchmark")
@click.option("--dest", type=click.Path(path_type=Path), default=None)
@click.option("--max-sentences", type=int, default=5)
def init_sample_benchmark_cmd(dest: Path | None, max_sentences: int) -> None:
    """Create trimmed benchmark project from sample/."""
    path = init_sample_benchmark(dest, max_sentences=max_sentences)
    click.echo(f"Initialized benchmark project at {path}")


if __name__ == "__main__":
    main()
