from __future__ import annotations

from functools import wraps
from pathlib import Path
from typing import Any, Callable, TypeVar

import click

from content_machine import paths
from content_machine.characters import plan_characters_from_script
from content_machine.config import default_motion_mode
from content_machine.plates import generate_plates, plates_dir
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
from content_machine.project_log import (
    log_artifact,
    project_logging,
    set_debug_logging,
)
from content_machine.profiles import bind_project_profile
from content_machine.profiles import format_listing as format_profile_listing
from content_machine.project_cleanup import KEEP_FILES, cleanup_project
from content_machine.style_planner import plan_style_from_brief
from content_machine.style_templates import format_listing
from content_machine.music_client import generate_music
from content_machine.music_mixer import build_soundtrack
from content_machine.music_planner import plan_music
from content_machine.thumbnail_generator import generate_thumbnail
from content_machine.thumbnail_planner import plan_thumbnail
from content_machine.title_planner import plan_title
from content_machine.description_planner import plan_description
from content_machine.scene_planner import plan_scenes, regenerate_scene_prompt
from content_machine.script_preview import preview_script_duration
from content_machine.wattpad import write_wattpad_script
from content_machine.youtube_upload import upload_project

F = TypeVar("F", bound=Callable[..., Any])


def _target_option(fn: F) -> F:
    """``--target`` for commands that render.

    Sits beside ``--profile`` because the two are the same kind of decision:
    profile is what shape the video is, target is what quality it may ask for.
    """
    return click.option(
        "--target",
        default=None,
        help=(
            "Where this runs and what quality it may ask for "
            "(see list-targets). local is this machine; remote rents a GPU."
        ),
    )(fn)


def _profile_option(fn: F) -> F:
    """``--profile`` for commands whose output shape depends on it."""
    return click.option(
        "--profile",
        default=None,
        help=(
            "Output profile (see list-profiles). Stored in the project's "
            "profile.txt so later stages match."
        ),
    )(fn)


def _with_project_log(stage: str) -> Callable[[F], F]:
    """Wrap a Click command so project_dir activity is logged under logs/.

    Also resolves the output profile for the run: ``--profile`` is consumed here
    rather than by the command body, so every logged command renders through the
    right aspect whether or not it declares the flag.
    """

    def decorator(fn: F) -> F:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            target_override = kwargs.pop("target", None)
            if target_override:
                from content_machine.targets import set_active_target

                target = set_active_target(target_override)
                click.echo(f"Target: {target.name} ({target.label})", err=True)
            profile_override = kwargs.pop("profile", None)
            project_dir = kwargs.get("project_dir")
            if project_dir is None and args:
                project_dir = args[0] if isinstance(args[0], Path) else None
            profile = bind_project_profile(
                Path(project_dir) if project_dir is not None else None,
                profile_override,
            )
            if profile_override:
                click.echo(f"Profile: {profile.name} ({profile.resolution})", err=True)
            if project_dir is None:
                return fn(*args, **kwargs)
            paths.ensure_project(project_dir)
            with project_logging(Path(project_dir), stage) as session:
                result = fn(*args, **kwargs)
                click.echo(f"Log: {session}", err=True)
                return result

        return wrapper  # type: ignore[return-value]

    return decorator


@click.group()
@click.option(
    "--debug",
    is_flag=True,
    help="Verbose logging: full LLM payloads, image prompts, and token streams",
)
@click.pass_context
def main(ctx: click.Context, debug: bool) -> None:
    """YouTube video creation pipeline."""
    ctx.ensure_object(dict)
    ctx.obj["debug"] = debug
    set_debug_logging(debug)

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
    log_artifact(paths.aligned(project_dir))
    click.echo(f"Wrote {paths.aligned(project_dir)}")


@main.command("preview-duration")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
def preview_duration_cmd(project_dir: Path) -> None:
    """Estimate video length, wall-clock time and GPU cost from the script."""
    from content_machine.estimate import estimate_run

    info = preview_script_duration(project_dir)
    est = estimate_run(int(info["word_count"]))
    click.echo(f"{info['sentence_count']} sentences")
    for line in est.lines():
        click.echo(line)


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
@click.option("--force", is_flag=True, help="Redo plan-style even if style.yaml exists")
@click.option(
    "--style",
    "template",
    default=None,
    help="Style template slug from styles/ (see list-styles); overrides config",
)
@_with_project_log("initialize-project")
def initialize_project_cmd(project_dir: Path, force: bool, template: str | None) -> None:
    """Load the LLM once: plan-style (skips existing outputs)."""
    initialize_project(project_dir, force=force, template=template)
    log_artifact(paths.style(project_dir))
    click.echo(f"Initialized style for {project_dir}")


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
    log_artifact(paths.scenes(project_dir))
    log_artifact(paths.title_text(project_dir))
    log_artifact(paths.description_text(project_dir))
    log_artifact(paths.thumbnail_plan(project_dir))
    click.echo(f"Prepared characters / scenes / publish plans for {project_dir}")


@main.command("generate-all-images")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@_profile_option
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


@main.command("list-profiles")
def list_profiles_cmd() -> None:
    """List output profiles (16:9 / 9:16) and show which one is active."""
    click.echo(format_profile_listing())


@main.command("list-styles")
def list_styles_cmd() -> None:
    """List the ready-made style templates in styles/."""
    click.echo(format_listing())


@main.command("plan-style")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--brief",
    default=None,
    help="Inline style brief (default: read projects/.../style_brief.txt)",
)
@click.option("--force", is_flag=True, help="Regenerate style.yaml from the brief")
@click.option(
    "--style",
    "template",
    default=None,
    help="Style template slug from styles/ (see list-styles); overrides config",
)
@_with_project_log("plan-style")
def plan_style_cmd(
    project_dir: Path,
    brief: str | None,
    force: bool,
    template: str | None,
) -> None:
    """Expand a style brief (template, config, or style_brief.txt) into style.yaml."""
    style = plan_style_from_brief(
        project_dir,
        brief=brief,
        force=force,
        template=template,
    )
    log_artifact(paths.style(project_dir), note=f"style name={style.get('name')}")
    click.echo(
        f"Wrote {paths.style(project_dir)} (name={style.get('name')})"
    )


@main.command("plan-dialogue")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate dialogue_script.json from script")
@_with_project_log("plan-dialogue")
def plan_dialogue_cmd(project_dir: Path, force: bool) -> None:
    """Segment script into Narrator + quoted turns (ModernBookNLP first, LLM fills gaps)."""
    from content_machine.dialogue_planner import plan_dialogue

    plan = plan_dialogue(project_dir, force=force)
    turns = plan.get("turns") or []
    speakers = sorted({t.get("speaker", "?") for t in turns})
    log_artifact(
        paths.dialogue(project_dir),
        note=f"{len(turns)} turns, speakers={speakers}",
    )
    click.echo(f"Wrote {paths.dialogue(project_dir)} ({len(turns)} turns)")
    for t in turns[:12]:
        preview = " ".join(str(t.get("text", "")).split())[:72]
        click.echo(f"  [{t.get('speaker')}] {preview}")
    if len(turns) > 12:
        click.echo(f"  … +{len(turns) - 12} more")


@main.command("punctuate-script")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--write",
    is_flag=True,
    help="Also write script.spoken.txt (preview only; generate-voice does not need this)",
)
@_with_project_log("punctuate-script")
def punctuate_script_cmd(project_dir: Path, write: bool) -> None:
    """Preview FullStop TTS punctuation (NAS model). Does not change script.txt."""
    from content_machine.punctuate import punctuate_text
    from content_machine.title_planner import read_script

    original = read_script(project_dir)
    restored = punctuate_text(original)
    click.echo(restored)
    if write:
        dest = paths.spoken_script(project_dir)
        dest.write_text(restored.rstrip() + "\n", encoding="utf-8")
        log_artifact(dest)
        click.echo(f"Wrote {dest}", err=True)


@main.command("generate-voice")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate audio.mp3 even if audio already exists")
@click.option("--seed", type=int, default=None, help="Override Narrator clone RNG seed")
@_with_project_log("generate-voice")
def generate_voice_cmd(
    project_dir: Path,
    force: bool,
    seed: int | None,
) -> None:
    """Synthesize narration from script.txt via Qwen3-TTS clone.

    Auto-plans dialogue_script.json when missing, casts unique gendered clips
    from voice samples/{male,female}/ into voices/, restores pause punctuation
    with NAS-local FullStop, then clones per speaker.
    --force regenerates audio.mp3 and keeps cast/voice_ref intact.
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
    for path in sorted((paths.characters_dir(project_dir)).glob("*.yaml")):
        log_artifact(path)
    click.echo(f"Planned {len(chars)} characters in {paths.characters_dir(project_dir)}")


@main.group("remote")
def remote_group() -> None:
    """Rent a GPU, check what is billing, and give it back."""


@remote_group.command("status")
def remote_status_cmd() -> None:
    """List every pod on the account. All of them are billing."""
    from content_machine.remote import status_lines

    for line in status_lines():
        click.echo(line)


@remote_group.command("down")
@click.argument("pod_id", required=False)
@click.option("--all", "all_pods", is_flag=True, help="Terminate every pod")
def remote_down_cmd(pod_id: str | None, all_pods: bool) -> None:
    """Terminate a pod. Without a network volume this destroys everything on it.

    The clips do not live there — they are copied down as each one lands — so
    the only thing lost is the weights, which are pulled again next time.
    """
    from content_machine.remote import list_pods, terminate

    pods = list_pods()
    if not pods:
        click.echo("No pods running. Nothing is billing.")
        return
    if pod_id:
        targets_ = [p for p in pods if p.id == pod_id]
        if not targets_:
            raise click.ClickException(f"No pod {pod_id}. Try: remote status")
    elif all_pods or len(pods) == 1:
        targets_ = pods
    else:
        raise click.ClickException(
            f"{len(pods)} pods are running — name one, or pass --all."
        )
    for p in targets_:
        terminate(p.id)


@remote_group.command("up")
@click.option(
    "--minutes", type=int, default=20, show_default=True,
    help="Hold the pod open this long for a manual session",
)
def remote_up_cmd(minutes: int) -> None:
    """Rent a GPU and hold it open, for poking at ComfyUI by hand.

    A render does not need this: `run --target remote` rents and returns the pod
    around the work. This is for looking at the box itself, and it tears down
    when you press Ctrl-C or the time runs out — whichever comes first.
    """
    import time as _time

    from content_machine.remote import have_ssh, rented_gpu

    if not have_ssh():
        raise click.ClickException("ssh is not on PATH; the tunnel needs it.")
    click.echo("Renting a GPU. Ctrl-C tears it down.")
    with rented_gpu() as pod:
        click.echo(f"  pod {pod.id} ({pod.gpu})")
        click.echo("  ComfyUI: http://127.0.0.1:8188")
        click.echo(f"  holding for {minutes} min — Ctrl-C to stop paying now")
        _time.sleep(minutes * 60)


@main.command("list-targets")
def list_targets_cmd() -> None:
    """Show execution targets: where a run happens and what quality it may ask for."""
    from content_machine.targets import format_listing

    click.echo(format_listing())


@main.command("generate-plates")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Re-render plates even if they are current")
@click.option("--only", default=None, help="Regenerate one character's plate by name")
@_target_option
@_with_project_log("generate-plates")
def generate_plates_cmd(project_dir: Path, force: bool, only: str | None) -> None:
    """Render one clean reference plate per character (reference-to-video).

    Plates are shared by every clip and by both output profiles, so they are
    generated once per project. A re-planned character sheet invalidates its
    plate automatically.
    """
    plates = generate_plates(project_dir, force=force, only=only)
    for path in plates.values():
        log_artifact(path)
    click.echo(f"{len(plates)} plate(s) ready in {plates_dir(project_dir)}")


@main.command("plan-scenes")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--max-scenes", type=int, default=None)
@click.option("--force", is_flag=True)
@_with_project_log("plan-scenes")
def plan_scenes_cmd(project_dir: Path, max_scenes: int | None, force: bool) -> None:
    """Plan visual scenes + image prompts (see comfyui.image_backend in config)."""
    manifest = plan_scenes(project_dir, max_scenes=max_scenes, force=force)
    log_artifact(
        paths.scenes(project_dir),
        note=f"{len(manifest.scenes)} scenes",
    )
    click.echo(f"Planned {len(manifest.scenes)} scenes -> {paths.scenes(project_dir)}")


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
@_profile_option
@click.option("--force", is_flag=True, help="Regenerate scene images even if they exist")
@_target_option
@_with_project_log("generate-images")
def generate_images_cmd(
    project_dir: Path,
    force: bool,
) -> None:
    """Generate one still per scene into images/ (backend from config)."""
    produced = generate_images(
        project_dir,
        motion_mode=default_motion_mode(),
        force=force,
    )
    click.echo(f"Generated {len(produced)} images")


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
    """Re-LLM the six-part prompt for ONE scene (keeps timings/boundaries).

    SCENE_NAME: #9, 9, or scene_008 (same selectors as regenerate-image).
    """
    scene = regenerate_scene_prompt(project_dir, scene_name, note=note)
    log_artifact(
        paths.scenes(project_dir),
        note=f"scene {scene.id} prompt refreshed",
    )
    click.echo(f"Updated scene {scene.id} positive_prompt ({len(scene.positive_prompt)} chars)")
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
    manifest_path = paths.scenes(project_dir)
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
    """Print the resolved positive prompt for one scene (no generation)."""
    job = show_image_prompt(project_dir, image_name)
    click.echo(f"=== {job.filename} ({len(job.prompt)} chars) ===\n")
    click.echo("POSITIVE:")
    click.echo(job.prompt)


@main.command("plan-title")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate title from script")
@_with_project_log("plan-title")
def plan_title_cmd(project_dir: Path, force: bool) -> None:
    """LLM pass: catchy YouTube title from script.txt."""
    plan = plan_title(project_dir, force=force)
    log_artifact(paths.title_text(project_dir), note=plan.title)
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
        paths.description_text(project_dir),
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
        paths.thumbnail_plan(project_dir),
        note=f"overlay={plan.overlay_text!r}",
    )
    click.echo(
        f"Overlay: {plan.overlay_text!r} -> {paths.thumbnail_plan(project_dir)}"
    )


@main.command("generate-thumbnail")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Regenerate thumbnail.png even if it exists")
@click.option("--seed", type=int, default=None, help="Override thumbnail seed (also updates thumbnail_plan.json)")
@_target_option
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


@main.command("plan-music")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Replan cues even if music_plan.json exists")
@_with_project_log("plan-music")
def plan_music_cmd(project_dir: Path, force: bool) -> None:
    """LLM pass: scored music cues (run plan-scenes first)."""
    plan = plan_music(project_dir, force=force)
    log_artifact(
        paths.music_plan(project_dir),
        note=f"{len(plan.cues)} cues @ {plan.bpm}bpm {plan.keyscale}",
    )
    click.echo(
        f"{len(plan.cues)} cues + outro @ {plan.bpm} bpm {plan.keyscale} "
        f"-> {paths.music_plan(project_dir)}"
    )


@main.command("plan-motion")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@_profile_option
@click.option("--force", is_flag=True, help="Replan motion even if motion_plan.json exists")
@_with_project_log("plan-motion")
def plan_motion_cmd(project_dir: Path, force: bool) -> None:
    """Plan what moves in each beat (LLM pass over the planned scenes)."""
    from content_machine.motion_planner import (
        motion_plan_path,
        motion_render_estimate,
        plan_motion,
    )

    plan = plan_motion(project_dir, force=force)
    log_artifact(motion_plan_path(project_dir), note=f"{len(plan.beats)} beats")
    click.echo(motion_render_estimate(plan))


@main.command("list-motion")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
def list_motion_cmd(project_dir: Path) -> None:
    """Show the planned clips: length, movement and how each beat is staged."""
    from content_machine.motion_planner import load_motion_plan, motion_render_estimate
    from content_machine.video_client import clip_path

    plan = load_motion_plan(project_dir)
    for beat in plan.beats:
        rendered = clip_path(project_dir, beat.scene_id)
        mark = "✓" if rendered.exists() else " "
        click.echo(
            f"{mark} scene {beat.scene_id:>3}  {beat.start:7.2f}s  "
            f"{beat.seconds:.2f}s / {beat.frames}f  {beat.motion_reason}"
        )
        for fig in beat.blocking:
            click.echo(f"     {fig.line()}")
    click.echo("")
    click.echo(motion_render_estimate(plan))


@main.command("show-shot")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("scene_id", type=int)
@_profile_option
def show_shot_cmd(project_dir: Path, scene_id: int, profile: str | None) -> None:
    """Print the exact prompt one beat will be rendered from, without rendering.

    Read-only, so it binds the profile itself rather than opening a log session
    the way the rendering commands do — the framing clause depends on it.
    """
    bind_project_profile(project_dir, profile)
    from content_machine.lipsync import prepare_lip_sync
    from content_machine.locations import load_location_map
    from content_machine.motion_planner import load_motion_plan
    from content_machine.plates import load_plate_map
    from content_machine.video_client import _shot_for

    plan = load_motion_plan(project_dir)
    beat = plan.by_scene().get(scene_id)
    if beat is None:
        raise click.ClickException(f"No beat for scene {scene_id} in motion_plan.json.")

    # Built exactly as the renderer builds it, lip sync included, so what this
    # prints is what the model is actually sent.
    voices = prepare_lip_sync(project_dir, [beat]).get(scene_id)
    # Every argument the renderer passes, including the location plate — this
    # command's whole promise is that what it prints is what gets sent, and it
    # was quietly dropping the reference that holds the background still.
    shot = _shot_for(
        beat,
        project_dir,
        load_plate_map(project_dir),
        voices,
        load_location_map(project_dir),
    )
    click.echo(shot.prompt)
    if shot.plates:
        click.echo("\n--- REFERENCES ---")
        for i, plate in enumerate(shot.plates, 1):
            click.echo(f"<Picture {i}>  {plate}")
        for i, track in enumerate(shot.audios, 1):
            click.echo(f"<Audio {i}>    {track}")


@main.command("generate-clips")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@_profile_option
@click.option(
    "--force",
    is_flag=True,
    help="Re-render clips that already exist (a multi-hour phase is not cheap to repeat)",
)
@click.option(
    "--preview",
    is_flag=True,
    help=(
        "Render a spread sample of beats (video.motion.preview_beats) so you can "
        "check style and staging before committing to the full run"
    ),
)
@click.option(
    "--sessions",
    type=int,
    default=1,
    show_default=True,
    help=(
        "Rentals to spend. Each works until runpod.session_hours, hands the pod "
        "back, and the next picks up from the clips the last one stamped — how a "
        "story with more clip-hours than one rental gets rendered unattended"
    ),
)
@_target_option
@_with_project_log("generate-clips")
def generate_clips_cmd(
    project_dir: Path, force: bool, preview: bool, sessions: int
) -> None:
    """Render planned beats as clips, conditioned on the character plates."""
    from content_machine.pipeline import render_clips
    from content_machine.remote import BudgetExceeded

    try:
        produced = render_clips(
            project_dir, force=force, preview=preview, sessions=sessions
        )
    except BudgetExceeded as exc:
        raise click.ClickException(
            f"{exc} Ran out of rentals ({sessions}). The pod is back; re-run "
            "generate-clips to continue, or raise --sessions."
        ) from exc
    for path in produced:
        if path.exists():
            log_artifact(path)
    click.echo(f"Rendered {sum(1 for p in produced if p.exists())}/{len(produced)} clips")


@main.command("generate-music")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Re-render cues that already exist")
@click.option("--no-mix", is_flag=True, help="Render cues but skip building soundtrack.flac")
@_with_project_log("generate-music")
def generate_music_cmd(project_dir: Path, force: bool, no_mix: bool) -> None:
    """Render music cues via ComfyUI, then mix the ducked soundtrack."""
    rendered = generate_music(project_dir, force=force)
    for path in rendered:
        log_artifact(path)
    click.echo(f"Rendered {len(rendered)} cues into {paths.music_dir(project_dir)}")
    if not no_mix:
        mixed = build_soundtrack(project_dir, force=force)
        log_artifact(mixed)
        click.echo(f"Wrote {mixed}")


@main.command("mix-soundtrack")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Rebuild soundtrack.flac even if it exists")
@_with_project_log("mix-soundtrack")
def mix_soundtrack_cmd(project_dir: Path, force: bool) -> None:
    """Re-mix narration + ducked music without re-rendering cues."""
    mixed = build_soundtrack(project_dir, force=force)
    log_artifact(mixed)
    click.echo(f"Wrote {mixed}")


@main.command()
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@_profile_option
@click.option(
    "--output",
    "output_name",
    default=None,
    help=(
        "Video filename under the project. Default is out/<profile>.mp4. "
        "Prefer --profile: this names only the video, while the thumbnail, "
        "category and hashtags still follow the active profile."
    ),
)
@click.option(
    "--reauth",
    is_flag=True,
    help="Force a fresh browser OAuth login (rewrites secrets/youtube_token.json)",
)
def upload(
    project_dir: Path,
    profile: str | None,
    output_name: str | None,
    reauth: bool,
) -> None:
    """Upload out/<profile>.mp4 + title/description/thumbnail to YouTube as PUBLIC.

    Separate from `run` so you can review artifacts first. Requires:
      pip install -e '.[youtube]'
      secrets/client_secret.json  (Desktop OAuth client from Google Cloud)
    First run opens a browser; later runs reuse secrets/youtube_token.json.

    Does not delete project files — use `cleanup-project` when you are done.
    """
    # Bound here rather than by _with_project_log: upload opens its own logging
    # session, and wearing both would nest one inside the other.
    bound = bind_project_profile(project_dir, profile)
    if profile:
        click.echo(f"Profile: {bound.name} ({bound.resolution})", err=True)
    with project_logging(project_dir, "upload") as session:
        result = upload_project(
            project_dir,
            output_name=output_name,
            force_reauth=reauth,
        )
        log_artifact(paths.upload_result(project_dir), note=result.url)
        click.echo(f"Public: {result.url}")
        click.echo(f"Log: {session}", err=True)


@main.command("cleanup-project")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--keep-plan",
    is_flag=True,
    help=(
        "Keep plan/ — the LLM passes and the files you hand-edit (style.yaml, "
        "characters/). Re-runs then re-render without re-planning."
    ),
)
def cleanup_project_cmd(project_dir: Path, keep_plan: bool) -> None:
    """Remove everything a re-run can rebuild; keep the sources.

    Kept: script.txt, style_brief.txt, profile.txt — the two files a project
    cannot be rebuilt from anything else, plus the shape it was bound to.

    Removed: audio/, render/, build/, out/, .cache/, logs/, and plan/ unless
    --keep-plan. That includes the finished video, so upload first if you want
    it.
    """
    removed = cleanup_project(project_dir, keep_plan=keep_plan)
    if not removed:
        click.echo("Nothing to clean.")
        return
    click.echo(f"Removed: {', '.join(removed)}")
    kept = sorted(KEEP_FILES) + (["plan/"] if keep_plan else [])
    click.echo("Kept: " + ", ".join(kept))


@main.command()
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@_profile_option
@click.option(
    "--output",
    "output_name",
    default=None,
    help=(
        "Filename under the project. Default is out/<profile>.mp4, so the two "
        "shapes coexist instead of overwriting each other."
    ),
)
@click.option(
    "--captions/--no-captions",
    "captions_flag",
    default=None,
    help=(
        "Force captions on (burn) or off (keeps -c:v copy mux); "
        "default follows video.captions config"
    ),
)
@_target_option
@_with_project_log("assemble")
def assemble(project_dir: Path, output_name: str, captions_flag: bool | None) -> None:
    """Assemble final video with audio (burns captions by default)."""
    out = assemble_video(
        project_dir,
        motion_mode=default_motion_mode(),
        output_name=output_name,
        captions=captions_flag,
    )
    log_artifact(out)
    click.echo(f"Wrote {out}")


@main.command("generate-captions")
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@_with_project_log("generate-captions")
def generate_captions_cmd(project_dir: Path) -> None:
    """Build captions.srt + captions.ass from aligned_timing.json."""
    from content_machine.captions import build_captions

    arts = build_captions(project_dir)
    log_artifact(arts.srt_path, note=f"{arts.cue_count} cues")
    log_artifact(arts.ass_path)
    click.echo(f"Wrote {arts.srt_path} and {arts.ass_path} ({arts.cue_count} cues)")


@main.command()
@click.argument("project_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@_profile_option
@click.option(
    "--output",
    "output_name",
    default=None,
    help=(
        "Filename under the project. Default is out/<profile>.mp4, so the two "
        "shapes coexist instead of overwriting each other."
    ),
)
@click.option("--max-scenes", type=int, default=None)
@click.option("--force", is_flag=True)
@_target_option
@_with_project_log("run")
def run(
    project_dir: Path,
    output_name: str,
    max_scenes: int | None,
    force: bool,
) -> None:
    """Run full pipeline (style → characters → voice → align → prepare → images → assemble)."""
    out = run_pipeline(
        project_dir,
        motion_mode=default_motion_mode(),
        max_scenes=max_scenes,
        force=force,
        output_name=output_name,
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
        force=force,
        images_only=images_only,
        assemble_only=assemble_only,
    )


@main.command("init-sample-benchmark")
@click.option("--dest", type=click.Path(path_type=Path), default=None)
@click.option("--max-sentences", type=int, default=5)
def init_sample_benchmark_cmd(dest: Path | None, max_sentences: int) -> None:
    """Create trimmed benchmark project from sample/."""
    path = init_sample_benchmark(dest, max_sentences=max_sentences)
    click.echo(f"Initialized benchmark project at {path}")


if __name__ == "__main__":
    main()
