from pathlib import Path
from unittest.mock import patch

from content_machine import paths
from content_machine.models import ImageJob, ThumbnailPlan
from content_machine.pipeline import (
    generate_all_images,
    initialize_project,
    prepare_project,
    run_pipeline,
)


def test_initialize_project_keeps_llm_loaded_then_unloads(tmp_path: Path) -> None:
    paths.ensure_project(tmp_path)
    with (
        patch("content_machine.pipeline.ensure_project_style") as style,
        patch("content_machine.pipeline.unload_llm_models") as unload,
    ):
        initialize_project(tmp_path, force=True)

    style.assert_called_once_with(tmp_path, force=True, unload_after=False, template=None)
    unload.assert_called_once_with()


def test_initialize_project_unloads_even_if_style_fails(tmp_path: Path) -> None:
    paths.ensure_project(tmp_path)
    with (
        patch(
            "content_machine.pipeline.ensure_project_style",
            side_effect=RuntimeError("boom"),
        ),
        patch("content_machine.pipeline.unload_llm_models") as unload,
    ):
        try:
            initialize_project(tmp_path)
        except RuntimeError:
            pass

    unload.assert_called_once_with()


def test_prepare_project_batches_llm_stages(tmp_path: Path) -> None:
    paths.ensure_project(tmp_path)
    with (
        patch("content_machine.pipeline.plan_characters_from_script") as chars,
        patch("content_machine.pipeline.plan_scenes") as scenes,
        patch("content_machine.pipeline.plan_title") as title,
        patch("content_machine.pipeline.plan_description") as desc,
        patch("content_machine.pipeline.plan_thumbnail") as thumb,
        patch("content_machine.pipeline.plan_music") as music,
        patch("content_machine.pipeline.plan_motion") as motion,
        patch("content_machine.pipeline.motion_enabled", return_value=False),
        patch("content_machine.pipeline.unload_llm_models") as unload,
    ):
        prepare_project(tmp_path, force=False, max_scenes=7)

    chars.assert_called_once_with(tmp_path, force=False, unload_after=False)
    scenes.assert_called_once_with(
        tmp_path, max_scenes=7, force=False, unload_after=False
    )
    title.assert_called_once_with(tmp_path, force=False, unload_after=False)
    desc.assert_called_once_with(tmp_path, force=False, unload_after=False)
    thumb.assert_called_once_with(tmp_path, force=False, unload_after=False)
    # Music planning shares the warm LLM with the other publish-pack stages.
    music.assert_called_once_with(tmp_path, force=False, unload_after=False)
    # Stills-only runs never pay for motion planning.
    motion.assert_not_called()
    unload.assert_called_once_with()


def test_prepare_project_plans_motion_in_motion_mode(tmp_path: Path) -> None:
    paths.ensure_project(tmp_path)
    """Motion shares the warm LLM with the other planning stages."""
    with (
        patch("content_machine.pipeline.plan_characters_from_script"),
        patch("content_machine.pipeline.plan_scenes"),
        patch("content_machine.pipeline.plan_title"),
        patch("content_machine.pipeline.plan_description"),
        patch("content_machine.pipeline.plan_thumbnail"),
        patch("content_machine.pipeline.plan_music"),
        patch("content_machine.pipeline.plan_motion") as motion,
        patch("content_machine.pipeline.motion_enabled", return_value=True),
        patch("content_machine.pipeline.unload_llm_models") as unload,
    ):
        prepare_project(tmp_path, force=False, max_scenes=7)

    motion.assert_called_once_with(tmp_path, force=False, unload_after=False)
    unload.assert_called_once_with()


def test_generate_all_images_batches_scenes_and_thumbnail(tmp_path: Path) -> None:
    paths.ensure_project(tmp_path)
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (paths.scenes(tmp_path)).write_text(
        '{"scenes": [], "characters": {}, "style": "x"}'
    )
    (paths.thumbnail_plan(tmp_path)).write_text(
        ThumbnailPlan(
            overlay_text="HE SLEPT",
            image_prompt="thumb",
            seed=2,
            text_color="yellow",
            text_anchor="upper_left",
        ).model_dump_json()
    )

    scene_job = ImageJob(scene_id=0, prompt="scene", seed=1, filename="scene_000")
    thumb_job = ImageJob(scene_id=0, prompt="thumb", seed=2, filename="thumbnail")
    scene_path = images_dir / "scene_000.png"
    thumb_path = paths.profile_render_dir(tmp_path) / "landscape" / "thumbnail.png"
    thumb_render = paths.profile_render_dir(tmp_path) / "landscape" / "thumbnail_raw.png"
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    scene_path.write_bytes(b"s")
    thumb_render.write_bytes(b"t")

    with (
        patch("content_machine.pipeline.build_image_jobs", return_value=[scene_job]),
        patch(
            "content_machine.thumbnail_generator.build_thumbnail_job",
            return_value=thumb_job,
        ),
        patch(
            "content_machine.thumbnail_generator.thumbnail_image_path",
            return_value=thumb_path,
        ),
        patch(
            "content_machine.thumbnail_generator.thumbnail_render_path",
            return_value=thumb_render,
        ),
        patch("content_machine.thumbnail_generator.apply_overlay_text") as overlay,
        patch("content_machine.pipeline.resolve_image_backend", return_value="krea2"),
        patch("content_machine.pipeline.default_motion_mode", return_value="scene"),
        patch("content_machine.pipeline.get_image_client") as get_client,
        patch("content_machine.pipeline.write_image_manifest") as write_manifest,
        patch("content_machine.pipeline.images_dir_for", return_value=images_dir),
    ):
        client = get_client.return_value
        client.health_check.return_value = True
        client.generate_images_batch.return_value = [scene_path, thumb_render]
        overlay.return_value = thumb_path

        got_scenes, got_thumb = generate_all_images(tmp_path, force=True)

    args, kwargs = client.generate_images_batch.call_args
    assert list(args[0]) == [scene_job, thumb_job]
    # ComfyUI renders to the raw plate; the caption is composited on afterwards.
    assert kwargs["dest_overrides"] == {"thumbnail": thumb_render}
    assert kwargs["force"] is True
    overlay.assert_called_once()
    assert overlay.call_args[0][2] == thumb_render
    write_manifest.assert_called_once()
    assert got_scenes == [scene_path]
    assert got_thumb == thumb_path


def test_run_pipeline_uses_batched_helpers(tmp_path: Path, monkeypatch) -> None:
    # The preflight reads real model paths; this test does not need the NAS.
    import content_machine.config as _cfg
    monkeypatch.setattr(_cfg, "check_model_paths", lambda *a, **k: None)
    paths.ensure_project(tmp_path)
    video = paths.video(tmp_path)
    order: list[str] = []

    def track(name: str):
        def _fn(*_args, **_kwargs):
            order.append(name)
            if name == "assemble":
                return video
            if name == "images":
                return [], tmp_path / "thumbnail.png"
            return None

        return _fn

    with (
        patch("content_machine.pipeline.resolve_image_backend", return_value="krea2"),
        patch("content_machine.pipeline.default_motion_mode", return_value="scene"),
        patch("content_machine.pipeline.initialize_project", side_effect=track("init")),
        patch(
            "content_machine.pipeline.generate_music_for_project",
            side_effect=track("music"),
        ),
        patch(
            "content_machine.pipeline.plan_characters_from_script",
            side_effect=track("chars"),
        ),
        patch(
            "content_machine.pipeline.generate_voice_for_project",
            side_effect=track("voice"),
        ),
        patch("content_machine.pipeline.align_project", side_effect=track("align")),
        patch("content_machine.pipeline.prepare_project", side_effect=track("prepare")),
        patch(
            "content_machine.pipeline.generate_all_images",
            side_effect=track("images"),
        ),
        patch("content_machine.pipeline.assemble_video", side_effect=track("assemble")),
    ):
        out = run_pipeline(tmp_path, force=True, max_scenes=3)

    assert out == video
    # Music renders after images (ComfyUI is already warm) and before assemble,
    # which needs soundtrack.flac to exist.
    assert order == [
        "init",
        "chars",
        "voice",
        "align",
        "prepare",
        "images",
        "music",
        "assemble",
    ]


def test_cli_registers_batched_commands() -> None:
    from content_machine.cli import main

    names = {cmd.name for cmd in main.commands.values()}
    assert {
        "initialize-project",
        "prepare-project",
        "generate-all-images",
        "plan-style",
        "plan-scenes",
        "generate-images",
        "run",
    } <= names
    assert "plan-voice" not in names


def test_a_full_motion_run_generates_the_character_plates():
    """Every clip conditions on them. A run that skipped them would fall back to
    sheet prose for each figure and drift exactly the way this pipeline exists
    to prevent — with nothing in the output to say why."""
    import inspect

    from content_machine import pipeline

    src = inspect.getsource(pipeline.run_pipeline)
    assert "generate_plates" in src
    assert src.index("generate_plates") < src.index("generate_clips_for_project"), (
        "plates must exist before the clips that reference them"
    )


def test_plates_and_thumbnail_go_through_one_image_batch():
    """Batching is the point of the phase split: one model load for every image
    a run needs. Two separate calls load the image backend twice for nothing."""
    import inspect

    from content_machine import pipeline

    src = inspect.getsource(pipeline.run_pipeline)
    motion_branch = src[src.index("elif motion_enabled(motion_mode):"):]
    motion_branch = motion_branch[: motion_branch.index("    else:")]
    assert "generate_plates(" in motion_branch
    assert "build_thumbnail_job" in motion_branch
    assert "extra=extra" in motion_branch
    assert "generate_thumbnail(" not in motion_branch, (
        "the thumbnail must ride along with the plates, not run its own batch"
    )
