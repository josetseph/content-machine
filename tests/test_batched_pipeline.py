from pathlib import Path
from unittest.mock import patch

from content_machine.pipeline import (
    generate_all_images,
    initialize_project,
    prepare_project,
    run_pipeline,
)


def test_initialize_project_keeps_llm_loaded_then_unloads(tmp_path: Path) -> None:
    with (
        patch("content_machine.pipeline.ensure_project_style") as style,
        patch("content_machine.pipeline.ensure_project_voice") as voice,
        patch("content_machine.pipeline.unload_llm_models") as unload,
    ):
        initialize_project(tmp_path, force=True)

    style.assert_called_once_with(tmp_path, force=True, unload_after=False)
    voice.assert_called_once_with(tmp_path, force=True, unload_after=False)
    unload.assert_called_once_with()


def test_initialize_project_unloads_even_if_style_fails(tmp_path: Path) -> None:
    with (
        patch(
            "content_machine.pipeline.ensure_project_style",
            side_effect=RuntimeError("boom"),
        ),
        patch("content_machine.pipeline.ensure_project_voice") as voice,
        patch("content_machine.pipeline.unload_llm_models") as unload,
    ):
        try:
            initialize_project(tmp_path)
        except RuntimeError:
            pass

    voice.assert_not_called()
    unload.assert_called_once_with()


def test_prepare_project_batches_llm_stages(tmp_path: Path) -> None:
    with (
        patch("content_machine.pipeline.plan_characters_from_script") as chars,
        patch("content_machine.pipeline.plan_scenes") as scenes,
        patch("content_machine.pipeline.plan_title") as title,
        patch("content_machine.pipeline.plan_description") as desc,
        patch("content_machine.pipeline.plan_thumbnail") as thumb,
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
    unload.assert_called_once_with()


def test_generate_all_images_runs_scenes_then_thumbnail(tmp_path: Path) -> None:
    scene_paths = [tmp_path / "images" / "scene_000.png"]
    thumb = tmp_path / "thumbnail.png"
    with (
        patch(
            "content_machine.pipeline.generate_images", return_value=scene_paths
        ) as images,
        patch(
            "content_machine.pipeline.generate_thumbnail", return_value=thumb
        ) as gen_thumb,
        patch(
            "content_machine.pipeline.default_motion_mode", return_value="scene"
        ),
    ):
        got_scenes, got_thumb = generate_all_images(tmp_path, force=True)

    images.assert_called_once_with(tmp_path, motion_mode="scene", force=True)
    gen_thumb.assert_called_once_with(tmp_path, force=True)
    assert got_scenes == scene_paths
    assert got_thumb == thumb


def test_run_pipeline_uses_batched_helpers(tmp_path: Path) -> None:
    video = tmp_path / "output.mp4"
    with (
        patch("content_machine.pipeline.resolve_image_backend", return_value="zimage"),
        patch("content_machine.pipeline.default_motion_mode", return_value="scene"),
        patch("content_machine.pipeline.initialize_project") as init,
        patch("content_machine.pipeline.generate_voice_for_project") as voice,
        patch("content_machine.pipeline.align_project") as align,
        patch("content_machine.pipeline.prepare_project") as prepare,
        patch(
            "content_machine.pipeline.generate_all_images",
            return_value=([], tmp_path / "thumbnail.png"),
        ) as all_images,
        patch("content_machine.pipeline.assemble_video", return_value=video) as assemble,
    ):
        out = run_pipeline(tmp_path, force=True, max_scenes=3)

    assert out == video
    init.assert_called_once_with(tmp_path, force=True)
    voice.assert_called_once_with(tmp_path, force=True)
    align.assert_called_once_with(tmp_path, force=True)
    prepare.assert_called_once_with(tmp_path, force=True, max_scenes=3)
    all_images.assert_called_once_with(tmp_path, force=True, motion_mode="scene")
    assemble.assert_called_once_with(
        tmp_path, motion_mode="scene", output_name="output.mp4"
    )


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
