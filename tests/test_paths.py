"""The layout, and the rule that keeps it.

Paths used to be built inline in two dozen modules, which is how a project ends
up with thirty-six entries at its root and scratch nobody dares delete. One
module owns them now; the test at the bottom is what stops that unravelling.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from content_machine import paths, profiles

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "content_machine"

# Filenames that used to sit at a project root. Seeing one joined to a project
# directory again means the layout is being worked around rather than used.
OLD_NAMES = {
    "scene_manifest.json", "motion_plan.json", "music_plan.json",
    "thumbnail_plan.json", "dialogue_script.json", "cue_plan.json",
    "story_bible.json", "aligned_timing.json", "whisper_raw.json",
    "audio.mp3", "output.mp4", "soundtrack.flac", "youtube_upload.json",
    "image_manifests", "captions_overlay", "thumbnails", "comfy",
    # Added after one of these turned up in a log line, printing a path that no
    # longer exists — the file was written correctly, the message lied about it.
    "style.yaml", "style_brief.txt", "turns.json", "profile.txt",
    "characters", "voices", "music", "clips", "logs", "plates.json",
}
PROJECT_VARS = {"project_dir", "project", "tmp_path", "proj"}


def _joins(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            left, right = node.left, node.right
            if isinstance(right, ast.Constant) and isinstance(right.value, str):
                name = None
                if isinstance(left, ast.Name):
                    name = left.id
                elif isinstance(left, ast.Call) and isinstance(left.func, ast.Name):
                    if left.func.id == "Path" and left.args and isinstance(left.args[0], ast.Name):
                        name = left.args[0].id
                yield name, right.value, node.lineno


@pytest.mark.parametrize("module", sorted(p.name for p in SRC.glob("*.py")))
def test_no_module_rebuilds_a_project_path_by_hand(module: str):
    """paths.py is the only place a project directory meets a filename.

    Without this the layout decays one convenient join at a time, and the next
    person reorganising it has to find them all again.
    """
    if module == "paths.py":
        pytest.skip("this is the module that owns them")
    tree = ast.parse((SRC / module).read_text())
    offenders = [
        f"{module}:{line} — {var} / {lit!r}"
        for var, lit, line in _joins(tree)
        if var in PROJECT_VARS and lit in OLD_NAMES
    ]
    assert not offenders, "use content_machine.paths instead:\n  " + "\n  ".join(offenders)


# --- the layout ------------------------------------------------------------


def test_plans_live_together(tmp_path):
    """The editable layer is one directory, so it can be read, diffed or kept.

    Grouped into subdirectories by the stage that writes each file, but still
    all under plan/ — "keep the planning, drop the rest" stays one path.
    """
    plan = paths.plan_dir(tmp_path)
    for fn in (paths.style, paths.scenes, paths.motion_plan, paths.music_plan,
               paths.thumbnail_plan, paths.dialogue, paths.cues, paths.title_json,
               paths.description_json, paths.story_bible):
        assert plan in fn(tmp_path).parents, f"{fn.__name__} escaped plan/"


def test_each_plan_file_is_grouped_by_the_stage_that_writes_it(tmp_path):
    """Flat, the story, the shot list and the YouTube metadata looked alike."""
    expected = {
        paths.story_bible: paths.story_dir,
        paths.scenes: paths.story_dir,
        paths.dialogue: paths.story_dir,
        paths.cues: paths.story_dir,
        paths.motion_plan: paths.shots_dir,
        paths.music_plan: paths.sound_dir,
        paths.thumbnail_plan: paths.publish_dir,
        paths.title_json: paths.publish_dir,
        paths.description_json: paths.publish_dir,
    }
    for fn, group in expected.items():
        assert fn(tmp_path).parent == group(tmp_path), (
            f"{fn.__name__} is not under {group.__name__}"
        )


def test_the_hand_edited_files_stay_at_the_top_of_plan(tmp_path):
    """style.yaml and characters/ are the two a person opens; don't bury them."""
    plan = paths.plan_dir(tmp_path)
    assert paths.style(tmp_path).parent == plan
    assert paths.characters_dir(tmp_path).parent == plan


def test_everything_disposable_is_under_one_directory(tmp_path):
    """So "can I delete this?" has an answer that is not "read the pipeline"."""
    for fn in (paths.conditionings_dir, paths.latents_dir, paths.lipsync_dir,
               paths.motion_cache_dir):
        assert paths.cache_dir(tmp_path) in fn(tmp_path).parents or \
            fn(tmp_path) == paths.cache_dir(tmp_path)


def test_out_holds_deliverables_only(tmp_path):
    got = {p.parent for p in (paths.video(tmp_path), paths.upload_result(tmp_path))}
    assert got == {paths.out_dir(tmp_path)}


def test_the_sources_stay_at_the_root(tmp_path):
    """The two files a project cannot be rebuilt without, plus its chosen shape."""
    for fn in (paths.script, paths.style_brief, paths.profile_file):
        assert fn(tmp_path).parent == tmp_path


def test_ensure_project_is_idempotent(tmp_path):
    paths.ensure_project(tmp_path)
    paths.ensure_project(tmp_path)
    assert paths.plan_dir(tmp_path).is_dir()
    assert paths.cache_dir(tmp_path).is_dir()


# --- migration -------------------------------------------------------------


def test_migration_moves_an_old_project_without_overwriting(tmp_path):
    (tmp_path / "scene_manifest.json").write_text("{}")
    (tmp_path / "audio.mp3").write_bytes(b"a")
    moved = paths.migrate(tmp_path)
    assert paths.scenes(tmp_path).read_text() == "{}"
    assert paths.narration(tmp_path).exists()
    assert not (tmp_path / "scene_manifest.json").exists()
    assert len(moved) == 2


def test_migration_never_clobbers_a_newer_file(tmp_path):
    """A part-migrated project reads as "the new file is the good one"."""
    paths.ensure_project(tmp_path)
    (tmp_path / "scene_manifest.json").write_text("old")
    paths.scenes(tmp_path).write_text("new")
    paths.migrate(tmp_path)
    assert paths.scenes(tmp_path).read_text() == "new"


def test_migration_is_a_no_op_on_a_current_project(tmp_path):
    paths.ensure_project(tmp_path)
    paths.scenes(tmp_path).write_text("{}")
    assert paths.migrate(tmp_path) == []


def test_a_dry_run_moves_nothing(tmp_path):
    (tmp_path / "scene_manifest.json").write_text("{}")
    planned = paths.migrate(tmp_path, dry_run=True)
    assert planned and (tmp_path / "scene_manifest.json").exists()
    assert not paths.scenes(tmp_path).exists()


def test_plates_are_lifted_out_of_the_characters_directory(tmp_path):
    """They moved because they are renders, not plans."""
    old = tmp_path / "characters" / "plates"
    old.mkdir(parents=True)
    (old / "fox.png").write_bytes(b"png")
    paths.migrate(tmp_path)
    assert (paths.plates_dir(tmp_path) / "fox.png").exists()


def test_unscoped_legacy_renders_land_in_the_default_profile(tmp_path):
    """Projects that predate profiles rendered landscape, whatever they called it."""
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "scene_000.png").write_bytes(b"png")
    paths.migrate(tmp_path)
    default = profiles.list_profiles()[0].name
    assert (paths.images_dir(tmp_path, default) / "scene_000.png").exists()


def test_profile_thumbnails_move_out_of_their_own_tree(tmp_path):
    """They were nested one level deeper than the flat name suggested, which the
    first version of this migration got wrong and left behind."""
    old = tmp_path / "thumbnails" / "landscape"
    old.mkdir(parents=True)
    (old / "thumbnail.png").write_bytes(b"png")
    (old / "thumbnail_raw.png").write_bytes(b"raw")
    paths.migrate(tmp_path)
    assert paths.thumbnail(tmp_path, "landscape").exists()
    assert paths.thumbnail_raw(tmp_path, "landscape").exists()


@pytest.mark.parametrize("module", sorted(p.name for p in SRC.glob("*.py")))
def test_no_local_variable_shadows_the_paths_module(module: str):
    """A local named `paths` silently turns paths.foo() into an attribute lookup
    on whatever it holds — which is a NameError at best and the wrong directory
    at worst."""
    if module == "paths.py":
        pytest.skip("this is the module")
    tree = ast.parse((SRC / module).read_text())
    if not any(
        isinstance(n, ast.ImportFrom)
        and n.module == "content_machine"
        and any(a.name == "paths" for a in n.names)
        for n in ast.walk(tree)
    ):
        pytest.skip("does not import paths")
    bad = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name) and t.id == "paths"
    ]
    assert not bad, f"{module}: local `paths` assigned at line(s) {bad}"


def test_the_deliverable_defaults_to_the_profile_named_path():
    """A stale --output default put the finished video at the project root,
    outside out/ and not named by profile — so a shorts run would overwrite the
    landscape one, which is what this layout exists to prevent."""
    import re

    from click.testing import CliRunner  # noqa: F401  (import proves click is present)

    from content_machine import cli

    src = pathlib.Path(cli.__file__).read_text()
    block = src[src.index('@main.command()\n@click.argument("project_dir"'):]
    block = block[: block.index("def assemble(")]
    m = re.search(r'"--output",\s*"output_name",\s*default=(\w+)', block)
    assert m and m.group(1) == "None", "must default to None so paths.video() applies"


def test_unscoped_artifacts_migrate_to_the_project_s_own_profile(tmp_path):
    """A shorts deliverable must not be filed under landscape/.

    captions.srt, captions.ass and output.mp4 predate profiles, so nothing in
    the filename says which shape they are. The project records it in
    profile.txt; guessing the first configured profile instead puts a shorts
    render where only the landscape pipeline will look.
    """
    paths.ensure_project(tmp_path)
    paths.profile_file(tmp_path).write_text("shorts\n")
    (tmp_path / "output.mp4").write_bytes(b"x")
    (tmp_path / "captions.srt").write_text("1")

    moves = dict(paths.migration_moves(tmp_path))
    assert moves[tmp_path / "output.mp4"] == paths.video(tmp_path, "shorts")
    assert moves[tmp_path / "captions.srt"] == paths.captions_srt(tmp_path, "shorts")


def test_an_unrecorded_profile_falls_back_without_raising(tmp_path):
    paths.ensure_project(tmp_path)
    (tmp_path / "output.mp4").write_bytes(b"x")
    moves = dict(paths.migration_moves(tmp_path))
    assert moves[tmp_path / "output.mp4"].parent == paths.out_dir(tmp_path)


def test_a_flat_plan_migrates_into_its_groups(tmp_path):
    """Projects migrated before the regroup still land in the right place."""
    plan = paths.plan_dir(tmp_path)
    paths.ensure_project(tmp_path)
    for name in ("scenes.json", "cues.json", "motion.json", "title.txt"):
        (plan / name).write_text("{}")
    moves = dict(paths.migration_moves(tmp_path))
    assert moves[plan / "scenes.json"] == paths.scenes(tmp_path)
    assert moves[plan / "cues.json"] == paths.cues(tmp_path)
    assert moves[plan / "motion.json"] == paths.motion_plan(tmp_path)
    assert moves[plan / "title.txt"] == paths.title_text(tmp_path)
