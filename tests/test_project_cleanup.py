"""Cleanup, now that the layout does most of the work.

The old version removed everything except a keep-list, which is the wrong way
round: anything new it had not been told about was deleted silently. The layout
means it can name what to remove instead.
"""

from pathlib import Path

from content_machine import paths
from content_machine.project_cleanup import KEEP_FILES, cleanup_project


def _populate(tmp_path: Path) -> None:
    paths.ensure_project(tmp_path)
    paths.script(tmp_path).write_text("once upon a time")
    paths.style_brief(tmp_path).write_text("anime")
    paths.profile_file(tmp_path).write_text("shorts\n")

    paths.style(tmp_path).write_text("name: x\n")
    paths.scenes(tmp_path).write_text("{}")
    paths.character(tmp_path, "fox").write_text("name: Fox\n")
    paths.narration(tmp_path).write_bytes(b"audio")
    paths.aligned(tmp_path).write_text("{}")
    paths.plate(tmp_path, "fox").write_bytes(b"png")
    paths.video(tmp_path).write_bytes(b"video")
    paths.upload_result(tmp_path).write_text("{}")
    paths.soundtrack(tmp_path).write_bytes(b"flac")
    paths.conditionings_dir(tmp_path).mkdir(parents=True, exist_ok=True)
    (paths.conditionings_dir(tmp_path) / "x.conditioning").write_bytes(b"c")
    (tmp_path / ".DS_Store").write_bytes(b"ds")


def test_cleanup_keeps_only_what_cannot_be_rebuilt(tmp_path: Path) -> None:
    _populate(tmp_path)
    cleanup_project(tmp_path)

    assert paths.script(tmp_path).exists()
    assert paths.style_brief(tmp_path).exists()
    assert paths.profile_file(tmp_path).exists()
    assert set(p.name for p in tmp_path.iterdir()) == set(KEEP_FILES)


def test_cleanup_removes_every_generated_tree(tmp_path: Path) -> None:
    """One directory per role, so nothing generated can hide outside them."""
    _populate(tmp_path)
    removed = cleanup_project(tmp_path)
    assert {"audio", "render", "build", "out", ".cache", "plan"} <= set(removed)
    for name in ("audio", "render", "build", "out", ".cache", "plan"):
        assert not (tmp_path / name).exists()


def test_editor_droppings_go_too(tmp_path: Path) -> None:
    _populate(tmp_path)
    assert ".DS_Store" in cleanup_project(tmp_path)


def test_keep_plan_spares_the_llm_work(tmp_path: Path) -> None:
    """plan/ is the slow half of a rebuild and the half a person hand-edits."""
    _populate(tmp_path)
    removed = cleanup_project(tmp_path, keep_plan=True)
    assert "plan" not in removed
    assert paths.scenes(tmp_path).exists()
    assert paths.character(tmp_path, "fox").exists()
    assert not paths.narration(tmp_path).exists()


def test_cleanup_refuses_a_path_that_is_not_a_project(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(FileNotFoundError):
        cleanup_project(tmp_path / "nope")
