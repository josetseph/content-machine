from content_machine import paths
from content_machine.script_preview import preview_script_duration


def test_preview_script_duration_does_not_write_alignment(tmp_path):
    paths.ensure_project(tmp_path)
    project = tmp_path / "proj"
    project.mkdir()
    (paths.script(project)).write_text(
        "The farmer walked across the field. He stopped at the forest edge."
    )
    info = preview_script_duration(project)
    assert info["word_count"] > 0
    assert info["estimated_seconds"] > 0
    assert not (paths.aligned(project)).exists()
