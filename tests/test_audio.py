from pathlib import Path

from content_machine import paths
from content_machine.align import align_script_proportional
from content_machine.audio_utils import get_audio_duration
from content_machine.config import repo_root


def test_get_audio_duration_sample():
    audio = repo_root() / "sample" / "audio.ogg"
    if not audio.exists():
        return
    duration = get_audio_duration(audio)
    assert duration > 10


def test_proportional_align(tmp_path: Path):
    paths.ensure_project(tmp_path)
    script = paths.script(tmp_path)
    script.write_text("First sentence here. Second sentence here.")
    audio = repo_root() / "sample" / "audio.ogg"
    if not audio.exists():
        return
    import shutil

    audio_copy = tmp_path / "audio.ogg"
    shutil.copy2(audio, audio_copy)
    result = align_script_proportional(script, audio_copy, tmp_path / "aligned.json")
    assert len(result.sentences) == 2
    assert result.total_duration > 0
