from pathlib import Path
from unittest.mock import patch

from content_machine import paths
from content_machine.align import align_script_proportional


def test_proportional_packs_speech_but_keeps_full_audio_timeline(tmp_path: Path):
    paths.ensure_project(tmp_path)
    script = paths.script(tmp_path)
    script.write_text("Short first sentence. Second one here.")
    audio = tmp_path / "audio.ogg"
    audio.write_bytes(b"fake")

    with patch("content_machine.audio_utils.get_audio_duration", return_value=400.0):
        result = align_script_proportional(script, audio, tmp_path / "aligned.json")

    # Speech is capped to an estimate; timeline length stays the full audio file.
    assert result.sentences[-1].end < 60
    assert result.total_duration == 400.0
    assert len(result.words) >= 4
