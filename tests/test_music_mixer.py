from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from content_machine.audio_utils import find_ffmpeg, get_audio_duration
from content_machine.models import MusicCue, MusicPlan
from content_machine.music_mixer import (
    _trim_to,
    build_soundtrack,
    outro_seconds,
    soundtrack_path,
)


def _tone(path: Path, seconds: float, freq: int = 220) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [find_ffmpeg(), "-y", "-f", "lavfi", "-i",
         f"sine=frequency={freq}:duration={seconds}", str(path)],
        capture_output=True, check=True,
    )
    return path


def _plan(cue_seconds: float = 4.0, n: int = 2, outro: float = 3.0) -> MusicPlan:
    cues = [
        MusicCue(index=i, start=i * cue_seconds, end=(i + 1) * cue_seconds, caption="x")
        for i in range(n)
    ]
    return MusicPlan(
        cues=cues,
        outro=MusicCue(
            index=n, start=n * cue_seconds, end=n * cue_seconds + outro, caption="x"
        ),
    )


def test_outro_seconds_reads_the_plan():
    assert outro_seconds(_plan(outro=12.0)) == pytest.approx(12.0)
    assert outro_seconds(MusicPlan()) == 0.0


def test_trim_cuts_a_long_cue_to_length(tmp_path: Path):
    src = _tone(tmp_path / "long.flac", 10.0)
    out = _trim_to(src, tmp_path / "out.flac", 4.0)
    assert get_audio_duration(out) == pytest.approx(4.0, abs=0.15)


def test_trim_loops_a_short_cue_rather_than_leaving_a_hole(tmp_path: Path):
    """Cues routinely come back shorter than requested — duration is a container
    the model fills as it likes."""
    src = _tone(tmp_path / "short.flac", 2.0)
    out = _trim_to(src, tmp_path / "out.flac", 7.0)
    assert get_audio_duration(out) == pytest.approx(7.0, abs=0.2)


@pytest.mark.parametrize("duck", [True, False])
def test_soundtrack_runs_narration_plus_outro_exactly_once(tmp_path: Path, duck: bool):
    narration = _tone(tmp_path / "audio.flac", 12.0, freq=300)
    plan = _plan(cue_seconds=5.0, n=2, outro=3.0)
    for cue in plan.all_cues():
        _tone(tmp_path / "music" / f"cue_{cue.index:03d}.flac", 6.0)

    with patch(
        "content_machine.music_mixer._cfg",
        return_value={"bed_gain_db": -20, "duck": duck},
    ), patch(
        "content_machine.video_assembler._find_audio", return_value=narration
    ):
        out = build_soundtrack(tmp_path, plan=plan)

    assert out == soundtrack_path(tmp_path)
    # narration (12s) + outro (3s), not narration + 2x outro
    assert get_audio_duration(out) == pytest.approx(15.0, abs=0.4)


def test_soundtrack_is_skipped_when_it_already_exists(tmp_path: Path):
    narration = _tone(tmp_path / "audio.flac", 4.0)
    dest = _tone(soundtrack_path(tmp_path), 1.0)
    before = dest.read_bytes()

    with patch("content_machine.video_assembler._find_audio", return_value=narration):
        build_soundtrack(tmp_path, plan=_plan())

    assert dest.read_bytes() == before


def test_missing_cue_is_a_clear_error(tmp_path: Path):
    narration = _tone(tmp_path / "audio.flac", 4.0)
    with patch("content_machine.video_assembler._find_audio", return_value=narration):
        with pytest.raises(FileNotFoundError, match="cue"):
            build_soundtrack(tmp_path, plan=_plan())
