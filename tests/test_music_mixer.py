from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from content_machine import paths
from content_machine.audio_utils import find_ffmpeg, get_audio_duration
from content_machine.models import MusicCue, MusicPlan
from content_machine.models import MotionBeat, MotionPlan
from content_machine.music_mixer import (
    _trim_to,
    build_sfx_bed,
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
    paths.ensure_project(tmp_path)
    src = _tone(tmp_path / "long.flac", 10.0)
    out = _trim_to(src, tmp_path / "out.flac", 4.0)
    assert get_audio_duration(out) == pytest.approx(4.0, abs=0.15)


def test_trim_loops_a_short_cue_rather_than_leaving_a_hole(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """Cues routinely come back shorter than requested — duration is a container
    the model fills as it likes."""
    src = _tone(tmp_path / "short.flac", 2.0)
    out = _trim_to(src, tmp_path / "out.flac", 7.0)
    assert get_audio_duration(out) == pytest.approx(7.0, abs=0.2)


@pytest.mark.parametrize("duck", [True, False])
def test_soundtrack_runs_narration_plus_outro_exactly_once(tmp_path: Path, duck: bool):
    paths.ensure_project(tmp_path)
    narration = _tone(tmp_path / "audio.flac", 12.0, freq=300)
    plan = _plan(cue_seconds=5.0, n=2, outro=3.0)
    for cue in plan.all_cues():
        _tone(paths.music_dir(tmp_path) / f"cue_{cue.index:03d}.flac", 6.0)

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
    paths.ensure_project(tmp_path)
    narration = _tone(tmp_path / "audio.flac", 4.0)
    dest = _tone(soundtrack_path(tmp_path), 1.0)
    before = dest.read_bytes()

    with patch("content_machine.video_assembler._find_audio", return_value=narration):
        build_soundtrack(tmp_path, plan=_plan())

    assert dest.read_bytes() == before


def test_missing_cue_is_a_clear_error(tmp_path: Path):
    paths.ensure_project(tmp_path)
    narration = _tone(tmp_path / "audio.flac", 4.0)
    with patch("content_machine.video_assembler._find_audio", return_value=narration):
        with pytest.raises(FileNotFoundError, match="cue"):
            build_soundtrack(tmp_path, plan=_plan())


# --- clip foley ------------------------------------------------------------


def _clip_with_audio(path: Path, seconds: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            find_ffmpeg(), "-y",
            "-f", "lavfi", "-i", f"testsrc=size=64x64:rate=24:duration={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=880:duration={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(path),
        ],
        capture_output=True, check=True,
    )
    return path


def _silent_clip(path: Path, seconds: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            find_ffmpeg(), "-y",
            "-f", "lavfi", "-i", f"testsrc=size=64x64:rate=24:duration={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        capture_output=True, check=True,
    )
    return path


def _motion_plan(tmp_path: Path, starts: list[float]) -> MotionPlan:
    paths.ensure_project(tmp_path)
    plan = MotionPlan(
        beats=[
            MotionBeat(
                scene_id=i, start=s, end=s + 3.0, seconds=3.0, frames=73,
                subject_motion="x", camera="x", hold="x",
                ambience="x", effects="x",
            )
            for i, s in enumerate(starts)
        ]
    )
    (paths.motion_plan(tmp_path)).write_text(plan.model_dump_json())
    return plan


def test_no_foley_bed_without_a_motion_plan(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """Projects with no motion mix exactly as they did before."""
    assert build_sfx_bed(tmp_path, tmp_path / "sfx.flac", duration=10.0) is None


def test_no_foley_bed_when_no_clip_has_rendered(tmp_path: Path):
    paths.ensure_project(tmp_path)
    _motion_plan(tmp_path, [0.0, 4.0])
    assert build_sfx_bed(tmp_path, tmp_path / "sfx.flac", duration=10.0) is None


def test_foley_bed_places_each_clip_at_its_own_cut_in(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """LTX foley is already sub-frame accurate inside its clip, so placement is
    the only thing the mixer has to get right."""
    _motion_plan(tmp_path, [0.0, 6.0])
    _clip_with_audio(paths.clip(tmp_path, 0), 3.0)
    _clip_with_audio(paths.clip(tmp_path, 1), 3.0)

    bed = build_sfx_bed(tmp_path, paths.music_dir(tmp_path) / "_work" / "sfx.flac", duration=12.0)

    assert bed is not None
    # Second clip starts at 6s and runs 3s: the bed has to reach at least 9s.
    assert get_audio_duration(bed) == pytest.approx(9.0, abs=0.4)


def test_a_clip_that_came_back_silent_is_skipped_not_fatal(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """A clip whose audio pass failed still plays; referencing its missing
    stream would abort the whole mix."""
    _motion_plan(tmp_path, [0.0, 6.0])
    _silent_clip(paths.clip(tmp_path, 0), 3.0)
    _clip_with_audio(paths.clip(tmp_path, 1), 3.0)

    bed = build_sfx_bed(tmp_path, paths.music_dir(tmp_path) / "_work" / "sfx.flac", duration=12.0)
    assert bed is not None


def test_soundtrack_mixes_foley_through_the_same_ducking_chain(tmp_path: Path):
    paths.ensure_project(tmp_path)
    narration = _tone(tmp_path / "audio.flac", 12.0, freq=300)
    plan = _plan(cue_seconds=5.0, n=2, outro=3.0)
    for cue in plan.all_cues():
        _tone(paths.music_dir(tmp_path) / f"cue_{cue.index:03d}.flac", 6.0)
    _motion_plan(tmp_path, [0.0, 6.0])
    _clip_with_audio(paths.clip(tmp_path, 0), 3.0)
    _clip_with_audio(paths.clip(tmp_path, 1), 3.0)

    with patch(
        "content_machine.music_mixer._cfg",
        return_value={"bed_gain_db": -20, "duck": True, "sfx_enabled": True,
                      "sfx_gain_db": -8},
    ), patch("content_machine.video_assembler._find_audio", return_value=narration):
        out = build_soundtrack(tmp_path, plan=plan)

    # Length is still narration + outro: foley rides inside, it does not extend.
    assert get_audio_duration(out) == pytest.approx(15.0, abs=0.4)


def test_foley_can_be_turned_off(tmp_path: Path):
    paths.ensure_project(tmp_path)
    narration = _tone(tmp_path / "audio.flac", 8.0, freq=300)
    plan = _plan(cue_seconds=4.0, n=2, outro=2.0)
    for cue in plan.all_cues():
        _tone(paths.music_dir(tmp_path) / f"cue_{cue.index:03d}.flac", 5.0)
    _motion_plan(tmp_path, [0.0])
    _clip_with_audio(paths.clip(tmp_path, 0), 3.0)

    with patch(
        "content_machine.music_mixer._cfg",
        return_value={"bed_gain_db": -20, "duck": True, "sfx_enabled": False},
    ), patch("content_machine.video_assembler._find_audio", return_value=narration):
        out = build_soundtrack(tmp_path, plan=plan)

    assert get_audio_duration(out) == pytest.approx(10.0, abs=0.4)


def test_a_profile_with_no_end_card_gets_no_outro():
    """The outro plays under the end card. Without one there is nothing to
    show for those seconds, and the assembler covers the gap by holding the
    last scene — twelve seconds of frozen frame after the story ended, under
    music still playing.
    """
    from content_machine import profiles
    from content_machine.models import MusicCue, MusicPlan
    from content_machine.music_mixer import outro_seconds

    plan = MusicPlan(
        bpm=90, keyscale="C major", cues=[],
        outro=MusicCue(index=0, start=40.0, end=52.0, caption="outro"),
    )
    try:
        profiles.set_active_profile("shorts")
        assert outro_seconds(plan) == 0.0
        profiles.set_active_profile("landscape")
        assert outro_seconds(plan) == 12.0
    finally:
        profiles.set_active_profile(None)
