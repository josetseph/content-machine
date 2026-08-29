"""The motion path through the assembler, exercised against real ffmpeg.

These are the checks that a unit test on strings cannot make: segments cut from
generated clips have to be byte-compatible with segments cut from stills,
because the final mux stream-copies them through the concat demuxer.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


from content_machine.audio_utils import find_ffmpeg, find_ffprobe, has_audio_stream
from content_machine.models import ImageManifestEntry
from content_machine.video_assembler import (
    _encode_clip,
    _hold_image,
    _motion_clip_for,
)
from content_machine.video_client import clip_path


def _clip(path: Path, seconds: float, *, fps: int = 24, size: str = "320x176") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            find_ffmpeg(), "-y",
            "-f", "lavfi", "-i", f"testsrc=size={size}:rate={fps}:duration={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(path),
        ],
        capture_output=True, check=True,
    )
    return path


def _still(path: Path, size: str = "320x176") -> Path:
    subprocess.run(
        [
            find_ffmpeg(), "-y",
            "-f", "lavfi", "-i", f"color=c=blue:size={size}",
            "-frames:v", "1", str(path),
        ],
        capture_output=True, check=True,
    )
    return path


def _probe(path: Path, entries: str, stream: str = "v") -> str:
    out = subprocess.run(
        [
            find_ffprobe(), "-v", "error",
            "-select_streams", stream, "-count_frames",
            "-show_entries", entries,
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def _frames(path: Path) -> int:
    return int(_probe(path, "stream=nb_read_frames"))


def test_clip_is_cut_to_exactly_the_window(tmp_path: Path):
    """Clip lengths round up to a valid LTX frame count, so a clip is routinely
    a fraction longer than its beat. The overhang is trimmed at the cut."""
    clip = _clip(tmp_path / "clip.mp4", 3.0)
    out = _encode_clip(clip, 48, 640, 360, 24, tmp_path / "clips", 0)
    assert _frames(out) == 48


def test_a_window_longer_than_its_clip_freezes_rather_than_going_black(tmp_path: Path):
    """A beat that could not be split below the five-second ceiling is the one
    case where a frame is held — better than black, and it is logged upstream."""
    clip = _clip(tmp_path / "clip.mp4", 2.0)
    out = _encode_clip(clip, 120, 640, 360, 24, tmp_path / "clips", 0)
    assert _frames(out) == 120


def test_clip_segments_match_still_segments_for_stream_copy(tmp_path: Path):
    """The final mux concatenates segments with -c:v copy; a mismatch in size,
    fps or pixel format corrupts the join instead of failing loudly."""
    clip_seg = _encode_clip(
        _clip(tmp_path / "clip.mp4", 3.0), 48, 640, 360, 24, tmp_path / "clips", 0
    )
    still_seg = _hold_image(
        _still(tmp_path / "still.png"), 48, 640, 360, 24, tmp_path / "clips", 1
    )

    fields = "stream=width,height,pix_fmt,codec_name,r_frame_rate"
    assert _probe(clip_seg, fields) == _probe(still_seg, fields)

    concat = tmp_path / "list.txt"
    concat.write_text(f"file '{clip_seg}'\nfile '{still_seg}'\n")
    joined = tmp_path / "joined.mp4"
    subprocess.run(
        [
            find_ffmpeg(), "-y", "-f", "concat", "-safe", "0",
            "-i", str(concat), "-c:v", "copy", str(joined),
        ],
        capture_output=True, check=True,
    )
    assert _frames(joined) == 96


def test_clip_audio_is_left_out_of_the_segment(tmp_path: Path):
    """Foley is mixed into the soundtrack with a level on it, not carried in the
    video segments where it could not be ducked."""
    clip = _clip(tmp_path / "clip.mp4", 3.0)
    assert has_audio_stream(clip)
    out = _encode_clip(clip, 48, 640, 360, 24, tmp_path / "clips", 0)
    assert not has_audio_stream(out)


def test_encode_is_skipped_when_nothing_changed(tmp_path: Path):
    clip = _clip(tmp_path / "clip.mp4", 3.0)
    first = _encode_clip(clip, 48, 640, 360, 24, tmp_path / "clips", 0)
    stamp = first.stat().st_mtime_ns
    again = _encode_clip(clip, 48, 640, 360, 24, tmp_path / "clips", 0)
    assert again.stat().st_mtime_ns == stamp


def test_a_changed_window_re_encodes(tmp_path: Path):
    clip = _clip(tmp_path / "clip.mp4", 3.0)
    _encode_clip(clip, 48, 640, 360, 24, tmp_path / "clips", 0)
    out = _encode_clip(clip, 60, 640, 360, 24, tmp_path / "clips", 0)
    assert _frames(out) == 60


def _entry(scene_id: int = 3) -> ImageManifestEntry:
    return ImageManifestEntry(
        start=0.0, end=3.0, filename=f"scene_{scene_id:03d}.png", scene_id=scene_id
    )


def test_a_missing_clip_falls_back_to_the_still(tmp_path: Path):
    """A clip that OOMed, or came out as morph soup and was deleted, must not
    take the whole video down with it."""
    assert _motion_clip_for(tmp_path, _entry(), min_frames=48) is None


def test_an_empty_clip_file_is_treated_as_missing(tmp_path: Path):
    dest = clip_path(tmp_path, 3)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"")
    assert _motion_clip_for(tmp_path, _entry(), min_frames=48) is None


def test_a_rendered_clip_is_used(tmp_path: Path):
    clip = _clip(clip_path(tmp_path, 3), 2.0)
    assert _motion_clip_for(tmp_path, _entry(), min_frames=48) == clip


def test_a_rendered_clip_does_not_need_a_still_to_fall_back_on(tmp_path):
    """Reference-to-video renders from plates and a prompt and produces no
    stills, so requiring one up front killed a run in which every clip had
    actually succeeded."""
    import inspect

    from content_machine import video_assembler

    src = inspect.getsource(video_assembler)
    body = src[src.index("segment_files: list[Path] = []"):]
    clip_at = body.index("_motion_clip_for(")
    still_at = body.index("resolve_image_png(")
    assert clip_at < still_at, (
        "the still must be resolved only after the clip lookup fails, or a "
        "flow that produces no stills cannot assemble"
    )
