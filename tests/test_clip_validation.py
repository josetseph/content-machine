"""A pulled clip must be playable before it counts as collected.

Collection pulled on existence alone and stamped the signature immediately. A
clip exists the instant ComfyUI creates its container, well before the moov
atom that makes it playable is written, so two 48-byte stubs were recorded as
finished clips. They were logged at "0.0 MB", marked current so a resume would
skip re-rendering them, and discovered at assembly — an hour of GPU time later,
with the pod that could have re-rendered them already deleted.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from content_machine.audio_utils import find_ffmpeg
from content_machine.models import MotionBeat
from content_machine.video_client import _clip_is_complete


def _beat(seconds: float = 2.0) -> MotionBeat:
    return MotionBeat(
        scene_id=1, start=0.0, end=seconds, seconds=seconds, frames=48
    )


def _make_clip(path: Path, seconds: float) -> Path:
    subprocess.run(
        [
            find_ffmpeg(), "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c=black:s=64x64:d={seconds}",
            "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def test_a_real_clip_of_the_right_length_passes(tmp_path):
    clip = _make_clip(tmp_path / "ok.mp4", 2.0)
    assert _clip_is_complete(clip, _beat(2.0))


def test_the_48_byte_stub_is_rejected(tmp_path):
    """The exact failure: a container with no moov atom."""
    stub = tmp_path / "stub.mp4"
    stub.write_bytes(b"\x00" * 48)
    assert not _clip_is_complete(stub, _beat(4.46))


def test_a_missing_file_is_rejected(tmp_path):
    assert not _clip_is_complete(tmp_path / "nope.mp4", _beat())


def test_a_truncated_clip_is_rejected(tmp_path):
    """Half a real mp4 — plausible size, still unplayable."""
    clip = _make_clip(tmp_path / "cut.mp4", 3.0)
    data = clip.read_bytes()
    clip.write_bytes(data[: len(data) // 2])
    assert not _clip_is_complete(clip, _beat(3.0))


def test_a_clip_of_the_wrong_length_is_rejected(tmp_path):
    """A leftover from another beat is not this beat's clip."""
    clip = _make_clip(tmp_path / "short.mp4", 0.5)
    assert not _clip_is_complete(clip, _beat(5.0))


def test_frame_grid_rounding_is_tolerated(tmp_path):
    """The grid rounds durations; this checks for stubs, not encoder drift."""
    clip = _make_clip(tmp_path / "near.mp4", 2.1)
    assert _clip_is_complete(clip, _beat(2.0))


def test_collection_does_not_stamp_before_validating():
    """Order matters: a stamped stub is treated as current by resume."""
    import inspect

    from content_machine import video_client

    src = inspect.getsource(video_client._collect_clip)
    assert src.index("_clip_is_complete") < src.index("clip_meta_path"), (
        "the signature must not be written before the clip is known good"
    )
