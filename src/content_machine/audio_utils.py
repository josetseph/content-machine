from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def find_ffmpeg() -> str:
    for candidate in ("ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(candidate).exists() or shutil.which(candidate):
            return candidate
    raise RuntimeError("ffmpeg not found. Install with: brew install ffmpeg")


def find_ffprobe() -> str:
    for candidate in ("ffprobe", "/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe"):
        if Path(candidate).exists() or shutil.which(candidate):
            return candidate
    raise RuntimeError("ffprobe not found. Install with: brew install ffmpeg")


def get_audio_duration(audio_path: Path) -> float:
    try:
        ffprobe = find_ffprobe()
        probe = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return float(probe.stdout.strip())
    except Exception:
        pass

    try:
        from mutagen import File as MutagenFile

        meta = MutagenFile(audio_path)
        if meta is not None and meta.info is not None and meta.info.length:
            return float(meta.info.length)
    except Exception:
        pass

    raise RuntimeError(
        f"Cannot determine duration for {audio_path}. Install ffmpeg or mutagen."
    )


def trim_audio(
    audio_path: Path,
    duration: float,
    output_path: Path,
) -> Path:
    """Trim audio to duration seconds from the start."""
    ffmpeg = find_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(audio_path),
            "-t", str(duration), "-c", "copy", str(output_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        result = subprocess.run(
            [
                ffmpeg, "-y", "-i", str(audio_path),
                "-t", str(duration), str(output_path),
            ],
            capture_output=True,
            text=True,
        )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg trim failed: {result.stderr}")
    return output_path
