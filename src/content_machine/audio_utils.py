from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def _find_tool(name: str, extra_paths: tuple[str, ...]) -> str:
    # PATH lookup first; bare Path(name).exists() would match a non-executable
    # file in whatever the current working directory happens to be.
    found = shutil.which(name)
    if found:
        return found
    for candidate in extra_paths:
        if Path(candidate).is_file():
            return candidate
    raise RuntimeError(f"{name} not found. Install with: brew install ffmpeg")


_FFMPEG_FALLBACKS = ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg")

# Where a hand-installed static build (e.g. evermeet.cx) is likely to live. These
# are preferred over the PATH binary *only* when they support libass and it does
# not — Homebrew bottles are sometimes built without it, which silently disables
# caption burn-in.
_STATIC_FFMPEG_CANDIDATES = (
    "/opt/ffmpeg/bin/ffmpeg",
    "/usr/local/opt/ffmpeg/bin/ffmpeg",
    str(Path.home() / "bin" / "ffmpeg"),
    str(Path.home() / ".local" / "bin" / "ffmpeg"),
)


def _has_ass_filter(binary: str) -> bool:
    try:
        result = subprocess.run(
            [binary, "-hide_banner", "-filters"],
            capture_output=True, text=True, check=False, timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    blob = (result.stdout or "") + (result.stderr or "")
    for line in blob.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] in ("ass", "subtitles"):
            return True
    return False


def find_ffmpeg() -> str:
    """Preferred ffmpeg, favouring a build that can burn subtitles.

    ``video.captions.ffmpeg_path`` in config wins outright. Otherwise the PATH
    binary is used unless it lacks libass and a known static build has it.
    """
    from content_machine.config import load_config

    try:
        configured = (
            ((load_config().get("video") or {}).get("captions") or {}).get("ffmpeg_path")
        )
    except Exception:
        configured = None
    if configured and Path(str(configured)).is_file():
        return str(configured)

    primary = _find_tool("ffmpeg", _FFMPEG_FALLBACKS)
    if _has_ass_filter(primary):
        return primary
    for candidate in _STATIC_FFMPEG_CANDIDATES:
        if Path(candidate).is_file() and _has_ass_filter(candidate):
            return candidate
    return primary


def find_ffprobe() -> str:
    return _find_tool("ffprobe", ("/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe"))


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


def has_audio_stream(media_path: Path) -> bool:
    """True when the file carries at least one audio stream.

    A generated clip whose audio pass failed still plays as video, so this is
    checked before a filtergraph references ``[n:a]`` (which would abort the
    whole mix rather than skip one clip).
    """
    try:
        ffprobe = find_ffprobe()
    except RuntimeError:
        return False
    probe = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(probe.stdout.strip())


def extract_audio_track(media_path: Path, output_path: Path) -> Path | None:
    """Demux a clip's audio to its own file, or None when it has none.

    The video model bakes its foley into the clip. Demuxing is what turns "audio you cannot
    level" into a track that goes through the same ducking chain as the music.
    """
    if not has_audio_stream(media_path):
        return None
    ffmpeg = find_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(media_path),
            "-vn", "-map", "0:a:0", str(output_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extract failed: {result.stderr}")
    return output_path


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
