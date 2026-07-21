from __future__ import annotations

import re
from pathlib import Path


def format_timestamp(seconds: float) -> str:
    """Format seconds as MmSSs (e.g. 0m07s, 1m50s)."""
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes}m{secs:02d}s"


def format_time_range(start: float, end: float) -> str:
    return f"{format_timestamp(start)}-{format_timestamp(end)}"


def slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len] or "scene"


def image_basename(start: float, end: float, label: str) -> str:
    """Legacy descriptive name (time + label). Prefer beat_image_basename for jobs."""
    return f"{format_time_range(start, end)}_{slugify(label)}"


def beat_image_basename(beat_id: int) -> str:
    """Legacy alias — prefer scene_image_basename."""
    return f"beat_{int(beat_id):03d}"


def scene_image_basename(scene_id: int) -> str:
    """Stable per-scene filename stem — survives prompt edits so existing images are reused."""
    return f"scene_{int(scene_id):03d}"


def scene_image_filename(scene_id: int) -> str:
    """On-disk PNG name for a scene still."""
    return f"{scene_image_basename(scene_id)}.png"


def resolve_image_png(images_dir: Path, filename: str) -> Path:
    """Resolve manifest/job filename (with or without .png) to the PNG on disk."""
    from pathlib import Path as _Path

    name = filename if filename.lower().endswith(".png") else f"{filename}.png"
    return _Path(images_dir) / name


def keyframe_image_basename(scene_id: int, suffix: str) -> str:
    """Legacy keyframe name: scene_01_a / scene_01_b."""
    tag = suffix if suffix.startswith("_") else f"_{suffix}"
    return f"scene_{int(scene_id):02d}{tag}"


def estimate_speech_duration(word_count: int, words_per_minute: float = 150.0) -> float:
    if word_count <= 0:
        return 0.0
    return (word_count / words_per_minute) * 60.0
