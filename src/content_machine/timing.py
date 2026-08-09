from __future__ import annotations

import hashlib
import re
import unicodedata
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
    # Strip accents (José → jose) so distinct names don't collapse to the same
    # slug; fully non-Latin names fall back to a stable hash instead of "scene".
    ascii_text = (
        unicodedata.normalize("NFKD", str(text))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_text.lower()).strip("_")
    if not slug and str(text).strip():
        slug = "x" + hashlib.sha256(str(text).encode()).hexdigest()[:8]
    return slug[:max_len] or "scene"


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


def estimate_speech_duration(word_count: int, words_per_minute: float = 150.0) -> float:
    if word_count <= 0:
        return 0.0
    return (word_count / words_per_minute) * 60.0
