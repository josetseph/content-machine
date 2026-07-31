"""Clear generated project artifacts while keeping source briefs and voice assets."""

from __future__ import annotations

import shutil
from pathlib import Path

# Kept after cleanup — everything else under the project dir is removed.
KEEP_FILES = frozenset(
    {
        "script.txt",
        "style.yaml",
        "style_brief.txt",
        "voice.yaml",
        "voice_brief.txt",
    }
)
KEEP_DIRS = frozenset({"voices"})


def cleanup_project(project_dir: Path) -> list[str]:
    """Remove generated artifacts from a project directory.

    Keeps only: script.txt, style.yaml, style_brief.txt, voice.yaml,
    voice_brief.txt, and the voices/ folder. Returns sorted names removed.
    """
    project_dir = Path(project_dir)
    if not project_dir.is_dir():
        raise FileNotFoundError(f"Not a project directory: {project_dir}")

    removed: list[str] = []
    for path in sorted(project_dir.iterdir(), key=lambda p: p.name.lower()):
        name = path.name
        if name in KEEP_FILES or name in KEEP_DIRS:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(name)
    return removed
