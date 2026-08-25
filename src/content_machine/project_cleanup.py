"""Clear generated project artifacts while keeping source briefs."""

from __future__ import annotations

import shutil
from pathlib import Path

# Kept after cleanup — everything else under the project dir is removed.
KEEP_FILES = frozenset(
    {
        "script.txt",
        "style.yaml",
        "style_brief.txt",
        # The chosen output shape is a decision, not a generated artifact.
        "profile.txt",
    }
)
KEEP_DIRS = frozenset()


def cleanup_project(project_dir: Path) -> list[str]:
    """Remove generated artifacts from a project directory.

    Keeps only: script.txt, style.yaml, and style_brief.txt.
    Returns sorted names removed.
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
