"""Clear generated project artifacts while keeping the sources.

The layout does the work here. Everything a run produces lives under one of a
handful of directories, so cleanup is "remove these five" rather than the old
"remove everything except a list of names" — which was the wrong way round, and
quietly deleted anything new that the keep-list had not been told about.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from content_machine import paths

# Generated, and rebuilt by re-running the stage that made it.
GENERATED_DIRS = ("audio", "render", "build", "out", ".cache", "logs")


def cleanup_project(project_dir: Path, keep_plan: bool = False) -> list[str]:
    """Remove generated artifacts. Returns the names removed, sorted.

    ``keep_plan`` keeps ``plan/`` — the LLM passes are the slow, expensive part
    of a rebuild, and they are also the part a person edits by hand.
    """
    project_dir = Path(project_dir)
    if not project_dir.is_dir():
        raise FileNotFoundError(f"Not a project directory: {project_dir}")

    targets = list(GENERATED_DIRS)
    if not keep_plan:
        targets.append("plan")

    removed: list[str] = []
    for name in targets:
        path = project_dir / name
        if not path.exists():
            continue
        shutil.rmtree(path)
        removed.append(name)

    # Stragglers from the old flat layout, and editor droppings.
    for path in sorted(project_dir.iterdir(), key=lambda p: p.name.lower()):
        if path.name in KEEP_FILES or path.name in targets or (
            keep_plan and path.name == "plan"
        ):
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(path.name)
    return sorted(removed)


# The two files a project cannot be rebuilt from anything else, plus the shape
# it was bound to — a decision, not an artifact.
KEEP_FILES = frozenset({"script.txt", "style_brief.txt", "profile.txt"})
