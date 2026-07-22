from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def project_voice_path(project_dir: Path) -> Path:
    return project_dir / "voice.yaml"


def voice_brief_path(project_dir: Path) -> Path:
    return project_dir / "voice_brief.txt"


def save_project_voice(project_dir: Path, data: dict[str, Any]) -> Path:
    path = project_voice_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path


def load_project_voice(project_dir: Path) -> dict[str, Any]:
    """Load project voice.yaml (must exist; use plan-voice to create from voice_brief.txt)."""
    path = project_voice_path(project_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Add {voice_brief_path(project_dir)} and run: "
            f"content-machine plan-voice {project_dir}"
        )
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    if not str(data.get("instruct", "")).strip():
        raise RuntimeError(
            f"{path} has no instruct. Run content-machine plan-voice {project_dir}"
        )
    return data
