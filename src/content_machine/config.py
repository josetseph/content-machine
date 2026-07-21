from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config() -> dict[str, Any]:
    from content_machine.env import load_env_file

    load_env_file()
    path = repo_root() / "config" / "default.yaml"
    with path.open() as f:
        return yaml.safe_load(f)


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return repo_root() / p


def default_motion_mode() -> str:
    return load_config().get("video", {}).get("motion_mode", "scene")
