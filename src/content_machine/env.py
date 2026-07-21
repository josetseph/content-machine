from __future__ import annotations

import os
from pathlib import Path

from content_machine.config import repo_root


def load_env_file() -> None:
    """Load repo-root `.env` into os.environ (does not override existing vars)."""
    path = repo_root() / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_env(name: str, default: str | None = None) -> str | None:
    load_env_file()
    return os.environ.get(name, default)
