from __future__ import annotations

import os

from content_machine.config import find_repo_root

_env_loaded = False


def load_env_file() -> None:
    """Load repo-root `.env` into os.environ (does not override existing vars)."""
    global _env_loaded
    if _env_loaded:
        return
    _env_loaded = True
    root = find_repo_root()
    if root is None:
        return
    path = root / ".env"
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
