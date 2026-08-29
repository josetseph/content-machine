from __future__ import annotations

import copy
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

_config_cache: dict[str, Any] | None = None
_repo_root_cache: Path | None | bool = False  # False = not searched yet

# Present only in a repo checkout, never in site-packages.
_REPO_MARKER = Path("config") / "default.yaml"


def find_repo_root() -> Path | None:
    """Locate the repo checkout, or None when running from an installed package.

    Walks up from this file (editable installs), then from the current working
    directory (installed package invoked inside a checkout).
    """
    global _repo_root_cache
    if _repo_root_cache is not False:
        return _repo_root_cache
    for base in (Path(__file__).resolve(), Path.cwd().resolve()):
        for candidate in (base, *base.parents):
            if (candidate / _REPO_MARKER).is_file():
                _repo_root_cache = candidate
                return candidate
    _repo_root_cache = None
    return None


def repo_root() -> Path:
    root = find_repo_root()
    if root is None:
        raise RuntimeError(
            "content-machine repo checkout not found (no config/default.yaml in "
            "any parent of the package or the current directory). Run from a "
            "checkout, or use packaged defaults via load_config()."
        )
    return root


def _packaged_data() -> Path | None:
    """content_machine/data/ shipped in the wheel (absent in editable installs)."""
    try:
        data = Path(str(resources.files("content_machine") / "data"))
    except (ModuleNotFoundError, TypeError):
        return None
    return data if data.is_dir() else None


def load_raw_config() -> dict[str, Any]:
    """The config file as written, with no profile overlay applied.

    Only ``profiles`` itself should need this — everything else wants
    ``load_config()``, which resolves the active profile first.
    """
    global _config_cache
    from content_machine.env import load_env_file

    load_env_file()
    if _config_cache is None:
        root = find_repo_root()
        if root is not None:
            path = root / _REPO_MARKER
        else:
            data = _packaged_data()
            if data is None or not (data / "default.yaml").is_file():
                raise RuntimeError(
                    "No config found: neither a repo checkout with "
                    "config/default.yaml nor packaged defaults are available."
                )
            path = data / "default.yaml"
        with path.open() as f:
            _config_cache = yaml.safe_load(f)
    # Deep copy so a caller mutating its view can't poison the cache.
    return copy.deepcopy(_config_cache)


def load_config() -> dict[str, Any]:
    """Parse the project config once per process; callers get a fresh copy.

    Prefers config/default.yaml from the repo checkout; falls back to the copy
    packaged into the wheel (content_machine/data/default.yaml). Two overlays
    are applied before the copy is returned, in this order:

    * the execution target (local / remote) — what quality this run may ask for
    * the output profile (16:9 / 9:16) — what shape it renders

    Target first, because a target may raise a profile's render size and the
    profile has to read the raised value. Everything downstream reads ordinary
    config keys and never learns that either overlay ran.
    """
    from content_machine.profiles import apply_profile_overlay
    from content_machine.targets import apply_target_overlay

    return apply_profile_overlay(apply_target_overlay(load_raw_config()))


def invalidate_config_cache() -> None:
    """Drop the parsed config so the next read re-applies the overlays.

    Needed when the active target changes mid-process: the overlay is baked into
    the returned dict, so a stale cache would serve local settings to a remote
    run — which is the failure that looks like a rented GPU rendering at the
    quality of a laptop.
    """
    global _config_cache
    _config_cache = None


def resolve_path(path: str | Path) -> Path:
    """Resolve a config-relative path.

    Absolute paths pass through. Relative paths resolve against the repo
    checkout when one exists; otherwise against packaged data (read-only
    assets like comfy-ui workflows) when present there, else the cwd.
    """
    p = Path(path)
    if p.is_absolute():
        return p
    root = find_repo_root()
    if root is not None:
        return root / p
    data = _packaged_data()
    if data is not None and (data / p).exists():
        return data / p
    return Path.cwd() / p


def default_motion_mode() -> str:
    return load_config().get("video", {}).get("motion_mode", "scene")
