"""Where a run executes, and what quality it is allowed to ask for.

Those are one decision, not two. Every quality setting in this pipeline's
defaults is a concession to a 24 GB M3: a Q5 quantised DiT because nothing
larger fits, a 4B text encoder behind a linear projection because the real 32B
one is 64 GB, four steps with a turbo LoRA because fifty would take a week, and
a render below the model's own native resolution because the curve above it is
superlinear. Those concessions are visible in the output — they are most of why
clips look softer than the model can manage.

A rented GPU has none of those limits, so it inherits none of the concessions.
``--target remote`` swaps the weights for the real ones and the settings for the
ones MiniMax recommends, and nothing downstream learns that anything changed —
same mechanism as output profiles, one layer up.

Local stays exactly as it was. The point is not that local is wrong; it is that
local is what fits, and the two should not be confused for each other.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

_active_name: str | None = None

DEFAULT_TARGET = "local"


@dataclass(frozen=True)
class Target:
    name: str
    label: str
    remote: bool
    overlay: dict[str, Any] = field(default_factory=dict)


def _raw_targets(cfg: dict[str, Any]) -> dict[str, Any]:
    return (cfg.get("targets") or {}).get("options") or {}


def target_from_config(cfg: dict[str, Any], name: str | None = None) -> Target:
    """Build a target from an *unoverlaid* config dict (no load_config call)."""
    options = _raw_targets(cfg)
    chosen = (
        name
        or _active_name
        or str((cfg.get("targets") or {}).get("default") or DEFAULT_TARGET)
    ).strip().lower()
    if chosen not in options:
        known = ", ".join(sorted(options)) or "none configured"
        raise RuntimeError(f"Unknown execution target {chosen!r}. Available: {known}.")
    raw = options[chosen] or {}
    return Target(
        name=chosen,
        label=str(raw.get("label") or chosen),
        remote=bool(raw.get("remote", False)),
        overlay=dict(raw.get("overlay") or {}),
    )


def _assign(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    """Set ``a.b.c`` in a nested dict, creating what is missing.

    Dotted paths rather than nested blocks so an overlay reads as a list of the
    specific things this target changes, and a diff of it is the whole story.
    """
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


def apply_target_overlay(cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge the active target's overlay into ``cfg`` in place.

    Called from ``load_config()`` BEFORE the profile overlay, so a target may
    change a profile's render size and the profile still reads it.
    """
    if not _raw_targets(cfg):
        return cfg
    target = target_from_config(cfg)
    for dotted, value in target.overlay.items():
        _assign(cfg, dotted, value)
    cfg.setdefault("targets", {})["active"] = target.name
    return cfg


def active_target() -> Target:
    from content_machine.config import load_raw_config

    return target_from_config(load_raw_config())


def set_active_target(name: str | None) -> Target:
    """Choose the target for this process. ``None`` restores the default."""
    global _active_name
    _active_name = (name or "").strip().lower() or None
    from content_machine.config import invalidate_config_cache

    invalidate_config_cache()
    return active_target()


def list_targets() -> list[Target]:
    from content_machine.config import load_raw_config

    cfg = load_raw_config()
    return [target_from_config(cfg, name) for name in sorted(_raw_targets(cfg))]


def format_listing() -> str:
    rows = []
    active = active_target().name
    for t in list_targets():
        mark = "*" if t.name == active else " "
        where = "rented GPU" if t.remote else "this machine"
        rows.append(f" {mark} {t.name:<10}{where:<14}{t.label}")
    return "\n".join(rows)


# --- remote endpoint -------------------------------------------------------


def comfy_endpoint(cfg: dict[str, Any] | None = None) -> tuple[str, int]:
    """Host and port for ComfyUI, honouring an SSH tunnel.

    A remote pod is reached through a local tunnel rather than its public proxy
    URL: ComfyUI has no authentication of any kind, and its public URL is a
    remote-execution endpoint for anyone who finds it. Tunnelled, the address
    stays 127.0.0.1 and nothing in the client changes.
    """
    if cfg is None:
        from content_machine.config import load_config

        cfg = load_config()
    comfy = cfg.get("comfyui") or {}
    host = str(os.environ.get("COMFY_HOST") or comfy.get("host") or "127.0.0.1")
    port = int(os.environ.get("COMFY_PORT") or comfy.get("port") or 8188)
    return host, port
