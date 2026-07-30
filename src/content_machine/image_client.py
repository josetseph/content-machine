from __future__ import annotations

from content_machine.comfy_client import ComfyClient
from content_machine.config import load_config

# Plain txt2img backends (same prompt shape; different Comfy workflows).
_BACKEND_ALIASES = {
    "zimage": "zimage",
    "z": "zimage",
    "krea2": "krea2",
    "krea": "krea2",
}


def resolve_image_backend(backend: str | None = None) -> str:
    """Normalize backend name. None → config image_backend (default zimage)."""
    if backend and str(backend).strip():
        key = str(backend).strip().lower().replace("-", "").replace("_", "")
        if key in _BACKEND_ALIASES:
            return _BACKEND_ALIASES[key]
        raise ValueError(
            f"Unknown image backend {backend!r}. Use 'zimage' or 'krea2'."
        )
    cfg = load_config().get("comfyui") or {}
    raw = str(cfg.get("image_backend") or "zimage").strip().lower() or "zimage"
    key = raw.replace("-", "").replace("_", "")
    return _BACKEND_ALIASES.get(key, raw)


def get_image_client(backend: str | None = None) -> ComfyClient:
    return ComfyClient(backend=resolve_image_backend(backend))
