from __future__ import annotations

from content_machine.comfy_client import ComfyClient


def get_image_client() -> ComfyClient:
    return ComfyClient()
