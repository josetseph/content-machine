from __future__ import annotations

from pathlib import Path
from typing import Protocol


class VideoGenerator(Protocol):
    def generate_from_image(
        self,
        image_path: Path,
        motion_prompt: str,
        duration_sec: float,
        seed: int,
    ) -> Path: ...

    def generate_from_text(
        self,
        prompt: str,
        duration_sec: float,
        seed: int,
    ) -> Path: ...


class DeferredVideoGenerator:
    """img2vid deferred — local LTX/Wan not viable on M3 Max."""

    def generate_from_image(self, image_path: Path, motion_prompt: str, duration_sec: float, seed: int) -> Path:
        raise NotImplementedError(
            "img2vid is deferred on local Mac. Use motion_mode frame or keyframe, "
            "or configure a remote GPU backend."
        )

    def generate_from_text(self, prompt: str, duration_sec: float, seed: int) -> Path:
        raise NotImplementedError("text2vid is deferred.")
