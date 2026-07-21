from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any

from content_machine.comfy_client import ComfyClient


class InterpClient(ComfyClient):
    def rife_available(self) -> bool:
        try:
            import httpx

            resp = httpx.get(f"{self.base_url}/object_info", timeout=10.0)
            resp.raise_for_status()
            return "RIFE VFI" in resp.json()
        except Exception:
            return False

    def _load_interp_workflow(self) -> dict[str, Any]:
        from content_machine.config import load_config, resolve_path

        cfg = load_config()["comfyui"]
        path = resolve_path(cfg["workflow_interp"])
        return json.loads(path.read_text())

    def interpolate_pair(
        self,
        image_a: Path,
        image_b: Path,
        frame_count: int,
        output_prefix: str,
        dest: Path,
        force: bool = False,
        fps: int = 24,
    ) -> tuple[Path, float]:
        if dest.exists() and not force:
            return dest, 0.0

        self._stage_image(image_a, f"{output_prefix}_a.png")
        self._stage_image(image_b, f"{output_prefix}_b.png")

        wf = copy.deepcopy(self._load_interp_workflow())
        wf["1"]["inputs"]["image"] = f"{output_prefix}_a.png"
        wf["2"]["inputs"]["image"] = f"{output_prefix}_b.png"
        # RIFE expands each consecutive pair by `multiplier` interpolated frames.
        wf["3"]["inputs"]["multiplier"] = max(1, frame_count - 1)
        wf["4"]["inputs"]["fps"] = fps
        wf["6"]["inputs"]["filename_prefix"] = output_prefix

        start = time.time()
        prompt_id = self.queue_prompt(wf)
        self.wait_for_prompt(prompt_id)
        elapsed = time.time() - start

        matches = sorted(self.output_dir.glob(f"**/{output_prefix}*.mp4"))
        if not matches:
            matches = sorted(self.output_dir.glob(f"{output_prefix}*.mp4"))
        if not matches:
            raise FileNotFoundError(f"No interpolated video for {output_prefix}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(matches[-1], dest)
        return dest, elapsed

    def _stage_image(self, src: Path, name: str) -> None:
        self.input_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, self.input_dir / name)
