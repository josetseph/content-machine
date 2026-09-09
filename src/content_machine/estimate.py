"""What a run will cost in time and money, before it is started.

Every constant here was measured on this pipeline, and each carries the run it
came from. Where a figure varies between runs the WORST observed value is used,
because the number exists to answer "can I afford this?" and an estimate that
comes in under is worse than useless.

Measured, September 2026, MiniMax H3 on an RTX PRO 6000 Blackwell:

* speech rate   176-word script -> 55.8 s of finished video. The old 150 wpm
  guess put that at 70.4 s, 26% long, because Qwen3-TTS reads nearer 190 wpm.
* render        7.03 s per frame, twice, on 1305 and 1322 frame runs — 2h33m
  and 2h35m. The code assumed 8.71 s/frame extrapolated from a published
  5090 benchmark.
* provisioning  2.8, 5.9, 10.7 and 18.2 minutes across four rentals of the
  same GPU type. Whether the link is fast is luck, so the worst is used.
* pod price     $2.09/hr, read from RunPod rather than guessed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# --- measured ---------------------------------------------------------------
WORDS_PER_MINUTE = 190.0        # Qwen3-TTS, measured; config's 150 was nominal
SECONDS_PER_FRAME = 7.03        # 1305f/2h33m and 1322f/2h35m
PROVISION_MINUTES = 19.0        # worst of 2.8 / 5.9 / 10.7 / 18.2
IMAGE_BATCH_MINUTES = 12.0      # plates + location + thumbnail, one batch
MUSIC_MINUTES = 8.0             # encode + up to two re-rolls + sample + decode
POD_USD_PER_HOUR = 2.09         # RunPod, RTX PRO 6000 Blackwell

# Local, off the clock — no GPU is billing for these.
LOCAL_FIXED_MINUTES = 6.0       # style, characters, title, description, thumbnail
LOCAL_PER_100_WORDS = 4.5       # TTS + align + BookNLP + scenes + motion

SAFETY = 1.15                   # everything above is a median or a worst case


@dataclass(frozen=True)
class Estimate:
    words: int
    video_seconds: float
    shots: int
    frames: int
    local_minutes: float
    gpu_minutes: float
    usd: float

    @property
    def total_minutes(self) -> float:
        return self.local_minutes + self.gpu_minutes

    def lines(self) -> list[str]:
        h = lambda m: f"{m/60:.1f} h" if m >= 90 else f"{m:.0f} min"
        return [
            f"{self.words} words -> ~{self.video_seconds/60:.1f} min of video, "
            f"{self.shots} shots, {self.frames} frames",
            f"  local (no GPU billing)  {h(self.local_minutes)}",
            f"  GPU rental              {h(self.gpu_minutes)}   ${self.usd:.2f}",
            f"  wall clock              {h(self.total_minutes)}",
            f"  (upper estimate: worst provisioning seen, {SAFETY:.0%} margin)",
        ]


def estimate_run(words: int, *, fps: int = 24, per_hour: float | None = None) -> Estimate:
    """Time and money for a script of ``words``, erring high."""
    if words <= 0:
        return Estimate(0, 0.0, 0, 0, 0.0, 0.0, 0.0)

    from content_machine.config import load_config

    cfg = load_config()
    sp = cfg.get("scene_planner") or {}
    per_min = float(sp.get("max_scenes_per_minute") or 8)

    # The video is the narration plus the scored tail held after it.
    outro = float((cfg.get("music") or {}).get("outro_seconds") or 0.0)
    video_seconds = words / WORDS_PER_MINUTE * 60.0 + outro
    shots = max(1, math.ceil(video_seconds / 60.0 * per_min))
    # Clip length is rounded UP onto MiniMax's grid (n % 17 == 5), so frames
    # exceed a plain seconds*fps by up to 16 per shot.
    frames = math.ceil(video_seconds * fps) + 16 * shots

    render = frames * SECONDS_PER_FRAME / 60.0
    gpu = (PROVISION_MINUTES + IMAGE_BATCH_MINUTES + render + MUSIC_MINUTES) * SAFETY
    local = (LOCAL_FIXED_MINUTES + words / 100.0 * LOCAL_PER_100_WORDS) * SAFETY
    rate = POD_USD_PER_HOUR if per_hour is None else per_hour
    return Estimate(words, video_seconds, shots, frames, local, gpu, gpu / 60.0 * rate)
