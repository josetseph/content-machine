"""LLM pass: scored music cues for one video.

Deliberately does NOT read the raw script — it needs the story's *shape*, not its
text, so the payload stays a fixed size at any story length:

  * ``story_bible.json``      global arc / motifs / emotional beats (plan-scenes
                              already chunks the script to build this)
  * ``scene_manifest.json``   timed scenes, sliced into cue segments
  * ``style.yaml``            project tone

One LLM call covers every cue, because they must cohere as a set — shared key and
tempo, one palette varied across the story.

Prompting rules and the measurements behind them: docs/acestep-prompting.md.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from content_machine import paths
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import MUSIC_PLANNING_RULES
from content_machine.models import MusicCue, MusicPlan, SceneManifest
from content_machine.project_style import load_project_style

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

MUSIC_PLAN_PATH = "music_plan.json"

# Target cue length. Film-cue convention and ACE-Step's documented 30-180 s
# instrumental sweet spot both land near 1-3 minutes; 150 s sits in both.
_TARGET_CUE_SECONDS = 150.0
_MIN_CUE_SECONDS = 60.0
_MAX_CUE_SECONDS = 180.0

def _outro_seconds() -> float:
    """How far the score runs past the last word.

    Twelve seconds was sized for a held end card — a branded still worth
    looking at. Without one the assembler freezes the final frame instead, and
    twelve seconds of frozen picture reads as the video failing to stop. The
    tail only has to outlast the narration by enough for the music to finish.
    """
    from content_machine.config import load_config

    cfg = load_config().get("music") or {}
    return float(cfg.get("outro_seconds", 3.0))

# Words that make the ACE planner schedule literal silence — measured, not stylistic.
_SPARSE_WORDS = (
    "ambient", "sparse", "minimal", "static", "silence", "silent",
    "empty", "bare", "stripped", "restrained",
)

_KEYSCALE_RE = re.compile(
    r"^(?:[A-G][#b]?)\s+(?:major|minor)$", re.IGNORECASE
)


def music_plan_path(project_dir: Path) -> Path:
    return paths.music_plan(project_dir)


def load_music_plan(project_dir: Path) -> MusicPlan:
    path = music_plan_path(project_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: content-machine plan-music {project_dir}"
        )
    return MusicPlan.model_validate_json(path.read_text())


def cue_count_for(duration: float, scene_count: int) -> int:
    """~1 cue per 150 s, never more cues than scenes to snap to."""
    if duration <= 0:
        return 1
    n = int(round(duration / _TARGET_CUE_SECONDS))
    return max(1, min(n, max(1, scene_count)))


def plan_cue_segments(manifest: SceneManifest) -> list[tuple[float, float]]:
    """Split narration into cue windows on scene boundaries.

    Boundaries land on scene starts — cue changes should fall on story beats,
    never on a stopwatch. Windows are then merged/split to stay inside
    [_MIN_CUE_SECONDS, _MAX_CUE_SECONDS].
    """
    scenes = sorted(manifest.scenes, key=lambda s: float(s.start))
    if not scenes:
        return []
    total = max(float(s.end) for s in scenes)
    n = cue_count_for(total, len(scenes))

    # Pick n boundary scenes spread as evenly as the beats allow.
    starts = [0.0]
    for i in range(1, n):
        ideal = total * i / n
        nearest = min(scenes, key=lambda s: abs(float(s.start) - ideal))
        start = float(nearest.start)
        if start > starts[-1] + 1.0:
            starts.append(start)
    bounds = [*starts, total]

    windows = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    return _enforce_cue_lengths(windows, total)


def _enforce_cue_lengths(
    windows: list[tuple[float, float]], total: float
) -> list[tuple[float, float]]:
    """Merge sub-minimum windows into a neighbour; leave over-long ones alone
    (the stitcher loops their stable interior rather than generating in one go)."""
    if not windows:
        return []
    merged: list[list[float]] = [list(windows[0])]
    for start, end in windows[1:]:
        if end - start < _MIN_CUE_SECONDS and merged:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    # A too-short final window folds back into its predecessor.
    if len(merged) > 1 and merged[-1][1] - merged[-1][0] < _MIN_CUE_SECONDS:
        merged[-2][1] = merged[-1][1]
        merged.pop()
    return [(round(a, 2), round(min(b, total), 2)) for a, b in merged]


def _segment_digest(manifest: SceneManifest, start: float, end: float) -> str:
    """Compact text for one cue window — enough mood signal, bounded length."""
    lines: list[str] = []
    for scene in manifest.scenes:
        if float(scene.end) <= start or float(scene.start) >= end:
            continue
        text = " ".join(
            (scene.cue_text or scene.narration or scene.action or "").split()
        ).strip()
        if text:
            lines.append(text)
    joined = " ".join(lines)
    return joined[:400].rstrip() + ("…" if len(joined) > 400 else "")


def plan_music(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> MusicPlan:
    """LLM pass: per-cue ACE-Step captions + shared bpm/keyscale."""
    project_dir = Path(project_dir)
    out = music_plan_path(project_dir)
    if out.exists() and not force:
        print(f"Skipping plan-music (exists): {out}", flush=True)
        return load_music_plan(project_dir)
    try:
        manifest_path = paths.scenes(project_dir)
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Missing {manifest_path}. Run plan-scenes first so cues can land "
                "on story beats."
            )
        manifest = SceneManifest.model_validate_json(manifest_path.read_text())
        windows = plan_cue_segments(manifest)
        if not windows:
            raise RuntimeError("scene_manifest.json has no scenes to score.")

        style = load_project_style(project_dir)
        bible = _load_bible(project_dir)

        total = windows[-1][1]
        print(
            f"Planning music (LLM): {len(windows)} cues + outro "
            f"over {total / 60:.1f} min...",
            flush=True,
        )

        client = LLMClient()
        client.require_configured_model()
        system = f"{MUSIC_PLANNING_RULES} {_JSON_ONLY}"

        payload: dict[str, Any] = {
            "style_prompt": " ".join(str(style.get("style_prompt", "")).split()).strip(),
            "segments": [
                {
                    "index": i,
                    "start": s,
                    "end": e,
                    "seconds": round(e - s, 1),
                    "story": _segment_digest(manifest, s, e),
                }
                for i, (s, e) in enumerate(windows)
            ],
            "outro_seconds": _outro_seconds(),
            "note": (
                "One bpm and one keyscale for the whole video — cues are crossfaded "
                "into each other. Vary cues by instrumentation, density and mood only. "
                "Every caption must describe continuously dense but unobtrusive music; "
                "words like 'ambient' or 'sparse' make the model produce silence."
            ),
        }
        if bible:
            payload["story_bible"] = bible

        plan: MusicPlan | None = None
        last_error: Exception | None = None
        base_temp = client.temperature
        for attempt in range(1, 4):
            body = dict(payload)
            if last_error is not None:
                body["previous_attempt_rejected"] = True
                body["fix"] = f"{last_error} Return a NEW plan that fixes this."
                client.temperature = min(0.85, base_temp + 0.2 * attempt)
            try:
                data = client.complete_json(system, json.dumps(body, indent=2))
                plan = _assemble_plan(data, windows, project_dir)
                _validate_plan(plan, len(windows))
                break
            except (RuntimeError, ValueError, TypeError) as exc:
                last_error = exc
                plan = None
                print(f"Music plan rejected (attempt {attempt}/3): {exc}", flush=True)
                if attempt < 3:
                    print("Retrying with validation feedback…", flush=True)
        client.temperature = base_temp
        if plan is None:
            assert last_error is not None
            raise last_error

        out.write_text(plan.model_dump_json(indent=2))
        print(f"Wrote music plan → {out}", flush=True)
        print(f"  {plan.bpm} bpm, {plan.keyscale}, {len(plan.cues)} cues + outro", flush=True)
        for cue in plan.cues:
            print(
                f"  cue {cue.index}: {cue.start:.0f}–{cue.end:.0f}s  {cue.mood_reason}",
                flush=True,
            )
        return plan
    finally:
        if unload_after:
            LLMClient().unload_models()


def _load_bible(project_dir: Path) -> dict[str, Any] | None:
    """Reuse plan-scenes' story bible — already a fixed-size summary of the arc."""
    try:
        from content_machine.scene_planner import load_story_bible

        return load_story_bible(project_dir)
    except Exception:
        return None


def _assemble_plan(
    raw: dict, windows: list[tuple[float, float]], project_dir: Path
) -> MusicPlan:
    bpm = _coerce_int(raw.get("bpm"), 80)
    keyscale = " ".join(str(raw.get("keyscale", "")).split()).strip() or "D minor"

    entries = raw.get("cues")
    if not isinstance(entries, list):
        raise RuntimeError("Music plan returned no `cues` list.")

    cues: list[MusicCue] = []
    for i, (start, end) in enumerate(windows):
        entry = entries[i] if i < len(entries) and isinstance(entries[i], dict) else {}
        cues.append(
            MusicCue(
                index=i,
                start=start,
                end=end,
                caption=_clean(entry.get("caption")),
                mood_reason=_clean(entry.get("mood_reason")),
                seed=_stable_seed(project_dir, i),
            )
        )

    outro_raw = raw.get("outro") if isinstance(raw.get("outro"), dict) else {}
    end = windows[-1][1]
    outro = MusicCue(
        index=len(cues),
        start=end,
        end=end + _outro_seconds(),
        caption=_clean(outro_raw.get("caption")),
        mood_reason=_clean(outro_raw.get("mood_reason")),
        seed=_stable_seed(project_dir, len(cues)),
    )
    return MusicPlan(bpm=bpm, keyscale=keyscale, cues=cues, outro=outro)


def _clean(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()


def _coerce_int(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _stable_seed(project_dir: Path, index: int) -> int:
    digest = hashlib.sha256(f"{Path(project_dir).name}|music|{index}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def _validate_plan(plan: MusicPlan, expected_cues: int) -> None:
    if len(plan.cues) != expected_cues:
        raise RuntimeError(
            f"Expected {expected_cues} cues, got {len(plan.cues)}."
        )
    if not (40 <= plan.bpm <= 200):
        raise RuntimeError(f"bpm {plan.bpm} outside a usable range (40–200).")
    if not _KEYSCALE_RE.match(plan.keyscale):
        raise RuntimeError(
            f"keyscale must look like 'D minor' or 'F major', got {plan.keyscale!r}."
        )

    for cue in plan.all_cues():
        label = "outro" if cue is plan.outro else f"cue {cue.index}"
        words = cue.caption.split()
        if len(words) < 20:
            raise RuntimeError(
                f"{label} caption is too thin ({len(words)} words); combine at least "
                "four dimensions (genre, mood, instruments, timbre, production)."
            )
        lowered = cue.caption.lower()
        hits = [w for w in _SPARSE_WORDS if re.search(rf"\b{w}\b", lowered)]
        if hits:
            raise RuntimeError(
                f"{label} caption uses sparsity words {hits} — these make the model "
                "generate silence. Describe continuously dense but unobtrusive music, "
                "and get softness from timbre and production instead."
            )
        if "vocal" in lowered or "sing" in lowered:
            raise RuntimeError(f"{label} caption mentions vocals; cues play under narration.")
        if len(_clean(cue.mood_reason).split()) < 4:
            raise RuntimeError(f"{label} needs a mood_reason citing what happens there.")


def music_generation_seconds(plan: MusicPlan) -> float:
    """Total audio to generate — what the run time actually scales with."""
    return sum(c.duration for c in plan.all_cues())
