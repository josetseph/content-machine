from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import DESCRIPTION_PLANNING_RULES
from content_machine.models import SceneManifest, VideoDescriptionPlan
from content_machine.title_planner import load_title_plan, read_script, title_path

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

DESCRIPTION_PATH = "description.txt"
DESCRIPTION_JSON_PATH = "description.json"

# YouTube requires chapters ≥10s apart and starting at 0:00.
_MIN_CHAPTER_GAP_S = 10.0
_MIN_CHAPTERS = 3
_MAX_CHAPTERS = 12
_TARGET_SECONDS_PER_CHAPTER = 50.0
_MAX_TITLE_LEN = 48


def description_path(project_dir: Path) -> Path:
    return project_dir / DESCRIPTION_PATH


def description_json_path(project_dir: Path) -> Path:
    return project_dir / DESCRIPTION_JSON_PATH


def load_description_plan(project_dir: Path) -> VideoDescriptionPlan:
    path = description_json_path(project_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: content-machine plan-description {project_dir}"
        )
    return VideoDescriptionPlan.model_validate_json(path.read_text())


def plan_description(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> VideoDescriptionPlan:
    """LLM pass: YouTube description (+ hashtags); chapters via LLM anchors + snapped times."""
    out_json = description_json_path(project_dir)
    out_txt = description_path(project_dir)
    if out_json.exists() and out_txt.exists() and not force:
        print(f"Skipping plan-description (exists): {out_txt}", flush=True)
        return load_description_plan(project_dir)

    if not title_path(project_dir).exists():
        raise FileNotFoundError(
            f"Missing {title_path(project_dir)}. Run plan-title first."
        )

    try:
        script = read_script(project_dir)
        title_plan = load_title_plan(project_dir)
        anchors = _chapter_anchors(project_dir)
        chapter_hint = _chapter_count_hint(anchors)
        print("Planning YouTube description (LLM)...", flush=True)
        if anchors:
            print(
                f"  chapter anchors: {len(anchors)} scenes → aim ~{chapter_hint} chapters",
                flush=True,
            )

        client = LLMClient()
        client.require_configured_model()
        system = f"{DESCRIPTION_PLANNING_RULES} {_JSON_ONLY}"

        user_payload: dict[str, Any] = {
            "script": script,
            "video_title": title_plan.title,
            "chapter_count_hint": chapter_hint,
            "timeline_anchors": anchors,
            "note": (
                "Pick chapter titles by anchor_id only. Pipeline snaps timestamps. "
                "First chapter must use the earliest anchor_id."
                if anchors
                else "No timeline anchors available — omit chapters or return []."
            ),
        }

        plan: VideoDescriptionPlan | None = None
        last_error: Exception | None = None
        base_temp = client.temperature
        for attempt in range(1, 4):
            payload = dict(user_payload)
            if last_error is not None:
                payload["previous_attempt_rejected"] = True
                payload["fix"] = (
                    f"{last_error} "
                    "Return a NEW description that fixes this. "
                    "Keep chapter anchor_ids valid and spaced."
                )
                client.temperature = min(0.85, base_temp + 0.2 * attempt)
            user = json.dumps(payload, indent=2)
            try:
                data = client.complete_json(system, user)
                chapter_lines = _resolve_chapter_lines(
                    data.get("chapters"),
                    anchors,
                    count_hint=chapter_hint,
                )
                plan = _assemble_description(data, chapters=chapter_lines)
                _validate_description(plan, title_plan.title)
                break
            except (RuntimeError, ValueError, TypeError) as exc:
                last_error = exc
                plan = None
                print(
                    f"Description plan rejected (attempt {attempt}/3): {exc}",
                    flush=True,
                )
                if attempt < 3:
                    print("Retrying with validation feedback…", flush=True)
        client.temperature = base_temp

        if plan is None:
            # Soft fallback: keep hook/body from last raw attempt if we somehow
            # only failed chapters — but complete_json failures leave no plan.
            # Use deterministic chapter spacing + one last assemble if we have hooks.
            assert last_error is not None
            raise last_error

        out_json.write_text(plan.model_dump_json(indent=2))
        out_txt.write_text(plan.description.rstrip() + "\n")
        print(f"Wrote description → {out_txt}", flush=True)
        return plan
    finally:
        if unload_after:
            LLMClient().unload_models()


def _chapter_anchors(project_dir: Path) -> list[dict[str, Any]]:
    """Compact timed outline from scene_manifest for the LLM to pick from."""
    path = project_dir / "scene_manifest.json"
    if not path.exists():
        return []
    try:
        manifest = SceneManifest.model_validate_json(path.read_text())
    except Exception:
        return []
    if len(manifest.scenes) < 2:
        return []

    anchors: list[dict[str, Any]] = []
    for scene in manifest.scenes:
        snippet = " ".join(
            (scene.cue_text or scene.narration or scene.action or "").split()
        ).strip()
        if len(snippet) > 72:
            snippet = snippet[:69].rstrip() + "…"
        anchors.append(
            {
                "id": int(scene.id),
                "start": round(float(scene.start), 2),
                "snippet": snippet or f"Scene {scene.id}",
            }
        )
    return anchors


def _chapter_count_hint(anchors: list[dict[str, Any]]) -> int:
    if len(anchors) < 2:
        return 0
    duration = max(float(a["start"]) for a in anchors)
    # Prefer last scene end if we only have starts — approximate with last start + gap.
    duration = max(duration, float(anchors[-1]["start"]) + _MIN_CHAPTER_GAP_S)
    hint = int(round(duration / _TARGET_SECONDS_PER_CHAPTER))
    return max(_MIN_CHAPTERS, min(_MAX_CHAPTERS, hint))


def _resolve_chapter_lines(
    raw_chapters: Any,
    anchors: list[dict[str, Any]],
    *,
    count_hint: int,
) -> list[str]:
    """Snap LLM chapter picks to real times; fall back to spaced scene anchors."""
    if not anchors:
        return []

    by_id = {int(a["id"]): a for a in anchors}
    picked: list[tuple[float, str]] = []

    if isinstance(raw_chapters, list):
        for item in raw_chapters:
            if not isinstance(item, dict):
                continue
            try:
                aid = int(item.get("anchor_id"))
            except (TypeError, ValueError):
                continue
            anchor = by_id.get(aid)
            if anchor is None:
                continue
            title = _clean_chapter_title(item.get("title", ""))
            if not title:
                title = _clean_chapter_title(anchor.get("snippet", "")) or f"Beat {aid}"
            picked.append((float(anchor["start"]), title))

    if len(picked) < _MIN_CHAPTERS:
        picked = _fallback_chapter_picks(anchors, count_hint=count_hint)

    # Sort, force 0:00 opener, enforce min gap.
    picked.sort(key=lambda x: x[0])
    opener_title = picked[0][1] if picked else "Opening"
    # Prefer LLM title that targeted the earliest anchor if present.
    for t, title in picked:
        if abs(t - float(anchors[0]["start"])) < 0.05:
            opener_title = title
            break
    # Always start at 0:00 (YouTube requirement), even if first scene starts slightly later.
    cleaned: list[tuple[float, str]] = [(0.0, opener_title)]
    last_t = 0.0
    for t, title in picked:
        if t <= last_t + (_MIN_CHAPTER_GAP_S - 0.01):
            continue
        # Don't duplicate the opener title at ~0.
        if abs(t) < 0.05:
            continue
        cleaned.append((t, title))
        last_t = t
        if len(cleaned) >= _MAX_CHAPTERS:
            break

    if len(cleaned) < _MIN_CHAPTERS:
        cleaned = _fallback_chapter_picks(anchors, count_hint=count_hint)
        if cleaned and cleaned[0][0] > 0.05:
            cleaned = [(0.0, cleaned[0][1]), *cleaned[1:]]
        elif cleaned:
            cleaned[0] = (0.0, cleaned[0][1])

    # Drop trailing near-duplicates / ensure gap again after forcing 0.
    final: list[tuple[float, str]] = []
    last_t = -1e9
    for t, title in cleaned:
        if final and t < last_t + _MIN_CHAPTER_GAP_S:
            continue
        final.append((max(0.0, t), title))
        last_t = final[-1][0]

    if len(final) < _MIN_CHAPTERS:
        raise RuntimeError(
            f"Need at least {_MIN_CHAPTERS} YouTube chapters; got {len(final)}."
        )

    return [f"{_format_chapter_time(t)} {title}" for t, title in final]


def _fallback_chapter_picks(
    anchors: list[dict[str, Any]],
    *,
    count_hint: int,
) -> list[tuple[float, str]]:
    """Evenly spaced scene anchors when the LLM chapter list is unusable."""
    n = max(_MIN_CHAPTERS, min(_MAX_CHAPTERS, count_hint or _MIN_CHAPTERS))
    n = min(n, len(anchors))
    if n < _MIN_CHAPTERS:
        return []
    if n == 1:
        a = anchors[0]
        return [(0.0, _clean_chapter_title(a["snippet"]) or "Opening")]

    indices = [round(i * (len(anchors) - 1) / (n - 1)) for i in range(n)]
    # Dedupe rounded indices while preserving order.
    seen: set[int] = set()
    uniq: list[int] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            uniq.append(idx)

    picks: list[tuple[float, str]] = []
    for idx in uniq:
        a = anchors[idx]
        title = _clean_chapter_title(a["snippet"]) or f"Beat {a['id']}"
        start = 0.0 if not picks else float(a["start"])
        picks.append((start, title))
    return picks


def _clean_chapter_title(raw: Any) -> str:
    text = " ".join(str(raw or "").split()).strip()
    text = re.sub(r"[.!?…]+$", "", text).strip()
    text = re.sub(r"^[-–—:\d\.\s]+", "", text).strip()
    if len(text) > _MAX_TITLE_LEN:
        text = text[: _MAX_TITLE_LEN - 1].rstrip() + "…"
    return text


def _format_chapter_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _assemble_description(
    raw: dict,
    *,
    chapters: list[str],
) -> VideoDescriptionPlan:
    hook = " ".join(str(raw.get("hook", "")).split()).strip()
    body = str(raw.get("body", "")).strip()
    cta = " ".join(str(raw.get("cta", "")).split()).strip()

    # Allow a flat "description" fallback if the model skipped structured fields.
    if not hook and not body:
        flat = str(raw.get("description", "")).strip()
        if flat:
            hook = flat

    parts: list[str] = []
    if hook:
        parts.append(hook)
    if body:
        parts.append(body)
    if cta:
        parts.append(cta)
    if chapters:
        parts.append("Chapters:\n" + "\n".join(chapters))

    hashtags = _normalize_hashtags(raw.get("hashtags") or [])
    if hashtags:
        parts.append(" ".join(f"#{t}" for t in hashtags))

    text = "\n\n".join(p for p in parts if p).strip()
    return VideoDescriptionPlan(description=text, hashtags=hashtags)


def _normalize_hashtags(raw: list | str) -> list[str]:
    if isinstance(raw, str):
        items = re.split(r"[\s,]+", raw)
    else:
        items = list(raw)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        tag = str(item).strip().lstrip("#")
        tag = re.sub(r"[^A-Za-z0-9_]", "", tag)
        if not tag:
            continue
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(tag)
        if len(out) >= 8:
            break
    return out


def _validate_description(plan: VideoDescriptionPlan, title: str) -> None:
    if not plan.description.strip():
        raise RuntimeError("LLM description planning returned empty description.")
    if len(plan.description) < 40:
        raise RuntimeError(
            f"Description too short ({len(plan.description)} chars)."
        )
    # Soft guard: don't paste the full title as the entire description.
    if plan.description.strip().lower() == title.strip().lower():
        raise RuntimeError("Description must not be identical to the video title.")
