from __future__ import annotations

import json
import re
from pathlib import Path

from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import DESCRIPTION_PLANNING_RULES
from content_machine.models import SceneManifest, VideoDescriptionPlan
from content_machine.title_planner import load_title_plan, read_script, title_path

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

DESCRIPTION_PATH = "description.txt"
DESCRIPTION_JSON_PATH = "description.json"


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
    """LLM pass: YouTube description (+ hashtags); appends chapter timestamps from scenes."""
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
        chapters = _chapter_lines(project_dir)
        print("Planning YouTube description (LLM)...", flush=True)
        LLMClient().require_configured_model()

        system = f"{DESCRIPTION_PLANNING_RULES} {_JSON_ONLY}"
        user = json.dumps(
            {
                "script": script,
                "video_title": title_plan.title,
                "chapter_count_hint": len(chapters),
                "note": (
                    "Chapter timestamps will be appended by the pipeline from scene cues. "
                    "Do not invent timestamps."
                ),
            },
            indent=2,
        )
        data = LLMClient().complete_json(system, user)
        plan = _assemble_description(data, chapters=chapters)
        _validate_description(plan, title_plan.title)
        out_json.write_text(plan.model_dump_json(indent=2))
        out_txt.write_text(plan.description.rstrip() + "\n")
        print(f"Wrote description → {out_txt}", flush=True)
        return plan
    finally:
        if unload_after:
            LLMClient().unload_models()


def _chapter_lines(project_dir: Path) -> list[str]:
    """Build YouTube chapter lines from scene_manifest cue windows when available."""
    path = project_dir / "scene_manifest.json"
    if not path.exists():
        return []
    try:
        manifest = SceneManifest.model_validate_json(path.read_text())
    except Exception:
        return []
    if len(manifest.scenes) < 2:
        return []

    lines: list[str] = []
    for scene in manifest.scenes:
        label = _chapter_label(scene.cue_text, scene.narration)
        lines.append(f"{_format_chapter_time(scene.start)} {label}")
    return lines


def _chapter_label(cue_text: str, narration: str) -> str:
    raw = " ".join((cue_text or narration or "Scene").split()).strip()
    # Trim trailing punctuation for a clean chapter title.
    raw = re.sub(r"[.!?]+$", "", raw).strip()
    if len(raw) > 48:
        raw = raw[:45].rstrip() + "…"
    return raw or "Scene"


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
