from __future__ import annotations

import json
from pathlib import Path

from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import TITLE_PLANNING_RULES
from content_machine.models import VideoTitlePlan

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

TITLE_PATH = "title.txt"
TITLE_JSON_PATH = "title.json"


def title_path(project_dir: Path) -> Path:
    return project_dir / TITLE_PATH


def title_json_path(project_dir: Path) -> Path:
    return project_dir / TITLE_JSON_PATH


def read_script(project_dir: Path) -> str:
    path = project_dir / "script.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    text = path.read_text().strip()
    if not text:
        raise RuntimeError(f"{path} is empty.")
    return text


def load_title_plan(project_dir: Path) -> VideoTitlePlan:
    path = title_json_path(project_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: content-machine plan-title {project_dir}"
        )
    return VideoTitlePlan.model_validate_json(path.read_text())


def plan_title(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> VideoTitlePlan:
    """LLM pass: catchy YouTube title from script.txt."""
    out_json = title_json_path(project_dir)
    out_txt = title_path(project_dir)
    if out_json.exists() and out_txt.exists() and not force:
        print(f"Skipping plan-title (exists): {out_txt}", flush=True)
        return load_title_plan(project_dir)

    try:
        script = read_script(project_dir)
        print("Planning YouTube title (LLM)...", flush=True)
        LLMClient().require_configured_model()

        system = f"{TITLE_PLANNING_RULES} {_JSON_ONLY}"
        user = json.dumps({"script": script}, indent=2)
        data = LLMClient().complete_json(system, user)
        plan = _assemble_title(data)
        _validate_title(plan)
        out_json.write_text(plan.model_dump_json(indent=2))
        out_txt.write_text(plan.title.strip() + "\n")
        print(f"Title: {plan.title}", flush=True)
        return plan
    finally:
        if unload_after:
            LLMClient().unload_models()


def _assemble_title(raw: dict) -> VideoTitlePlan:
    title = " ".join(str(raw.get("title", "")).split()).strip()
    return VideoTitlePlan(title=title)


def _validate_title(plan: VideoTitlePlan) -> None:
    if not plan.title:
        raise RuntimeError("LLM title planning returned empty title.")
    if len(plan.title) > 100:
        raise RuntimeError(
            f"YouTube title exceeds 100 characters ({len(plan.title)}): {plan.title!r}"
        )
    if len(plan.title) < 10:
        raise RuntimeError(f"Title too short ({len(plan.title)} chars): {plan.title!r}")
