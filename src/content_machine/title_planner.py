from __future__ import annotations

import json
import re
from pathlib import Path

from content_machine import paths
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import TITLE_PLANNING_RULES
from content_machine.models import VideoTitlePlan

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

TITLE_PATH = "title.txt"
TITLE_JSON_PATH = "title.json"


def title_path(project_dir: Path) -> Path:
    return paths.title_text(project_dir)


def title_json_path(project_dir: Path) -> Path:
    return paths.title_json(project_dir)


def read_script(project_dir: Path) -> str:
    path = paths.script(project_dir)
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
        client = LLMClient()
        base_payload = {"script": script}
        plan: VideoTitlePlan | None = None
        last_error: Exception | None = None
        base_temp = client.temperature
        for attempt in range(1, 4):
            payload = dict(base_payload)
            if last_error is not None:
                payload["previous_attempt_rejected"] = True
                payload["fix"] = (
                    f"{last_error} Return a NEW title that fixes this. "
                    "Do not repeat the rejected wording."
                )
                # Nudge sampling so retries are not identical.
                client.temperature = min(0.85, base_temp + 0.2 * attempt)
            try:
                data = client.complete_json(system, json.dumps(payload, indent=2))
                plan = _assemble_title(data)
                _validate_title(plan)
                break
            except (RuntimeError, ValueError, TypeError) as exc:
                last_error = exc
                plan = None
                print(f"Title rejected (attempt {attempt}/3): {exc}", flush=True)
                if attempt < 3:
                    print("Retrying with validation feedback…", flush=True)
        client.temperature = base_temp
        if plan is None:
            assert last_error is not None
            raise last_error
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


# Story-title anti-patterns. Reasoning and sources: docs/title-research.md.
_ADVICE_OPENERS = re.compile(
    r"^\s*(why (you|i|we|they)\b|never \w+|always \w+|stop \w+ing\b|"
    r"how (to|you) (can|should)\b)",
    re.IGNORECASE,
)
_ABSTRACT_HEADS = re.compile(
    r"^\s*the\s+(\w+\s+)?"
    r"(cost|price|power|danger|dangers|importance|value|problem|meaning|truth|secret)\s+"
    r"(of|with|behind)\b",
    re.IGNORECASE,
)
_EMPTY_SUBTITLE = re.compile(
    r":\s*(a|an|the)\s+(lesson|tale|story|fable|parable|moral|reminder|warning)\b",
    re.IGNORECASE,
)
_ASSERTED_EMOTION = (
    "amazing", "shocking", "incredible", "unbelievable", "insane",
    "terrifying", "heartbreaking", "mind-blowing",
)
_MORAL_NOUNS = (
    "stubbornness", "greed", "pride", "foolishness", "arrogance",
    "jealousy", "laziness", "vanity",
)


def _validate_title(plan: VideoTitlePlan) -> None:
    title = plan.title
    if not title:
        raise RuntimeError("LLM title planning returned empty title.")
    if len(title) > 100:
        raise RuntimeError(
            f"YouTube title exceeds 100 characters ({len(title)}): {title!r}"
        )
    if len(title) < 10:
        raise RuntimeError(f"Title too short ({len(title)} chars): {title!r}")

    if _ADVICE_OPENERS.match(title):
        raise RuntimeError(
            f"{title!r} uses advice framing. This is a STORY, not a how-to: labelling it as "
            "advice pulls the wrong viewer and contradicts a thumbnail full of characters. "
            "Name the character and what they did instead."
        )
    if _ABSTRACT_HEADS.match(title):
        raise RuntimeError(
            f"{title!r} leads with an abstract noun. No picture forms in the reader's head. "
            "Lead with the concrete story noun — the creature, person or object."
        )
    if _EMPTY_SUBTITLE.search(title):
        raise RuntimeError(
            f"{title!r} has a colon subtitle carrying no new information. Drop it, or replace "
            "it with concrete detail — it is spending the mobile truncation budget for nothing."
        )
    lowered = title.lower()
    hits = [w for w in _ASSERTED_EMOTION if w in lowered]
    if hits:
        raise RuntimeError(
            f"{title!r} asserts emotion with {hits} instead of earning it from the situation. "
            "Describe what happens; let the reader feel it."
        )
    morals = [w for w in _MORAL_NOUNS if w in lowered]
    if morals:
        raise RuntimeError(
            f"{title!r} names the moral ({morals}). The moral is the video's payoff — stating "
            "it up front removes the reason to watch."
        )
