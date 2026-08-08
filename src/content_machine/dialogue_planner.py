"""Segment script.txt into Narrator + quoted-dialogue turns for multi-voice TTS."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from content_machine.characters import load_project_characters
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import DIALOGUE_PLANNING_RULES
from content_machine.title_planner import read_script

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

DIALOGUE_SCRIPT_PATH = "dialogue_script.json"
NARRATOR_SPEAKER = "Narrator"


def dialogue_script_path(project_dir: Path) -> Path:
    return Path(project_dir) / DIALOGUE_SCRIPT_PATH


def load_dialogue_script(project_dir: Path) -> dict[str, Any]:
    path = dialogue_script_path(project_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: content-machine plan-dialogue {project_dir}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_script_tokens(text: str) -> list[str]:
    """Alphanumeric tokens for comparing script coverage (ignores punctuation)."""
    return re.findall(r"[a-z0-9']+", text.lower())


def validate_dialogue_turns(script: str, turns: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Normalize and validate turns; return cleaned ``[{speaker, text}, ...]``."""
    if not isinstance(turns, list) or not turns:
        raise RuntimeError("Dialogue plan must include a non-empty turns list.")

    cleaned: list[dict[str, str]] = []
    for i, raw in enumerate(turns):
        if not isinstance(raw, dict):
            raise RuntimeError(f"Turn {i} must be an object with speaker and text.")
        speaker = " ".join(str(raw.get("speaker", "")).split()).strip() or NARRATOR_SPEAKER
        text = str(raw.get("text", ""))
        # Preserve internal spacing roughly; strip ends only.
        text = text.strip()
        if not text:
            raise RuntimeError(f"Turn {i} ({speaker!r}) has empty text.")
        cleaned.append({"speaker": speaker, "text": text})

    if not any(t["speaker"].lower() == NARRATOR_SPEAKER.lower() for t in cleaned):
        # Allow pure-dialogue edge case by injecting nothing — require at least one Narrator
        # only when the script itself has narrator prose. Soft rule from plan: ≥1 Narrator.
        raise RuntimeError(
            "Dialogue plan must include at least one Narrator turn "
            "(prose / attributions stay Narrator)."
        )

    script_tokens = normalize_script_tokens(script)
    joined = " ".join(t["text"] for t in cleaned)
    turn_tokens = normalize_script_tokens(joined)
    if script_tokens != turn_tokens:
        # Helpful diff length for retries.
        raise RuntimeError(
            "Dialogue turn texts do not reconstruct the script (token mismatch). "
            f"script_tokens={len(script_tokens)} turn_tokens={len(turn_tokens)}. "
            "Each turn.text must be an exact contiguous slice; cover the full script in order."
        )
    return cleaned


def narrator_only_turns(script: str) -> list[dict[str, str]]:
    text = script.strip()
    if not text:
        raise RuntimeError("Cannot build dialogue turns from an empty script.")
    return [{"speaker": NARRATOR_SPEAKER, "text": text}]


def plan_dialogue(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> dict[str, Any]:
    """LLM pass: segment script into Narrator + quoted-dialogue turns."""
    project_dir = Path(project_dir)
    out = dialogue_script_path(project_dir)
    if out.exists() and not force:
        print(f"Skipping plan-dialogue (exists): {out}", flush=True)
        return load_dialogue_script(project_dir)

    script = read_script(project_dir)
    known: list[str] = []
    try:
        known = sorted(load_project_characters(project_dir))
    except Exception:
        known = []

    print("Planning dialogue turns (LLM)...", flush=True)
    client = LLMClient()
    client.require_configured_model()
    system = f"{DIALOGUE_PLANNING_RULES} {_JSON_ONLY}"

    user_payload: dict[str, Any] = {
        "script": script,
        "known_characters": known,
        "note": (
            "Only cast quoted dialogue to named speakers. "
            "Turn texts must reconstruct the script exactly."
        ),
    }

    plan: dict[str, Any] | None = None
    last_error: Exception | None = None
    base_temp = client.temperature
    for attempt in range(1, 4):
        payload = dict(user_payload)
        if last_error is not None:
            payload["previous_attempt_rejected"] = True
            payload["fix"] = (
                f"{last_error} "
                "Return a NEW turns list that fixes this. "
                "Preserve exact script wording; cover the full script in order."
            )
            client.temperature = min(0.85, base_temp + 0.2 * attempt)
        user = json.dumps(payload, indent=2)
        try:
            data = client.complete_json(system, user)
            turns = validate_dialogue_turns(script, data.get("turns") or [])
            plan = {"turns": turns}
            break
        except (RuntimeError, ValueError, TypeError) as exc:
            last_error = exc
            plan = None
            print(
                f"Dialogue plan rejected (attempt {attempt}/3): {exc}",
                flush=True,
            )
            if attempt < 3:
                print("Retrying with validation feedback…", flush=True)
    client.temperature = base_temp

    try:
        if plan is None:
            assert last_error is not None
            print(
                f"Dialogue planning failed after retries ({last_error}); "
                "falling back to Narrator-only.",
                flush=True,
            )
            plan = {"turns": narrator_only_turns(script)}

        out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        speakers = sorted({t["speaker"] for t in plan["turns"]})
        print(
            f"Wrote dialogue → {out} "
            f"({len(plan['turns'])} turns, speakers={speakers})",
            flush=True,
        )
        return plan
    finally:
        if unload_after:
            LLMClient().unload_models()


def ensure_dialogue_script(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> dict[str, Any]:
    """Load dialogue_script.json or plan it when missing."""
    path = dialogue_script_path(project_dir)
    if path.exists() and not force:
        return load_dialogue_script(project_dir)
    return plan_dialogue(project_dir, force=force, unload_after=unload_after)
