from __future__ import annotations

import json
import re
import secrets
from pathlib import Path
from typing import Any

from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import VOICE_PLANNING_RULES, load_voice_guide
from content_machine.project_voice import (
    load_project_voice,
    project_voice_path,
    save_project_voice,
    voice_brief_path,
)

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

# Soft signals that a multi-dimensional Qwen3-style instruct is present.
_WHO_MARKERS = (
    "male",
    "female",
    "neutral",
    "child",
    "teen",
    "young",
    "middle-aged",
    "middle aged",
    "elderly",
    "fifties",
    "forties",
    "thirties",
    "twenties",
    "years old",
)
_HOW_MARKERS = (
    "pitch",
    "pace",
    "raspy",
    "breathy",
    "gravelly",
    "hoarse",
    "mellow",
    "crisp",
    "warm",
    "deep",
    "baritone",
    "slow",
    "fast",
    "moderate",
    "deliberate",
    "calm",
    "cheerful",
    "serious",
    "gentle",
    "intense",
)
_WHERE_MARKERS = (
    "suitable for",
    "use case",
    "youtube",
    "audiobook",
    "voice-over",
    "voiceover",
    "podcast",
    "broadcast",
    "game dialogue",
    "voice assistant",
    "illustrated-story",
    "illustrated story",
)


def read_voice_brief(project_dir: Path) -> str:
    path = voice_brief_path(project_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Write a short voice direction, e.g. "
            "'Warm older storyteller, calm pace, slight British accent.'"
        )
    text = path.read_text().strip()
    if not text:
        raise RuntimeError(f"{path} is empty. Add your desired voice direction.")
    return text


def plan_voice_from_brief(
    project_dir: Path,
    brief: str | None = None,
    force: bool = False,
    unload_after: bool = True,
) -> dict[str, Any]:
    """Expand a short voice brief into a reusable project voice.yaml via LLM."""
    out = project_voice_path(project_dir)
    if out.exists() and not force:
        print(f"Skipping plan-voice (exists): {out}", flush=True)
        return load_project_voice(project_dir)

    try:
        brief_text = (brief or read_voice_brief(project_dir)).strip()
        print("Planning project voice from brief (LLM)...", flush=True)
        LLMClient().require_configured_model()

        guide = load_voice_guide()
        system = (
            f"{VOICE_PLANNING_RULES}\n\n"
            "Reference guide (follow its dimensions, examples, and anti-patterns):\n"
            f"{guide}\n\n"
            f"{_JSON_ONLY}"
        )
        user = json.dumps(
            {
                "voice_brief": brief_text,
                "note": (
                    "Expand into a Qwen3-TTS instruct using WHO+HOW+WHERE. "
                    "Default use case: YouTube illustrated-story narration."
                ),
            },
            indent=2,
        )
        data = LLMClient().complete_json(system, user)
        voice = _assemble_voice(data, brief_text)
        _validate_voice(voice)
        save_project_voice(project_dir, voice)
        print(f"Wrote voice → {out}", flush=True)
        print(f"Instruct: {voice['instruct']}", flush=True)
        return voice
    finally:
        if unload_after:
            LLMClient().unload_models()


def _assemble_voice(raw: dict, brief: str) -> dict[str, Any]:
    name = _slugify(str(raw.get("name", "custom")))
    instruct = " ".join(str(raw.get("instruct", "")).split()).strip()
    language = " ".join(str(raw.get("language", "English")).split()).strip() or "English"
    return {
        "name": name,
        "instruct": instruct,
        "language": language,
        "seed": secrets.randbelow(2**31 - 1) + 1,
        "voice_brief": brief,
        "expanded_from_brief": True,
    }


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:48] or "custom"


def _validate_voice(voice: dict[str, Any]) -> None:
    if not voice.get("instruct"):
        raise RuntimeError("LLM voice planning returned empty instruct.")
    instruct = str(voice["instruct"]).strip()
    words = instruct.split()
    if len(words) < 8:
        raise RuntimeError(
            f"Voice instruct too short ({len(words)} words). "
            "Need a multi-dimensional Qwen3-style description."
        )
    if not voice.get("language"):
        raise RuntimeError("LLM voice planning returned empty language.")
    seed = voice.get("seed")
    if seed is None or int(seed) < 0:
        raise RuntimeError("Voice seed must be a non-negative integer.")

    lower = instruct.lower()
    if any(bad in lower for bad in ("sound like", "sounds like", "celebrity", "as mr ", "as ms ")):
        raise RuntimeError(
            "Voice instruct must not reference celebrities or 'sound like X'. "
            "Describe gender/age/pitch/pace/texture instead."
        )

    who = any(m in lower for m in _WHO_MARKERS)
    how = any(m in lower for m in _HOW_MARKERS)
    where = any(m in lower for m in _WHERE_MARKERS)
    if not (who and how):
        raise RuntimeError(
            "Voice instruct must cover WHO (gender/age) and HOW (pitch/pace/texture/emotion). "
            f"Got: {instruct!r}"
        )
    if not where:
        raise RuntimeError(
            "Voice instruct must include a use case (e.g. YouTube narration, audiobook). "
            f"Got: {instruct!r}"
        )


def ensure_project_voice(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> Path:
    """Expand voice_brief.txt into voice.yaml, or validate an existing voice.yaml."""
    voice_path = project_voice_path(project_dir)
    if voice_path.exists() and not force:
        load_project_voice(project_dir)
        return voice_path
    plan_voice_from_brief(project_dir, force=force, unload_after=unload_after)
    return voice_path
