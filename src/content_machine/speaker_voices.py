"""Resolve per-speaker clone dirs and voice.yaml (Narrator + dialogue cast)."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from content_machine.dialogue_planner import NARRATOR_SPEAKER
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import CHARACTER_VOICE_PLANNING_RULES
from content_machine.project_voice import (
    load_project_voice,
    voice_brief_path,
)
from content_machine.timing import slugify
from content_machine.voice_client import resolve_voice_ref
from content_machine.voice_planner import (
    _assemble_voice,
    _validate_voice,
    ensure_project_voice,
)

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."


@dataclass(frozen=True)
class SpeakerVoice:
    """Resolved TTS settings for one speaker."""

    speaker: str
    ref_cache_dir: Path
    instruct: str
    language: str
    seed: int | None
    has_ref: bool


def is_narrator(speaker: str) -> bool:
    return " ".join(speaker.split()).strip().lower() in {
        NARRATOR_SPEAKER.lower(),
        "narrator",
        "",
    }


def speaker_ref_dir(project_dir: Path, speaker: str) -> Path:
    """Narrator uses ``voices/``; characters use ``voices/<slug>/``."""
    project_dir = Path(project_dir)
    voices = project_dir / "voices"
    if is_narrator(speaker):
        return voices
    return voices / slugify(speaker)


def speaker_voice_yaml_path(project_dir: Path, speaker: str) -> Path:
    if is_narrator(speaker):
        return Path(project_dir) / "voice.yaml"
    return speaker_ref_dir(project_dir, speaker) / "voice.yaml"


def load_speaker_voice_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def save_speaker_voice_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def plan_character_voice(
    project_dir: Path,
    speaker: str,
    *,
    script: str,
    force: bool = False,
    unload_after: bool = False,
) -> dict[str, Any]:
    """LLM: design a character dialogue voice → ``voices/<slug>/voice.yaml``."""
    if is_narrator(speaker):
        raise ValueError("plan_character_voice is for non-Narrator speakers only.")

    out = speaker_voice_yaml_path(project_dir, speaker)
    if out.exists() and not force:
        data = load_speaker_voice_yaml(out)
        if str(data.get("instruct", "")).strip():
            return data

    print(f"Planning character voice for {speaker!r} (LLM)...", flush=True)
    client = LLMClient()
    client.require_configured_model()
    system = f"{CHARACTER_VOICE_PLANNING_RULES}\n\n{_JSON_ONLY}"
    # Keep script context bounded.
    excerpt = " ".join(script.split())
    if len(excerpt) > 2500:
        excerpt = excerpt[:2500].rstrip() + "…"
    user = json.dumps(
        {
            "speaker": speaker,
            "script_excerpt": excerpt,
            "note": (
                "Design a distinct speaking voice for this character's dialogue. "
                "Different from a calm story narrator."
            ),
        },
        indent=2,
    )
    data = client.complete_json(system, user)
    brief = f"Character dialogue voice for {speaker}"
    voice = _assemble_voice(data, brief)
    # Prefer slug from speaker name for folder consistency.
    voice["name"] = slugify(speaker)
    _validate_voice(voice)
    save_speaker_voice_yaml(out, voice)
    print(f"Wrote character voice → {out}", flush=True)
    print(f"Instruct: {voice['instruct']}", flush=True)
    if unload_after:
        LLMClient().unload_models()
    return voice


def resolve_speaker_voice(
    project_dir: Path,
    speaker: str,
    *,
    script: str,
    seed_override: int | None = None,
    unload_llm_after_plan: bool = False,
) -> SpeakerVoice:
    """Hybrid: use ``voice_ref.*`` if present, else ensure instruct via voice.yaml."""
    project_dir = Path(project_dir)
    ref_dir = speaker_ref_dir(project_dir, speaker)
    ref_dir.mkdir(parents=True, exist_ok=True)

    existing = resolve_voice_ref(ref_dir)
    language = "English"
    instruct = ""
    seed: int | None = seed_override

    if is_narrator(speaker):
        # Narrator: project voice.yaml / brief when no clone sample.
        if existing is None:
            if voice_brief_path(project_dir).exists() or (
                project_dir / "voice.yaml"
            ).exists():
                ensure_project_voice(
                    project_dir, force=False, unload_after=unload_llm_after_plan
                )
            voice = load_project_voice(project_dir)
            instruct = " ".join(str(voice.get("instruct", "")).split()).strip()
            language = (
                " ".join(str(voice.get("language", "English")).split()).strip()
                or "English"
            )
            if seed is None and voice.get("seed") is not None:
                seed = int(voice["seed"])
        else:
            # Optional language/seed from voice.yaml; instruct unused for clone.
            if (project_dir / "voice.yaml").exists():
                try:
                    voice = load_project_voice(project_dir)
                    language = (
                        " ".join(str(voice.get("language", "English")).split()).strip()
                        or "English"
                    )
                    if seed is None and voice.get("seed") is not None:
                        seed = int(voice["seed"])
                except (FileNotFoundError, RuntimeError):
                    pass
    else:
        yaml_path = speaker_voice_yaml_path(project_dir, speaker)
        voice_data = load_speaker_voice_yaml(yaml_path)
        if existing is None:
            if not str(voice_data.get("instruct", "")).strip():
                voice_data = plan_character_voice(
                    project_dir,
                    speaker,
                    script=script,
                    force=False,
                    unload_after=unload_llm_after_plan,
                )
            instruct = " ".join(str(voice_data.get("instruct", "")).split()).strip()
            language = (
                " ".join(str(voice_data.get("language", "English")).split()).strip()
                or "English"
            )
            if seed is None and voice_data.get("seed") is not None:
                seed = int(voice_data["seed"])
            elif seed is None:
                seed = secrets.randbelow(2**31 - 1) + 1
        else:
            language = (
                " ".join(str(voice_data.get("language", "English")).split()).strip()
                or "English"
            )
            if seed is None and voice_data.get("seed") is not None:
                seed = int(voice_data["seed"])

    if existing is None and not instruct:
        raise RuntimeError(
            f"No voice_ref for speaker {speaker!r} under {ref_dir} "
            "and no instruct to VoiceDesign one."
        )

    return SpeakerVoice(
        speaker=speaker,
        ref_cache_dir=ref_dir,
        instruct=instruct,
        language=language,
        seed=seed,
        has_ref=existing is not None,
    )


def unique_speakers(turns: list[dict[str, str]]) -> list[str]:
    """Preserve first-seen order."""
    out: list[str] = []
    seen: set[str] = set()
    for turn in turns:
        sp = str(turn.get("speaker") or NARRATOR_SPEAKER)
        key = sp.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(sp)
    return out
