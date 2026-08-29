"""Resolve per-speaker clone dirs (Narrator + dialogue cast)."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from pathlib import Path

from content_machine import paths
from content_machine.dialogue_planner import NARRATOR_SPEAKER
from content_machine.timing import slugify
from content_machine.voice_client import resolve_voice_ref


@dataclass(frozen=True)
class SpeakerVoice:
    """Resolved TTS settings for one speaker (clone ref required)."""

    speaker: str
    ref_cache_dir: Path
    language: str
    seed: int | None


def is_narrator(speaker: str) -> bool:
    return " ".join(speaker.split()).strip().lower() in {
        NARRATOR_SPEAKER.lower(),
        "narrator",
        "",
    }


def speaker_ref_dir(project_dir: Path, speaker: str) -> Path:
    """Narrator uses ``voices/``; characters use ``voices/<slug>/``."""
    project_dir = Path(project_dir)
    voices = paths.voices_dir(project_dir)
    if is_narrator(speaker):
        return voices
    return voices / slugify(speaker)


def resolve_speaker_voice(
    project_dir: Path,
    speaker: str,
    *,
    seed_override: int | None = None,
    language: str = "English",
) -> SpeakerVoice:
    """Require a materialized ``voice_ref.*`` under the speaker's voices dir."""
    project_dir = Path(project_dir)
    ref_dir = speaker_ref_dir(project_dir, speaker)
    existing = resolve_voice_ref(ref_dir)
    if existing is None:
        raise RuntimeError(
            f"No voice_ref for speaker {speaker!r} under {ref_dir}. "
            "Run generate-voice so the voice-sample pool can cast one, "
            "or check voices/cast.yaml."
        )
    seed = seed_override
    if seed is None:
        seed = secrets.randbelow(2**31 - 1) + 1
    return SpeakerVoice(
        speaker=speaker,
        ref_cache_dir=ref_dir,
        language=language,
        seed=seed,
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
