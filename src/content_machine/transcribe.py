from __future__ import annotations

import os
import re
from pathlib import Path

from content_machine.config import load_config
from content_machine.memory import release_accelerator_memory
from content_machine.models import WhisperRaw, WhisperSegment, WordTiming


def transcribe_audio(audio_path: Path, output_path: Path) -> WhisperRaw:
    """Transcribe narration to word timings, which is all alignment wants.

    Qwen3-ASR rather than Whisper: measured on this machine it runs about twice
    realtime faster, and — the reason that actually matters here — it does not
    fall into the repetition loops and blank stretches Whisper produces on long
    recordings. A loop in the transcript is not a cosmetic defect for us: these
    timings are what the script is aligned against, so a minute of `Sorry.` ×27
    silently misplaces every cue after it.
    """
    cfg = load_config()["transcribe"]

    # Route HuggingFace downloads to the shared models root. Must be set before
    # huggingface_hub is imported (it reads the cache path at import time), and
    # the ASR package pulls it in, so this stays ahead of the import below.
    models_root = cfg.get("models_root")
    if models_root:
        os.environ.setdefault("HF_HUB_CACHE", str(Path(models_root) / "huggingface"))

    import mlx_qwen3_asr

    try:
        raw = mlx_qwen3_asr.transcribe(
            str(audio_path),
            model=_resolve_asr_model(cfg),
            # A language name ("English"), not an ISO code.
            language=cfg.get("language", "English"),
            return_timestamps=True,
            forced_aligner=_resolve_aligner(cfg),
        )
        words = [
            WordTiming(
                word=str(entry["text"]).strip(),
                start=float(entry["start"]),
                end=float(entry["end"]),
            )
            for entry in (raw.segments or [])
            if str(entry.get("text") or "").strip()
        ]
        text = (raw.text or "").strip()
        # One segment, because alignment flattens every segment back into one
        # word list anyway — grouping these into sentence cues would be work
        # done only to be undone. Whisper's own segments were incidental.
        segments = (
            [
                WhisperSegment(
                    text=text,
                    start=words[0].start,
                    end=words[-1].end,
                    words=words,
                )
            ]
            if words
            else []
        )
        result = WhisperRaw(segments=segments)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result.model_dump_json(indent=2))
        return result
    finally:
        release_accelerator_memory()


# Prefer TTS output (audio.mp3) when present; recorded formats still supported.
# Narration lives at audio/narration.<ext>; the extension varies with what
# ffmpeg could write, so the stem is fixed and the suffix is searched.
AUDIO_SUFFIXES = (".mp3", ".wav", ".ogg", ".m4a")


def find_audio(project_dir: Path) -> Path:
    from content_machine import paths

    stem = paths.narration(project_dir)
    for suffix in AUDIO_SUFFIXES:
        candidate = stem.with_suffix(suffix)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No narration audio in {stem.parent}")


def _resolve_asr_model(cfg: dict) -> str:
    """The local model directory if it is there, else the HuggingFace id."""
    local = _local_model_dir(cfg.get("model_path"))
    return str(local) if local else cfg.get("model_id", "Qwen/Qwen3-ASR-1.7B")


def _resolve_aligner(cfg: dict) -> str:
    """The forced aligner, which is a separate model from the ASR one.

    Required, and required as a path: without an explicit aligner the library
    resolves one by repo id through the HuggingFace cache, so word timings —
    the only thing this stage exists to produce — would quietly depend on a
    download. Better to say which directory is missing.
    """
    local = _local_model_dir(cfg.get("aligner_path"))
    if local is None:
        raise FileNotFoundError(
            f"transcribe.aligner_path is not a model directory: "
            f"{cfg.get('aligner_path') or '(unset)'}. Word timings come from the "
            "forced aligner, and alignment cannot run without them."
        )
    return str(local)


def _local_model_dir(raw: object) -> Path | None:
    """A directory holding config.json beside its weights, or None."""
    path = Path(str(raw).strip()) if raw else Path()
    if path.is_dir() and (path / "config.json").exists():
        return path
    return None


def split_sentences(script_text: str) -> list[str]:
    paragraphs = [p.strip() for p in script_text.split("\n\n") if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        parts = re.split(r"(?<=[.!?])\s+", para)
        for part in parts:
            part = part.strip()
            if part:
                sentences.append(part)
    return sentences
