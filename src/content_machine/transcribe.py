from __future__ import annotations

import re
from pathlib import Path

from content_machine.config import load_config
from content_machine.memory import release_accelerator_memory
from content_machine.models import WhisperRaw, WhisperSegment, WordTiming


def transcribe_audio(audio_path: Path, output_path: Path) -> WhisperRaw:
    from faster_whisper import WhisperModel

    cfg = load_config()["whisper"]
    model_ref = _resolve_whisper_model(cfg)
    model_kwargs: dict = {}
    models_root = cfg.get("models_root")
    if models_root:
        model_kwargs["download_root"] = str(models_root)

    model = None
    try:
        model = WhisperModel(
            model_ref,
            device=cfg.get("device", "auto"),
            compute_type=cfg.get("compute_type", "int8"),
            **model_kwargs,
        )
        segments_iter, _ = model.transcribe(
            str(audio_path),
            word_timestamps=cfg.get("word_timestamps", True),
        )
        # Exhaust the iterator while the model is still alive.
        segments: list[WhisperSegment] = []
        for seg in segments_iter:
            words = [
                WordTiming(word=w.word.strip(), start=w.start, end=w.end)
                for w in (seg.words or [])
            ]
            segments.append(
                WhisperSegment(
                    text=seg.text.strip(),
                    start=seg.start,
                    end=seg.end,
                    words=words,
                )
            )
        result = WhisperRaw(segments=segments)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result.model_dump_json(indent=2))
        return result
    finally:
        if model is not None:
            del model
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


def _resolve_whisper_model(cfg: dict) -> str:
    """Use local CTranslate2 bundle if present, else HuggingFace model id."""
    raw = cfg.get("model_path") or ""
    local = Path(str(raw).strip()) if raw else Path()
    if local.is_dir() and (local / "model.bin").exists():
        return str(local)
    return cfg.get("model_id", "Systran/faster-whisper-large-v3-turbo")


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
