from __future__ import annotations

import os
import re
from pathlib import Path

from content_machine.config import load_config
from content_machine.memory import release_accelerator_memory
from content_machine.models import WhisperRaw, WhisperSegment, WordTiming


def transcribe_audio(audio_path: Path, output_path: Path) -> WhisperRaw:
    cfg = load_config()["whisper"]

    # Route HuggingFace downloads to the shared models root. Must be set before
    # huggingface_hub is imported (it reads the cache path at import time), and
    # mlx_whisper pulls it in, so this stays ahead of the import below.
    models_root = cfg.get("models_root")
    if models_root:
        os.environ.setdefault("HF_HUB_CACHE", str(Path(models_root) / "huggingface"))

    import mlx_whisper

    try:
        raw = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=_resolve_whisper_model(cfg),
            word_timestamps=cfg.get("word_timestamps", True),
            verbose=None,
        )
        segments: list[WhisperSegment] = []
        for seg in raw.get("segments", []):
            words = [
                WordTiming(word=w["word"].strip(), start=w["start"], end=w["end"])
                for w in (seg.get("words") or [])
            ]
            segments.append(
                WhisperSegment(
                    text=seg["text"].strip(),
                    start=seg["start"],
                    end=seg["end"],
                    words=words,
                )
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


def _resolve_whisper_model(cfg: dict) -> str:
    """Use the local MLX bundle if present, else the HuggingFace model id.

    An MLX bundle is a directory holding ``config.json`` beside the weights.
    """
    raw = cfg.get("model_path") or ""
    local = Path(str(raw).strip()) if raw else Path()
    if local.is_dir() and (local / "config.json").exists():
        if any((local / n).exists() for n in ("weights.safetensors", "weights.npz")):
            return str(local)
    return cfg.get("model_id", "mlx-community/whisper-large-v3-turbo")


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
