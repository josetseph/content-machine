from __future__ import annotations

from pathlib import Path

from content_machine import paths
from content_machine.config import load_config
from content_machine.timing import estimate_speech_duration
from content_machine.transcribe import split_sentences


def preview_script_duration(project_dir: Path) -> dict[str, float | int]:
    """Estimate narration duration from script word count (does not write alignment output)."""
    script_path = paths.script(project_dir)
    if not script_path.exists():
        raise FileNotFoundError(f"Missing {script_path}")

    cfg = load_config().get("alignment", {})
    wpm = float(cfg.get("words_per_minute", 150.0))
    sentences = split_sentences(script_path.read_text())
    word_count = sum(max(1, len(s.split())) for s in sentences)
    duration = estimate_speech_duration(word_count, wpm)
    return {
        "word_count": word_count,
        "words_per_minute": wpm,
        "estimated_seconds": round(duration, 2),
        "estimated_minutes": round(duration / 60.0, 2),
        "sentence_count": len(sentences),
    }
