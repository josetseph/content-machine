"""Qwen3-ASR returns one entry per word; alignment wants word timings.

The shape is the whole risk in this stage: a transcript that parses but carries
no timings aligns the script against nothing, and every cue after it is wrong.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from content_machine import paths
from content_machine.transcribe import _resolve_aligner, _resolve_asr_model, transcribe_audio


class _Raw:
    text = "Two men were traveling."
    segments = [
        {"text": "Two", "start": 0.24, "end": 0.4},
        {"text": "men", "start": 0.4, "end": 0.64},
        {"text": "  ", "start": 0.64, "end": 0.7},   # blank, must be dropped
        {"text": "were", "start": 0.7, "end": 0.9},
        {"text": "traveling", "start": 0.9, "end": 1.4},
    ]


def _aligner(tmp_path: Path) -> Path:
    d = tmp_path / "aligner"
    d.mkdir()
    (d / "config.json").write_text("{}")
    return d


def test_every_word_keeps_its_timing(tmp_path: Path, monkeypatch) -> None:
    paths.ensure_project(tmp_path)
    out = paths.whisper_raw(tmp_path)
    monkeypatch.setattr(
        "content_machine.transcribe.load_config",
        lambda: {"transcribe": {"aligner_path": str(_aligner(tmp_path))}},
    )
    with patch("mlx_qwen3_asr.transcribe", lambda *_a, **_kw: _Raw()):
        result = transcribe_audio(paths.narration(tmp_path), out)

    words = [w for seg in result.segments for w in seg.words]
    assert [w.word for w in words] == ["Two", "men", "were", "traveling"]
    assert words[0].start == 0.24 and words[-1].end == 1.4
    # The segment spans its words, so a reader of the json sees the same range.
    assert result.segments[0].start == 0.24
    assert result.segments[0].end == 1.4


def test_alignment_sees_those_words(tmp_path: Path, monkeypatch) -> None:
    """The real consumer: align flattens segments back to one word list."""
    from content_machine.align import _flatten_whisper_words

    paths.ensure_project(tmp_path)
    monkeypatch.setattr(
        "content_machine.transcribe.load_config",
        lambda: {"transcribe": {"aligner_path": str(_aligner(tmp_path))}},
    )
    with patch("mlx_qwen3_asr.transcribe", lambda *_a, **_kw: _Raw()):
        result = transcribe_audio(
            paths.narration(tmp_path), paths.whisper_raw(tmp_path)
        )
    assert len(_flatten_whisper_words(result)) == 4


def test_a_missing_aligner_says_so(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="aligner_path"):
        _resolve_aligner({"aligner_path": str(tmp_path / "nowhere")})


def test_the_configured_models_are_the_ones_on_disk() -> None:
    """Config points at real directories, not at an id that would download."""
    from content_machine.config import load_config

    cfg = load_config()["transcribe"]
    assert _resolve_aligner(cfg) == cfg["aligner_path"]
    assert _resolve_asr_model(cfg) == cfg["model_path"]
