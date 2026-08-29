"""Tests for caption chunking and SRT/ASS writers."""

from __future__ import annotations

from pathlib import Path

import pytest

from content_machine import paths
from content_machine.captions import (
    CaptionSettings,
    build_captions,
    build_cues,
    format_ass_timestamp,
    format_srt_timestamp,
    render_ass,
    render_srt,
)
from content_machine.models import AlignedTiming, ScriptWordTiming, SentenceTiming


def _word(
    index: int,
    text: str,
    start: float,
    end: float,
    *,
    sentence_id: int = 0,
) -> ScriptWordTiming:
    return ScriptWordTiming(
        index=index,
        word=text.lower(),
        start=start,
        end=end,
        sentence_id=sentence_id,
        surface=text,
    )


def _settings(**overrides) -> CaptionSettings:
    base = CaptionSettings(
        max_chars_per_line=42,
        max_lines=2,
        max_cps=17.0,
        min_cue_seconds=0.833,
        gap_merge_seconds=0.35,
        play_res_x=1920,
        play_res_y=1080,
    )
    return CaptionSettings(**{**base.__dict__, **overrides})


def test_format_srt_timestamp():
    assert format_srt_timestamp(0) == "00:00:00,000"
    assert format_srt_timestamp(7.5) == "00:00:07,500"
    assert format_srt_timestamp(3661.234) == "01:01:01,234"


def test_format_ass_timestamp():
    assert format_ass_timestamp(0) == "0:00:00.00"
    assert format_ass_timestamp(7.5) == "0:00:07.50"
    assert format_ass_timestamp(61.2) == "0:01:01.20"


def test_build_cues_respects_chars_per_line():
    # Many short words over a long duration so CPS is fine; CPL forces splits.
    words = []
    t = 0.0
    for i in range(20):
        w = "wording"
        words.append(_word(i, w, t, t + 0.5))
        t += 0.5
    aligned = AlignedTiming(words=words, total_duration=t)
    cues = build_cues(aligned, _settings(max_chars_per_line=20, max_cps=100))
    assert len(cues) > 1
    for cue in cues:
        for line in cue.text.split("\\N"):
            # Single tokens may exceed; multi-word lines must fit.
            if " " in line:
                assert len(line) <= 20


def test_build_cues_respects_cps():
    # One long phrase in a tiny window → must split (cannot keep all words together).
    words = [
        _word(0, "The", 0.0, 0.05),
        _word(1, "quick", 0.05, 0.10),
        _word(2, "brown", 0.10, 0.15),
        _word(3, "fox", 0.15, 0.20),
        _word(4, "jumps", 0.20, 0.25),
        _word(5, "over", 0.25, 0.30),
        _word(6, "lazy", 0.30, 0.35),
        _word(7, "dogs", 0.35, 0.40),
    ]
    aligned = AlignedTiming(words=words, total_duration=0.4)
    cues = build_cues(aligned, _settings(max_cps=17, min_cue_seconds=0.01))
    assert len(cues) >= 2
    # Multi-word cues must respect CPS; single-word atoms may exceed it.
    for cue in cues:
        plain = cue.text.replace("\\N", " ")
        if " " not in plain:
            continue
        duration = max(cue.end - cue.start, 1e-6)
        assert len(plain) / duration <= 17.5


def test_gap_policy_extends_short_gaps_leaves_long():
    words = [
        _word(0, "Hello", 0.0, 0.5),
        _word(1, "there", 0.6, 1.0),  # 0.1s gap → merge extend
        _word(2, "friend", 2.0, 2.5),  # 1.0s gap → leave
    ]
    aligned = AlignedTiming(words=words, total_duration=2.5)
    # Force one word per cue via tiny CPL... actually each word is short.
    # Use high CPS and force splits by sentence ids.
    words[1] = _word(1, "there", 0.6, 1.0, sentence_id=1)
    words[2] = _word(2, "friend", 2.0, 2.5, sentence_id=2)
    aligned = AlignedTiming(words=words, total_duration=2.5)
    cues = build_cues(
        aligned,
        _settings(min_cue_seconds=0.01, gap_merge_seconds=0.35),
    )
    assert len(cues) == 3
    # Short gap between cue0 and cue1 extended
    assert cues[0].end == pytest.approx(cues[1].start)
    # Long gap left between cue1 and cue2
    assert cues[2].start - cues[1].end >= 0.35


def test_min_duration_merges_tiny_fragment():
    words = [
        _word(0, "Once", 0.0, 1.0),
        _word(1, "upon", 1.0, 2.0),
        _word(2, "Hi", 2.0, 2.2),  # 0.2s fragment same sentence
    ]
    aligned = AlignedTiming(words=words, total_duration=2.2)
    cues = build_cues(
        aligned,
        _settings(
            max_chars_per_line=80,
            max_cps=100,
            min_cue_seconds=0.833,
        ),
    )
    # Tiny trailing "Hi" should merge into previous when CPL allows
    assert len(cues) == 1
    assert "Hi" in cues[0].text


def test_overlap_clamp():
    words = [
        _word(0, "One", 0.0, 1.2),
        _word(1, "Two", 1.0, 2.0, sentence_id=1),  # overlaps previous end
    ]
    aligned = AlignedTiming(words=words, total_duration=2.0)
    cues = build_cues(
        aligned,
        _settings(min_cue_seconds=0.01, max_cps=100, max_chars_per_line=80),
    )
    assert len(cues) == 2
    assert cues[0].end <= cues[1].start + 1e-9


def test_render_ass_playres_and_srt_roundtrip(tmp_path: Path):
    paths.ensure_project(tmp_path)
    words = [
        _word(0, "Hello", 0.0, 1.0),
        _word(1, "world", 1.0, 2.0),
    ]
    aligned = AlignedTiming(
        words=words,
        sentences=[SentenceTiming(id=0, text="Hello world", start=0.0, end=2.0)],
        total_duration=2.0,
    )
    (paths.aligned(tmp_path)).write_text(
        aligned.model_dump_json(indent=2), encoding="utf-8"
    )
    settings = _settings()
    arts = build_captions(tmp_path, settings=settings)
    srt = arts.srt_path.read_text(encoding="utf-8")
    ass = arts.ass_path.read_text(encoding="utf-8")
    assert "PlayResX: 1920" in ass
    assert "PlayResY: 1080" in ass
    assert "Style: Default,Arial," in ass
    assert "00:00:00,000 -->" in srt
    assert "Hello" in srt
    cues = build_cues(aligned, settings)
    assert "Hello" in render_srt(cues)
    assert "Dialogue: 0," in render_ass(cues, settings)


def test_empty_surface_falls_back_to_word():
    w = ScriptWordTiming(
        index=0, word="hello", start=0.0, end=1.0, sentence_id=0, surface=""
    )
    aligned = AlignedTiming(words=[w], total_duration=1.0)
    cues = build_cues(aligned, _settings(max_cps=100))
    assert cues[0].text.lower() == "hello"


def test_build_captions_requires_aligned(tmp_path: Path):
    paths.ensure_project(tmp_path)
    with pytest.raises(FileNotFoundError, match="align"):
        build_captions(tmp_path)
