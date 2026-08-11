from __future__ import annotations

from content_machine.cue_timing import (
    build_display_windows,
    find_cue_word_index,
    resolve_cues,
    split_long_holds,
)
from content_machine.models import ScriptWordTiming


def _words(pairs: list[tuple[str, float, float]], sentence_id: int = 0) -> list[ScriptWordTiming]:
    out: list[ScriptWordTiming] = []
    for i, (w, start, end) in enumerate(pairs):
        out.append(
            ScriptWordTiming(
                index=i,
                word=w.lower(),
                surface=w,
                start=start,
                end=end,
                sentence_id=sentence_id,
            )
        )
    return out


def test_find_cue_matches_contiguous_phrase():
    words = _words(
        [
            ("Once", 0.0, 0.2),
            ("upon", 0.2, 0.4),
            ("a", 0.4, 0.5),
            ("time", 0.5, 0.8),
            ("the", 1.0, 1.1),
            ("Fox", 1.1, 1.4),
            ("arrived", 1.4, 1.8),
        ]
    )
    assert find_cue_word_index(words, "the Fox") == 4
    assert words[find_cue_word_index(words, "the Fox")].start == 1.0


def test_find_cue_matches_curly_quoted_whisper_tokens():
    """Whisper often glues “ ” onto tokens; cues quote ASCII — must still match."""
    words = _words(
        [
            ("she", 0.0, 0.2),
            ("said", 0.2, 0.4),
            ("“we", 0.4, 0.6),
            ("are", 0.6, 0.8),
            ("storing", 0.8, 1.0),
            ("food", 1.0, 1.2),
            ("“when", 1.2, 1.4),
            ("the", 1.4, 1.5),
            ("snow", 1.5, 1.7),
            ("comes", 1.7, 1.9),
            ("the", 2.0, 2.1),
            ("grasshopper", 2.1, 2.4),
            ("laughed", 2.4, 2.7),
            ("when", 10.0, 10.2),  # late decoy — soft-match used to jump here
            ("they", 10.2, 10.4),
            ("should", 10.4, 10.6),
        ]
    )
    assert find_cue_word_index(words, "We are storing food") == 2
    assert find_cue_word_index(words, "When the snow comes", min_index=3) == 6
    assert find_cue_word_index(words, "The grasshopper laughed.", min_index=7) == 10


def test_find_cue_does_not_soft_match_first_token_only():
    words = _words(
        [
            ("the", 0.0, 0.1),
            ("cat", 0.1, 0.3),
            ("sat", 0.3, 0.5),
            ("the", 5.0, 5.1),
            ("dog", 5.1, 5.3),
        ]
    )
    import pytest

    with pytest.raises(ValueError, match="Could not resolve cue"):
        find_cue_word_index(words, "the fox", min_index=0)


def test_resolve_cues_are_monotonic():
    words = _words(
        [
            ("Hello", 0.0, 0.3),
            ("world", 0.3, 0.6),
            ("said", 1.0, 1.2),
            ("the", 1.2, 1.3),
            ("Fox", 1.3, 1.6),
            ("later", 2.0, 2.3),
        ]
    )
    resolved = resolve_cues(["Hello world", "the Fox"], words)
    assert resolved[0].start == 0.0
    assert resolved[1].start == 1.2
    assert resolved[1].word_index > resolved[0].word_index


def test_display_windows_cover_audio_from_zero():
    words = _words(
        [
            ("A", 0.5, 0.7),
            ("B", 2.0, 2.2),
            ("C", 4.0, 4.2),
        ]
    )
    resolved = resolve_cues(["A", "B", "C"], words)
    windows = build_display_windows(resolved, audio_duration=5.0, lead_with_first=True)
    assert windows[0] == (0.0, 2.0)
    assert windows[1][0] == 2.0
    assert windows[-1][1] == 5.0


def test_split_long_holds_inserts_mid_cue():
    # One long span ~12s with many words → should insert a mid cue.
    pairs = [(f"w{i}", float(i), float(i) + 0.9) for i in range(12)]
    words = _words(pairs)
    cues = split_long_holds(
        ["w0"],
        words,
        audio_duration=12.0,
        max_hold_sec=7.0,
    )
    assert len(cues) >= 2


def test_split_long_holds_keeps_splitting_until_max_hold():
    # ~40s with one cue — must keep inserting past the old fixed round cap.
    pairs = [(f"w{i}", float(i), float(i) + 0.95) for i in range(40)]
    words = _words(pairs)
    cues = split_long_holds(
        ["w0"],
        words,
        audio_duration=40.0,
        max_hold_sec=7.0,
    )
    resolved = resolve_cues(cues, words)
    windows = build_display_windows(resolved, audio_duration=40.0, lead_with_first=True)
    assert all((end - start) <= 7.0 + 1e-6 for start, end in windows)
    assert len(cues) >= 6
