"""Shots need a floor as well as a ceiling.

A 1.7 minute story planned 37 shots — a cut every 3 seconds, with three beats
under 1.5s and one at 0.92s. A clip that brief cannot show a movement
completing: the reference-to-video model rendered a fox running without
travelling, because there was no room for it to travel.

Measured guidance: coherent AI video sits at 3-10s per clip, and narrated
storytelling at 5-15s with a new visual beat every 5-7s. Commercial pacing
(1-4s) is a different genre.
"""

from __future__ import annotations

import pytest

from content_machine.cue_timing import (
    build_display_windows,
    merge_short_holds,
    resolve_cues,
)
from content_machine.models import ScriptWordTiming


def _words(n: int, step: float = 0.5) -> list[ScriptWordTiming]:
    return [
        ScriptWordTiming(
            index=i, word=f"w{i}", surface=f"w{i}",
            start=i * step, end=(i + 1) * step, sentence_id=0,
        )
        for i in range(n)
    ]


def test_a_shot_under_the_floor_is_merged_away():
    words = _words(40)                       # 20s of audio
    # w10 opens a window that lasts only until w11 at 5.5s — a 0.5s shot.
    cues = ["w0", "w10", "w11", "w20"]
    out = merge_short_holds(cues, words, audio_duration=20.0, min_hold_sec=3.0)
    assert "w10" not in out, "the cue opening the 0.5s hold should be dropped"
    assert out == ["w0", "w11", "w20"]


def test_the_opening_shot_is_never_dropped():
    """It has no predecessor to merge into."""
    words = _words(40)
    out = merge_short_holds(["w0", "w1", "w20"], words,
                            audio_duration=20.0, min_hold_sec=3.0)
    assert out[0] == "w0"


def test_nothing_is_merged_when_every_shot_clears_the_floor():
    words = _words(40)
    cues = ["w0", "w10", "w20", "w30"]
    assert merge_short_holds(cues, words, audio_duration=20.0, min_hold_sec=3.0) == cues


def test_a_zero_floor_is_a_no_op():
    words = _words(40)
    cues = ["w0", "w1", "w2"]
    assert merge_short_holds(cues, words, audio_duration=20.0, min_hold_sec=0.0) == cues


def test_every_surviving_shot_clears_the_floor():
    words = _words(60)
    cues = [f"w{i}" for i in (0, 2, 3, 10, 11, 20, 40, 41)]
    out = merge_short_holds(cues, words, audio_duration=30.0, min_hold_sec=3.0)
    windows = build_display_windows(
        resolve_cues(out, words), audio_duration=30.0, lead_with_first=True
    )
    short = [(a, b) for a, b in windows[1:] if (b - a) < 3.0]
    assert not short, f"shots below the floor survived: {short}"


def test_the_configured_pacing_lands_in_the_researched_range():
    """MiniMax H3 documents clips of roughly 5-15s, which is also where
    narrated storytelling sits. We had a 3s floor, so a third of one run's
    shots were below what the engine is tuned for."""
    from content_machine.config import load_config

    cfg = load_config()["scene_planner"]
    per_min = cfg["max_scenes_per_minute"]
    nominal = 60.0 / per_min
    assert 5.0 <= nominal <= 10.0, f"{per_min}/min puts a shot at {nominal:.1f}s"
    assert cfg["min_hold_sec"] >= 5.0, "below H3's documented floor"
    assert cfg["max_hold_sec"] <= 15.0, "beyond H3's documented ceiling"
    assert cfg["min_hold_sec"] < cfg["max_hold_sec"]


def test_the_opening_shot_is_held_to_the_floor_too():
    """It used to be exempt: merge_short_holds skipped index 0 because there is
    no predecessor to merge into. So a run opened on a 3.0s shot under a 5.0s
    floor. Dropping the NEXT cue merges the opener forward instead."""
    words = _words(40)
    cues = ["w0", "w4", "w20"]          # 2.0s, 8.0s, then the rest

    out = merge_short_holds(cues, words, audio_duration=20.0, min_hold_sec=5.0)

    assert out[0] == "w0", "the first picture must survive"
    assert "w4" not in out, "the cue that ended the short opener is the one to go"


def test_merging_shorts_cannot_leave_a_shot_over_the_ceiling():
    """The ceiling ran before the floor, and merging two shorts can exceed it.
    One run produced a 15.9s shot against a 15.0s max."""
    import inspect

    from content_machine import scene_planner

    src = inspect.getsource(scene_planner)
    first = src.index("cue_texts = split_long_holds")
    merge = src.index("cue_texts = merge_short_holds")
    last = src.rindex("cue_texts = split_long_holds")

    assert first < merge < last, "the ceiling must also be applied after merging"
