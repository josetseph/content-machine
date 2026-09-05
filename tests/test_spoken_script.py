"""The spoken script drops what the voice already says.

A dialogue tag tells a reader who spoke; a listener heard the voice change. Read
aloud it is a two-word fragment between two other speakers, and synthesising it
alone gives it its own utterance contour and its own rushed delivery. Cutting it
out of a longer read is not an option either: at a mid-sentence speaker switch
there is no silence to cut at — measured, energy never drops below -14 dB
between "bird," and "answered".

So it is dropped, and what remains merges into one continuous run per speaker.
"""

from __future__ import annotations

import pytest

from content_machine.spoken import (
    build_spoken_units,
    is_dialogue_tag,
    spoken_text,
)


@pytest.mark.parametrize(
    "text",
    ["he pleaded.", "answered the Farmer,", "said Brin", "she whispered.",
     '"he replied,"', "the Farmer answered."],
)
def test_a_bare_attribution_is_a_tag(text):
    assert is_dialogue_tag(text)


@pytest.mark.parametrize(
    "text",
    [
        "he pleaded, and the Farmer only laughed.",   # carries its own clause
        "The Stork begged the Farmer to let him go.",  # narration, not a tag
        "You are judged by the company you keep.",
    ],
)
def test_narration_is_not_a_tag(text):
    assert not is_dialogue_tag(text)


def test_a_character_turn_is_never_a_tag():
    """Only the narrator attributes; a character saying 'he said' is dialogue."""
    assert not is_dialogue_tag("he pleaded.", speaker="The Stork")


TURNS = [
    {"speaker": "Narrator", "text": "The Stork begged the Farmer to let him go."},
    {"speaker": "The Stork", "text": '"Please spare me,"'},
    {"speaker": "Narrator", "text": " he pleaded. "},
    {"speaker": "The Stork", "text": '"I belong to the Stork family."'},
    {"speaker": "The Farmer", "text": '"You may be a very good bird,"'},
    {"speaker": "Narrator", "text": " answered the Farmer, "},
    {"speaker": "The Farmer", "text": '"but I caught you with the Cranes."'},
]


def test_tags_are_dropped_and_speakers_merge():
    units = build_spoken_units(TURNS)
    assert [u["speaker"] for u in units] == ["Narrator", "The Stork", "The Farmer"]
    joined = " ".join(u["text"] for u in units)
    assert "he pleaded" not in joined
    assert "answered the Farmer" not in joined


def test_the_comma_a_tag_left_becomes_a_full_stop():
    """'"Please spare me," he pleaded. "I belong…' must not become a splice."""
    units = build_spoken_units(TURNS)
    stork = next(u for u in units if u["speaker"] == "The Stork")
    assert stork["text"].startswith('"Please spare me. I belong'), stork["text"]
    assert "me, I belong" not in stork["text"], "comma splice"


def test_a_conjunction_keeps_its_comma():
    """'a very good bird,' + 'but I caught you' was always one sentence."""
    units = build_spoken_units(TURNS)
    farmer = next(u for u in units if u["speaker"] == "The Farmer")
    assert "good bird, but I caught you" in farmer["text"], farmer["text"]


def test_one_quotation_is_not_closed_and_reopened():
    """The inner quotes existed only because a tag stood between the halves."""
    units = build_spoken_units(TURNS)
    stork = next(u for u in units if u["speaker"] == "The Stork")
    assert stork["text"].count('"') == 2, stork["text"]


def test_every_unit_is_one_speaker_speaking_continuously():
    """That is what makes it synthesisable whole, which is the entire point."""
    units = build_spoken_units(TURNS)
    for a, b in zip(units, units[1:]):
        assert a["speaker"] != b["speaker"], "adjacent units must differ"


def test_keeping_tags_still_merges_but_changes_nothing_else():
    units = build_spoken_units(TURNS, drop_tags=False)
    joined = " ".join(u["text"] for u in units)
    assert "he pleaded" in joined
    assert len(units) > 3


def test_spoken_text_is_what_alignment_will_see():
    units = build_spoken_units(TURNS)
    text = spoken_text(units)
    assert "he pleaded" not in text
    assert text.startswith("The Stork begged")


def test_a_voice_change_gets_a_longer_pause_than_a_chunk_break():
    """One uniform gap treats '…spare me,' / 'he pleaded' — one sentence — the
    same as a change of character, and sounds like neither."""
    import numpy as np

    from content_machine.voice_client import _concat_wavs

    sr = 1000
    wavs = [np.ones(sr, dtype=np.float32) for _ in range(3)]
    out = _concat_wavs(wavs, sr, gaps_ms=[100, 350])
    assert len(out) == 3 * sr + int(sr * 0.10) + int(sr * 0.35)


def test_the_manifest_offsets_follow_the_same_schedule(tmp_path):
    """If the manifest assumes a uniform gap the audio does not use, every turn
    boundary after the first is wrong — and lip sync reads those offsets."""
    import numpy as np

    from content_machine.voice_client import _concat_wavs, _write_turn_manifest
    import json

    sr = 1000
    prepared = [
        {"speaker": "A", "text": "one", "chunks": ["one"]},
        {"speaker": "B", "text": "two", "chunks": ["two"]},
    ]
    wavs = [np.ones(sr, dtype=np.float32), np.ones(sr, dtype=np.float32)]
    gaps = [350]
    audio = _concat_wavs(wavs, sr, gaps_ms=gaps)
    dest = tmp_path / "narration.mp3"
    _write_turn_manifest(prepared, wavs, sr, dest, gaps_ms=gaps)
    turns = json.loads((tmp_path / "turns.json").read_text())["turns"]
    assert turns[0]["start"] == 0.0
    assert turns[1]["start"] == pytest.approx(1.0 + 0.35, abs=0.01)
    assert turns[-1]["end"] == pytest.approx(len(audio) / sr, abs=0.01)


def test_alignment_reads_the_spoken_script_when_one_exists():
    """script.txt still holds the tags; the audio does not."""
    import inspect

    from content_machine import pipeline

    src = inspect.getsource(pipeline.align_project)
    assert "spoken_script" in src
    assert src.index("spoken_script") < src.index("paths.script(")
