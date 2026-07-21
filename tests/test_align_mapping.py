from __future__ import annotations

from content_machine.align import _align_word_sequences, _tokenize_sentence
from content_machine.models import WordTiming


def test_align_word_sequences():
    script = ["farmer", "mybrow", "was", "looking"]
    whisper = [
        WordTiming(word="farmer", start=0.0, end=0.4),
        WordTiming(word="mybrow", start=0.4, end=0.8),
        WordTiming(word="was", start=0.8, end=1.0),
        WordTiming(word="looking", start=1.0, end=1.5),
    ]
    mapping = _align_word_sequences(script, whisper)
    assert mapping == [0, 1, 2, 3]


def test_tokenize_sentence():
    assert _tokenize_sentence("Hello, world!") == ["hello", "world"]
