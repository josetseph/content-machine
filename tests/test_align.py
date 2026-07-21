from __future__ import annotations

from content_machine.transcribe import split_sentences


def test_split_sentences():
    text = "Hello world. Another sentence! And a third?"
    parts = split_sentences(text)
    assert len(parts) == 3
    assert parts[0] == "Hello world."


def test_split_paragraphs():
    text = "First paragraph sentence one. Sentence two.\n\nSecond paragraph."
    parts = split_sentences(text)
    assert len(parts) >= 2
