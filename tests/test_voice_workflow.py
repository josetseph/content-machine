from __future__ import annotations

import numpy as np

from content_machine.voice_client import _concat_wavs, split_script_chunks


def test_split_script_chunks_keeps_short_text():
    text = "Slow and steady wins the race."
    assert split_script_chunks(text, max_chars=420) == [text]


def test_split_script_chunks_breaks_on_sentences():
    a = "A" * 100 + "."
    b = "B" * 100 + "."
    c = "C" * 100 + "."
    chunks = split_script_chunks(f"{a} {b} {c}", max_chars=150)
    assert len(chunks) >= 2
    assert all(len(c) <= 150 for c in chunks)
    assert "".join(chunks).replace(" ", "") == (a + b + c).replace(" ", "")


def test_concat_wavs_inserts_gap():
    sr = 1000
    a = np.ones(10, dtype=np.float32)
    b = np.ones(10, dtype=np.float32) * 2
    out = _concat_wavs([a, b], sr, gap_ms=10)
    assert out.shape[0] == 10 + 10 + 10  # 10ms gap at 1000Hz
    assert float(out[0]) == 1.0
    assert float(out[-1]) == 2.0
