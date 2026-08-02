from __future__ import annotations

import numpy as np
import pytest

from content_machine.voice_client import (
    VOICE_REF_CONVERTED_NAME,
    _concat_wavs,
    ensure_voice_ref_wav,
    find_voice_ref_source,
    resolve_voice_ref,
    split_script_chunks,
)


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


def test_resolve_voice_ref_none_without_wav(tmp_path):
    assert resolve_voice_ref(None) is None
    assert resolve_voice_ref(tmp_path) is None


def test_resolve_voice_ref_wav_only_uses_x_vector(tmp_path):
    wav = tmp_path / "voice_ref.wav"
    wav.write_bytes(b"RIFF")
    ref = resolve_voice_ref(tmp_path)
    assert ref is not None
    assert ref.wav_path == wav
    assert ref.original_path == wav
    assert ref.ref_text is None
    assert ref.x_vector_only is True


def test_resolve_voice_ref_with_transcript(tmp_path):
    (tmp_path / "voice_ref.wav").write_bytes(b"RIFF")
    (tmp_path / "voice_ref.txt").write_text(
        "  Once upon a time,\nthere was an ant.  \n",
        encoding="utf-8",
    )
    ref = resolve_voice_ref(tmp_path)
    assert ref is not None
    assert ref.x_vector_only is False
    assert ref.ref_text == "Once upon a time, there was an ant."


def test_resolve_voice_ref_empty_transcript_errors(tmp_path):
    (tmp_path / "voice_ref.wav").write_bytes(b"RIFF")
    (tmp_path / "voice_ref.txt").write_text("   \n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="empty"):
        resolve_voice_ref(tmp_path)


def test_find_voice_ref_source_prefers_wav_and_ignores_txt(tmp_path):
    (tmp_path / "voice_ref.txt").write_text("hi\n", encoding="utf-8")
    mp3 = tmp_path / "voice_ref.mp3"
    wav = tmp_path / "voice_ref.wav"
    mp3.write_bytes(b"mp3")
    wav.write_bytes(b"wav")
    assert find_voice_ref_source(tmp_path) == wav


def test_find_voice_ref_source_accepts_mp3(tmp_path):
    mp3 = tmp_path / "voice_ref.mp3"
    mp3.write_bytes(b"mp3")
    assert find_voice_ref_source(tmp_path) == mp3


def test_ensure_voice_ref_wav_converts_non_wav(tmp_path, monkeypatch):
    src = tmp_path / "voice_ref.m4a"
    src.write_bytes(b"m4a")
    calls: list[list[str]] = []

    def fake_run(cmd, capture_output=True, text=True):
        calls.append(list(cmd))
        dest = tmp_path / VOICE_REF_CONVERTED_NAME
        dest.write_bytes(b"RIFF")

        class Result:
            returncode = 0
            stderr = ""
            stdout = ""

        return Result()

    monkeypatch.setattr(
        "content_machine.voice_client.find_ffmpeg", lambda: "ffmpeg"
    )
    monkeypatch.setattr("content_machine.voice_client.subprocess.run", fake_run)

    out = ensure_voice_ref_wav(src, tmp_path)
    assert out.name == VOICE_REF_CONVERTED_NAME
    assert out.is_file()
    assert calls and calls[0][0] == "ffmpeg"
    assert "-ar" in calls[0] and "24000" in calls[0]

    # Second call should reuse cache (no new ffmpeg).
    calls.clear()
    out2 = ensure_voice_ref_wav(src, tmp_path)
    assert out2 == out
    assert calls == []


def test_resolve_voice_ref_mp3_with_transcript(tmp_path, monkeypatch):
    (tmp_path / "voice_ref.mp3").write_bytes(b"mp3")
    (tmp_path / "voice_ref.txt").write_text("Hello world.\n", encoding="utf-8")

    def fake_ensure(source, ref_cache_dir):
        dest = ref_cache_dir / VOICE_REF_CONVERTED_NAME
        dest.write_bytes(b"RIFF")
        return dest

    monkeypatch.setattr(
        "content_machine.voice_client.ensure_voice_ref_wav", fake_ensure
    )
    ref = resolve_voice_ref(tmp_path)
    assert ref is not None
    assert ref.original_path.name == "voice_ref.mp3"
    assert ref.wav_path.name == VOICE_REF_CONVERTED_NAME
    assert ref.ref_text == "Hello world."
    assert ref.x_vector_only is False
