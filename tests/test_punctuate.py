from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from content_machine import paths
from content_machine.punctuate import (
    _is_external_path,
    _peel_quotes,
    normalize_punct_label,
    overlap_chunks,
    prediction_to_text,
    preprocess_words,
    punctuate_text,
    restore_plain_segment,
)
from content_machine.speaker_voices import SpeakerVoice


def _comma_after(target: str):
    def restore(words: list[str]) -> list[list[object]]:
        tagged = []
        for w in words:
            label = "," if w.lower().strip("\"'") == target.lower() else "0"
            tagged.append([w, label, 1.0])
        return tagged

    return restore


def test_preprocess_keeps_numbers_and_apostrophes():
    words = preprocess_words("Ananse's 1,000 birds. Hello, world!")
    assert words == ["Ananse's", "1,000", "birds", "Hello", "world"]


def test_preprocess_strips_dashes_to_spaces():
    words = preprocess_words("Wait — he said")
    assert words == ["Wait", "he", "said"]


def test_prediction_to_text_appends_marks():
    tagged = [["Hello", "0", 1.0], ["world", ".", 1.0], ["How", "0", 1.0], ["are", "?"]]
    assert prediction_to_text(tagged) == "Hello world. How are?"


def test_normalize_punct_label_strips_prefixes():
    assert normalize_punct_label("LABEL_0") == "0"
    assert normalize_punct_label("B-.") == "."
    assert normalize_punct_label(",") == ","


def test_overlap_chunks_steps_by_n_minus_stride():
    words = [str(i) for i in range(10)]
    chunks = overlap_chunks(words, 6, 2)
    assert chunks[0] == ["0", "1", "2", "3", "4", "5"]
    assert chunks[1] == ["4", "5", "6", "7", "8", "9"]


def test_peel_quotes_straight_and_curly():
    assert _peel_quotes('"Hello there."') == ('"', '"', "Hello there.")
    assert _peel_quotes("“Hi”") == ("“", "”", "Hi")


def test_punctuate_text_adds_commas_inside_quotes():
    text = 'He said "hello there friend" and left.'
    out = punctuate_text(text, restore_words=_comma_after("there"))
    assert '"hello there, friend"' in out
    assert "said" in out
    from content_machine.dialogue_planner import normalize_script_tokens

    assert normalize_script_tokens(text) == normalize_script_tokens(out)


def test_punctuate_text_keeps_paragraph_breaks():
    text = (
        "Once upon a time in a happy village there was plenty of food water peace\n\n"
        "Next the birds flew far away looking for leftover grain in the fields today"
    )
    out = punctuate_text(text, restore_words=_comma_after("time"))
    assert "\n\n" in out
    assert "time," in out.split("\n\n")[0]


def test_skips_already_punctuated_prose():
    text = (
        "Once upon a time, in a village, there was food. "
        "Then the rain stopped. A drought began."
    )
    out = punctuate_text(text, restore_words=_comma_after("time"))
    assert out == text


def test_restores_run_on_without_periods():
    text = (
        "Once upon a time in a happy village there was plenty of food "
        "water peace and friendship and then the rain stopped"
    )
    out = punctuate_text(text, restore_words=_comma_after("time"))
    assert "time," in out
    from content_machine.dialogue_planner import normalize_script_tokens

    assert normalize_script_tokens(text) == normalize_script_tokens(out)


def test_restore_falls_back_when_words_change():
    def bad(words: list[str]) -> list[list[object]]:
        return [["nope", "0", 1.0]]

    original = (
        "Once upon a time in a happy village there was plenty of food "
        "water peace and friendship"
    )
    assert restore_plain_segment(original, bad) == original


def test_is_external_path_requires_volumes():
    assert _is_external_path(Path("/Volumes/NAS/Projects/models/fullstop"))
    assert not _is_external_path(Path("/Users/josetseph/.cache/huggingface"))
    assert not _is_external_path(Path.home() / ".cache" / "huggingface")


def test_ensure_rejects_home_cache(monkeypatch, tmp_path: Path):
    paths.ensure_project(tmp_path)
    from content_machine import punctuate as punct_mod

    monkeypatch.setattr(punct_mod, "punctuation_model_path", lambda: tmp_path / "model")
    with pytest.raises(RuntimeError, match="external drive"):
        punct_mod.ensure_punctuation_model()


def test_generate_voice_punctuates_turns_before_tts(tmp_path: Path):
    paths.ensure_project(tmp_path)
    from content_machine.pipeline import generate_voice_for_project

    (paths.script(tmp_path)).write_text("Hello world how are you\n")
    captured: dict = {}

    def fake_punctuate(texts: list[str]) -> list[str]:
        captured["in"] = list(texts)
        return ["Hello, world. How are you?"]

    class FakeClient:
        def require_base_model_path(self) -> Path:
            return tmp_path / "tts"

        def health_check(self) -> bool:
            return True

        def generate_voice_turns(self, *, turns, dest, force):
            captured["tts"] = turns
            dest.write_bytes(b"mp3")
            return dest, 0.1

    voice = SpeakerVoice(
        speaker="Narrator",
        ref_cache_dir=paths.voices_dir(tmp_path),
        language="English",
        seed=1,
    )

    with (
        patch("content_machine.pipeline.existing_audio", return_value=None),
        patch(
            "content_machine.dialogue_planner.ensure_dialogue_script",
            return_value={
                "turns": [{"speaker": "Narrator", "text": "Hello world how are you"}]
            },
        ),
        patch("content_machine.voice_samples.ensure_voice_sample_cast"),
        patch(
            "content_machine.speaker_voices.resolve_speaker_voice",
            return_value=voice,
        ),
        patch("content_machine.pipeline.unload_llm_models"),
        patch("content_machine.punctuate.punctuation_enabled", return_value=True),
        patch("content_machine.punctuate.punctuate_turns", side_effect=fake_punctuate),
        patch("content_machine.pipeline.QwenTtsClient", FakeClient),
    ):
        path = generate_voice_for_project(tmp_path, force=True)

    assert path == paths.narration(tmp_path)
    assert captured["in"] == ["Hello world how are you"]
    assert captured["tts"][0]["text"] == "Hello, world. How are you?"


def test_generate_voice_skips_punctuation_when_disabled(tmp_path: Path):
    paths.ensure_project(tmp_path)
    from content_machine.pipeline import generate_voice_for_project

    (paths.script(tmp_path)).write_text("Hello world how are you\n")
    captured: dict = {}

    class FakeClient:
        def require_base_model_path(self) -> Path:
            return tmp_path / "tts"

        def health_check(self) -> bool:
            return True

        def generate_voice_turns(self, *, turns, dest, force):
            captured["tts"] = turns
            dest.write_bytes(b"mp3")
            return dest, 0.1

    voice = SpeakerVoice(
        speaker="Narrator",
        ref_cache_dir=paths.voices_dir(tmp_path),
        language="English",
        seed=1,
    )

    with (
        patch("content_machine.pipeline.existing_audio", return_value=None),
        patch(
            "content_machine.dialogue_planner.ensure_dialogue_script",
            return_value={
                "turns": [{"speaker": "Narrator", "text": "Hello world how are you"}]
            },
        ),
        patch("content_machine.voice_samples.ensure_voice_sample_cast"),
        patch(
            "content_machine.speaker_voices.resolve_speaker_voice",
            return_value=voice,
        ),
        patch("content_machine.pipeline.unload_llm_models"),
        patch("content_machine.punctuate.punctuation_enabled", return_value=False),
        patch(
            "content_machine.punctuate.punctuate_turns",
            side_effect=AssertionError("should not punctuate"),
        ),
        patch("content_machine.pipeline.QwenTtsClient", FakeClient),
    ):
        generate_voice_for_project(tmp_path, force=True)

    assert captured["tts"][0]["text"] == "Hello world how are you"
