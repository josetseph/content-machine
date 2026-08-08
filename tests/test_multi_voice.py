from __future__ import annotations

from pathlib import Path

import pytest

from content_machine.dialogue_planner import (
    NARRATOR_SPEAKER,
    narrator_only_turns,
    normalize_script_tokens,
    validate_dialogue_turns,
)
from content_machine.speaker_voices import (
    is_narrator,
    resolve_speaker_voice,
    speaker_ref_dir,
    unique_speakers,
)
from content_machine.voice_client import QwenTtsClient


def test_normalize_script_tokens_ignores_punctuation():
    assert normalize_script_tokens("Hello, world!") == ["hello", "world"]
    assert normalize_script_tokens('He said: "Hi."') == ["he", "said", "hi"]


def test_validate_dialogue_turns_accepts_exact_slices():
    script = 'Once upon a time. "Hello," said Fox. The end.'
    turns = [
        {"speaker": "Narrator", "text": "Once upon a time. "},
        {"speaker": "Fox", "text": '"Hello,"'},
        {"speaker": "Narrator", "text": " said Fox. The end."},
    ]
    cleaned = validate_dialogue_turns(script, turns)
    assert cleaned[1]["speaker"] == "Fox"
    assert normalize_script_tokens(" ".join(t["text"] for t in cleaned)) == (
        normalize_script_tokens(script)
    )


def test_validate_dialogue_turns_rejects_paraphrase():
    script = "Once upon a time the fox ran."
    turns = [
        {"speaker": "Narrator", "text": "Long ago a fox ran."},
    ]
    with pytest.raises(RuntimeError, match="token mismatch"):
        validate_dialogue_turns(script, turns)


def test_validate_dialogue_turns_requires_narrator():
    with pytest.raises(RuntimeError, match="Narrator"):
        validate_dialogue_turns(
            "Hi there friend",
            [{"speaker": "Fox", "text": "Hi there friend"}],
        )


def test_narrator_only_turns():
    script = "Just prose with no quotes."
    turns = narrator_only_turns(script)
    assert turns == [{"speaker": NARRATOR_SPEAKER, "text": script}]
    validate_dialogue_turns(script, turns)


def test_speaker_ref_dir_narrator_vs_character(tmp_path: Path):
    assert speaker_ref_dir(tmp_path, "Narrator") == tmp_path / "voices"
    assert speaker_ref_dir(tmp_path, "Ananse") == tmp_path / "voices" / "ananse"
    assert is_narrator("Narrator")
    assert not is_narrator("Ananse")


def test_unique_speakers_preserves_order():
    turns = [
        {"speaker": "Narrator", "text": "a"},
        {"speaker": "Fox", "text": "b"},
        {"speaker": "Narrator", "text": "c"},
        {"speaker": "fox", "text": "d"},
    ]
    assert unique_speakers(turns) == ["Narrator", "Fox"]


def test_resolve_speaker_prefers_user_ref(tmp_path: Path, monkeypatch):
    slug_dir = tmp_path / "voices" / "fox"
    slug_dir.mkdir(parents=True)
    (slug_dir / "voice_ref.wav").write_bytes(b"RIFF")
    (slug_dir / "voice_ref.txt").write_text("Hello sample.\n", encoding="utf-8")
    # Even with voice.yaml, user ref wins (instruct unused).
    (slug_dir / "voice.yaml").write_text(
        "instruct: A warm young adult female fox, high pitch, quick pace, "
        "cheerful and bright, crisp, suitable for YouTube character dialogue.\n"
        "language: English\n"
        "seed: 1\n",
        encoding="utf-8",
    )

    sv = resolve_speaker_voice(
        tmp_path,
        "Fox",
        script="Fox said hello.",
        unload_llm_after_plan=False,
    )
    assert sv.has_ref
    assert sv.ref_cache_dir == slug_dir
    assert sv.instruct == ""


def test_resolve_narrator_uses_project_voice_yaml(tmp_path: Path):
    voices = tmp_path / "voices"
    voices.mkdir()
    (tmp_path / "voice.yaml").write_text(
        "name: narrator\n"
        "instruct: A warm middle-aged male narrator, medium-low pitch, moderate "
        "deliberate pace, calm and reassuring, rich and mellow, suitable for "
        "YouTube illustrated-story narration.\n"
        "language: English\n"
        "seed: 42\n"
        "voice_brief: warm narrator\n"
        "expanded_from_brief: true\n",
        encoding="utf-8",
    )
    sv = resolve_speaker_voice(
        tmp_path,
        "Narrator",
        script="Hello world.",
        unload_llm_after_plan=False,
    )
    assert not sv.has_ref
    assert "middle-aged" in sv.instruct
    assert sv.seed == 42
    assert sv.ref_cache_dir == voices


def test_generate_voice_turns_switches_refs(tmp_path: Path, monkeypatch):
    narr = tmp_path / "voices"
    fox = tmp_path / "voices" / "fox"
    narr.mkdir(parents=True)
    fox.mkdir(parents=True)
    (narr / "voice_ref.wav").write_bytes(b"RIFF")
    (narr / "voice_ref.txt").write_text("Narrator sample.\n", encoding="utf-8")
    (fox / "voice_ref.wav").write_bytes(b"RIFF")
    (fox / "voice_ref.txt").write_text("Fox sample.\n", encoding="utf-8")

    dest = tmp_path / "audio.mp3"
    client = QwenTtsClient()

    prompts_created: list[str] = []
    clone_calls: list[str] = []

    class FakeClone:
        def create_voice_clone_prompt(self, **kwargs):
            prompts_created.append(str(kwargs.get("ref_audio")))
            return {"prompt": len(prompts_created)}

        def generate_voice_clone(self, **kwargs):
            text = kwargs.get("text")
            if isinstance(text, list):
                clone_calls.extend(text)
                wavs = [__import__("numpy").zeros(100, dtype="float32") for _ in text]
            else:
                clone_calls.append(str(text))
                wavs = [__import__("numpy").zeros(100, dtype="float32")]
            return wavs, 24000

    monkeypatch.setattr(client, "base_model_path", lambda: Path("/fake/base"))
    monkeypatch.setattr(client, "_load", lambda path: FakeClone())
    def fake_write(wav, sr, dest_path):
        dest_path.write_bytes(b"mp3")
        return dest_path

    monkeypatch.setattr(
        "content_machine.voice_client._write_audio",
        fake_write,
    )
    monkeypatch.setattr(
        "content_machine.voice_client._unload_model",
        lambda model: None,
    )

    path, elapsed = client.generate_voice_turns(
        turns=[
            {
                "speaker": "Narrator",
                "text": "Once upon a time.",
                "ref_cache_dir": narr,
                "instruct": "",
                "language": "English",
                "seed": 1,
            },
            {
                "speaker": "Fox",
                "text": "Hello there.",
                "ref_cache_dir": fox,
                "instruct": "",
                "language": "English",
                "seed": 2,
            },
        ],
        dest=dest,
        force=True,
    )
    assert path == dest
    assert dest.exists()
    assert len(prompts_created) == 2
    assert clone_calls == ["Once upon a time.", "Hello there."]
    assert elapsed >= 0
