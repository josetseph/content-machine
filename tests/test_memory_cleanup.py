from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from content_machine import paths
from content_machine.llm_client import _unload_llama
from content_machine.memory import release_accelerator_memory
from content_machine.transcribe import transcribe_audio


def test_release_accelerator_memory_runs_gc(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        "content_machine.memory.gc.collect", lambda: calls.append("gc")
    )
    release_accelerator_memory()
    assert calls == ["gc"]


def test_unload_llama_closes_and_releases_memory() -> None:
    import content_machine.llm_client as llm_mod

    closed: list[bool] = []
    released: list[bool] = []

    class FakeLlama:
        def close(self) -> None:
            closed.append(True)

    llm_mod._llama_instance = FakeLlama()
    llm_mod._llama_path = "/tmp/fake.gguf"

    with patch(
        "content_machine.memory.release_accelerator_memory",
        lambda: released.append(True),
    ):
        _unload_llama()

    assert closed == [True]
    assert llm_mod._llama_instance is None
    assert llm_mod._llama_path is None
    assert released == [True]


def test_transcribe_audio_unloads_whisper(tmp_path: Path, monkeypatch) -> None:
    paths.ensure_project(tmp_path)
    audio = paths.narration(tmp_path)
    audio.write_bytes(b"fake")
    out = paths.whisper_raw(tmp_path)
    released: list[bool] = []

    word = SimpleNamespace(word=" hello ", start=0.0, end=0.4)
    seg = SimpleNamespace(text=" hello ", start=0.0, end=0.4, words=[word])

    class FakeModel:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def transcribe(self, *_args, **_kwargs):
            return iter([seg]), None

    monkeypatch.setattr(
        "content_machine.transcribe.load_config",
        lambda: {
            "whisper": {
                "model_path": "",
                "model_id": "tiny",
                "device": "cpu",
                "compute_type": "int8",
                "word_timestamps": True,
            }
        },
    )
    monkeypatch.setattr(
        "content_machine.transcribe.release_accelerator_memory",
        lambda: released.append(True),
    )

    with patch("faster_whisper.WhisperModel", FakeModel):
        result = transcribe_audio(audio, out)

    assert len(result.segments) == 1
    assert result.segments[0].words[0].word == "hello"
    assert out.exists()
    assert released == [True]
