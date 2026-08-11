from unittest.mock import MagicMock
from pathlib import Path

import pytest

from content_machine.llm_client import (
    LLMClient,
    _assistant_text,
    lm_studio_server_base,
    resolve_gguf_path,
    strip_thinking,
    unload_llm_models,
)
from content_machine.project_log import log_llm_call, project_logging


def test_lm_studio_server_base_strips_v1_suffix():
    assert lm_studio_server_base("http://127.0.0.1:1234/v1") == "http://127.0.0.1:1234"
    assert lm_studio_server_base("http://127.0.0.1:1234/v1/") == "http://127.0.0.1:1234"


def test_resolve_gguf_path_file(tmp_path: Path):
    gguf = tmp_path / "model-Q4_0.gguf"
    gguf.write_bytes(b"gguf")
    assert resolve_gguf_path(gguf) == gguf


def test_resolve_gguf_path_directory_prefers_q4(tmp_path: Path):
    (tmp_path / "mmproj-foo.gguf").write_bytes(b"mm")
    (tmp_path / "model-Q8_0.gguf").write_bytes(b"q8")
    q4 = tmp_path / "model-Q4_0.gguf"
    q4.write_bytes(b"q4")
    assert resolve_gguf_path(tmp_path) == q4


def test_strip_thinking_removes_gemma_channel():
    from content_machine.llm_client import extract_thinking

    raw = "<|channel>thought\nlong reasoning\n<channel|>{\"ok\": true}"
    assert strip_thinking(raw) == '{"ok": true}'
    thinking, answer = extract_thinking(raw)
    assert "long reasoning" in thinking
    assert answer == '{"ok": true}'


def test_log_llm_call_includes_thinking_and_raw(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    with project_logging(project, "plan-frames", debug=True):
        log_llm_call(
            system="sys",
            user="user",
            response={"ok": True},
            model="gemma",
            provider="llama_cpp",
            raw_response="<|channel>thought\nhmm\n<channel|>{\"ok\": true}",
            thinking="hmm",
            answer='{"ok": true}',
            elapsed_sec=1.2,
            attempt=1,
            max_tokens=18432,
            n_ctx=32768,
            enable_thinking=True,
        )
    text = (project / "logs" / "pipeline.log").read_text(encoding="utf-8")
    assert "thinking" in text
    assert "hmm" in text
    assert "raw_response" in text
    assert "llama_cpp" in text


def test_unload_models_posts_native_unload(monkeypatch):
    client = LLMClient.__new__(LLMClient)
    client.provider = "lmstudio"
    client.model = "google/gemma-4-12b-qat"
    client._server_base = "http://127.0.0.1:1234"
    client.unload_after_use = True

    posted: list[dict] = []

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

    class FakeHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None):
            posted.append({"url": url, "json": json})
            return FakeResponse()

        def get(self, url):
            return FakeResponse()

    monkeypatch.setattr("content_machine.llm_client.httpx.Client", FakeHttpClient)
    monkeypatch.setattr(client, "_resolve_instance_id", lambda: "google/gemma-4-12b-qat")

    client.unload_models()

    assert posted == [
        {
            "url": "http://127.0.0.1:1234/api/v1/models/unload",
            "json": {"instance_id": "google/gemma-4-12b-qat"},
        }
    ]


def test_unload_models_skipped_when_disabled(monkeypatch):
    client = LLMClient.__new__(LLMClient)
    client.provider = "llama_cpp"
    client.unload_after_use = False

    def fail_unload():
        raise AssertionError("should not unload when unload_after_use is false")

    monkeypatch.setattr("content_machine.llm_client._unload_llama", fail_unload)
    client.unload_models()


def test_assistant_text_falls_back_to_reasoning_content():
    msg = MagicMock()
    msg.content = ""
    msg.reasoning_content = "The user wants OK."
    assert _assistant_text(msg) == "The user wants OK."


@pytest.fixture(autouse=True)
def _fresh_probe_cache(monkeypatch):
    """Each test starts with no cached probe results."""
    monkeypatch.setattr("content_machine.llm_client._PROBED_MODELS", set())


def test_require_configured_model_accepts_probe(monkeypatch):
    from content_machine.llm_client import ChatResult

    client = LLMClient.__new__(LLMClient)
    client.provider = "lmstudio"
    client.model = "google/gemma-4-12b-qat"
    client.log_stream = False
    monkeypatch.setattr(client, "health_check", lambda: True)
    monkeypatch.setattr(client, "list_model_ids", lambda: ["google/gemma-4-12b-qat"])
    monkeypatch.setattr(
        client,
        "_chat",
        lambda messages, temperature=None: ChatResult(raw="OK", thinking="", answer="OK"),
    )
    client.require_configured_model()


def test_require_configured_model_retries_empty_probe(monkeypatch):
    from content_machine.llm_client import ChatResult

    client = LLMClient.__new__(LLMClient)
    client.provider = "lmstudio"
    client.model = "google/gemma-4-12b-qat"
    client.log_stream = False
    calls = {"n": 0}

    def chat(messages, temperature=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return ChatResult(raw="", thinking="", answer="")
        return ChatResult(raw="OK", thinking="", answer="OK")

    monkeypatch.setattr(client, "health_check", lambda: True)
    monkeypatch.setattr(client, "list_model_ids", lambda: ["google/gemma-4-12b-qat"])
    monkeypatch.setattr(client, "_chat", chat)
    client.require_configured_model()
    assert calls["n"] == 2


def test_require_configured_model_fails_after_probe_retries_exhausted(monkeypatch):
    from content_machine.llm_client import ChatResult

    client = LLMClient.__new__(LLMClient)
    client.provider = "lmstudio"
    client.model = "google/gemma-4-12b-qat"
    client.log_stream = False
    monkeypatch.setattr(client, "health_check", lambda: True)
    monkeypatch.setattr(client, "list_model_ids", lambda: ["google/gemma-4-12b-qat"])
    monkeypatch.setattr(
        client,
        "_chat",
        lambda messages, temperature=None: ChatResult(raw="", thinking="", answer=""),
    )

    with pytest.raises(RuntimeError, match="empty response"):
        client.require_configured_model()


def test_require_configured_model_raises_when_model_missing(monkeypatch):
    client = LLMClient.__new__(LLMClient)
    client.provider = "lmstudio"
    client.model = "google/gemma-4-12b-qat"
    monkeypatch.setattr(client, "health_check", lambda: True)
    monkeypatch.setattr(client, "list_model_ids", lambda: ["other/model"])

    with pytest.raises(RuntimeError, match="not loaded"):
        client.require_configured_model()


def test_unload_llm_models_delegates(monkeypatch):
    called: list[bool] = []

    class FakeClient:
        def unload_models(self) -> None:
            called.append(True)

    monkeypatch.setattr("content_machine.llm_client.LLMClient", lambda: FakeClient())
    unload_llm_models()
    assert called == [True]


# cfg mirrors what the loader sees, so _fit_max_tokens and _get_llama agree
# on the effective n_ctx (16384 here: 10240 + 4096 < 16384).
_FIT_CFG = {"n_ctx": 16384, "max_tokens": 10240, "prompt_reserve_tokens": 4096}


def test_fit_max_tokens_caps_to_remaining_context():
    client = LLMClient.__new__(LLMClient)
    client.max_tokens = 10240
    client.log_stream = False
    client.cfg = dict(_FIT_CFG)
    fitted = client._fit_max_tokens(
        [
            {"role": "system", "content": "x" * 6000},
            {"role": "user", "content": "y" * 18000},
        ]
    )
    assert fitted is not None
    assert fitted < 10240
    assert fitted >= 256


def test_fit_max_tokens_uses_effective_ctx_like_loader():
    """A configured n_ctx below max_tokens+reserve is raised by the loader —
    the fitter must use the same effective window instead of raising."""
    client = LLMClient.__new__(LLMClient)
    client.max_tokens = 18432
    client.log_stream = False
    client.cfg = {"n_ctx": 16384, "max_tokens": 18432, "prompt_reserve_tokens": 8192}
    fitted = client._fit_max_tokens([{"role": "user", "content": "y" * 4000}])
    assert fitted == 18432  # effective n_ctx 26624 leaves full room


def test_fit_max_tokens_errors_when_prompt_alone_too_large():
    from content_machine.llm_client import PromptTooLargeError

    client = LLMClient.__new__(LLMClient)
    client.max_tokens = 10240
    client.log_stream = False
    client.cfg = dict(_FIT_CFG)
    with pytest.raises(PromptTooLargeError, match="context"):
        client._fit_max_tokens([{"role": "user", "content": "z" * 80_000}])


def test_complete_json_rejects_empty_response(monkeypatch):
    from content_machine.llm_client import ChatResult

    client = LLMClient.__new__(LLMClient)
    client.provider = "llama_cpp"
    client.model = "local"
    client.temperature = 0.0
    client.max_tokens = 128
    client.log_stream = False
    client.enable_thinking = True
    client.cfg = {"model_path": "/tmp/x.gguf", "n_ctx": 2048}
    monkeypatch.setattr(client, "require_configured_model", lambda: None)
    monkeypatch.setattr(
        client,
        "_chat",
        lambda messages, temperature=None: ChatResult(raw="", thinking="", answer=""),
    )
    monkeypatch.setattr("content_machine.llm_client.log_llm_call", lambda **kw: None)

    with pytest.raises(RuntimeError, match="empty response"):
        client.complete_json("sys", "user", retries=0)


def test_complete_json_parses_after_thinking_strip(monkeypatch):
    from content_machine.llm_client import ChatResult

    client = LLMClient.__new__(LLMClient)
    client.provider = "llama_cpp"
    client.model = "local"
    client.temperature = 0.0
    client.max_tokens = 128
    client.log_stream = False
    client.enable_thinking = True
    client.cfg = {"model_path": "/tmp/x.gguf", "n_ctx": 2048}
    monkeypatch.setattr(client, "require_configured_model", lambda: None)
    monkeypatch.setattr(
        client,
        "_chat",
        lambda messages, temperature=None: ChatResult(
            raw='<|channel>thought\nhmm\n<channel|>{"a": 1}',
            thinking="hmm",
            answer='{"a": 1}',
        ),
    )
    monkeypatch.setattr("content_machine.llm_client.log_llm_call", lambda **kw: None)
    monkeypatch.setattr(client, "_model_label", lambda: "x.gguf")

    assert client.complete_json("sys", "user", retries=0) == {"a": 1}


def test_parse_json_repairs_missing_brace_after_quoted_cue():
    from content_machine.llm_client import _parse_json
    from content_machine.scene_planner import _parse_cues

    # Gemma often emits: "cue_text": "say \"hi\"", {"cue_text": "next"
    raw = (
        '{"cues": [{"cue_text": "I am Chiedza."}, '
        '{"cue_text": "whispering, \\"It\'ll be alright.\\"", '
        '{"cue_text": "standing by the mound of soil"}]}'
    )
    parsed = _parse_json(raw)
    cues = _parse_cues(parsed)
    assert cues[0] == "I am Chiedza."
    assert "alright" in cues[1]
    assert cues[2] == "standing by the mound of soil"


def test_parse_json_fixes_backslash_before_real_newline():
    from content_machine.llm_client import _parse_json
    from content_machine.scene_planner import _extract_scene_detail

    # Invalid JSON: backslash + real newline inside the string (meant \n).
    raw = (
        '{"scene":{"characters":["Chiedza"],'
        '"positive_prompt":"1. Subject:\\nCharacter A: [chiedza], smiling.\\'
        '\nCharacter B: [baba], laughing.\\n2. Scene:\\nA courtyard."}}'
    )
    parsed = _parse_json(raw)
    detail = _extract_scene_detail(parsed)
    assert "Character A" in detail["positive_prompt"]
    assert "Character B" in detail["positive_prompt"]




def test_parse_json_preserves_mixed_string_object_arrays():
    """The `", {"` repair rule must not corrupt valid ["a", {...}] arrays —
    it now runs only as a last-resort candidate after safe repairs fail."""
    from content_machine.llm_client import _parse_json

    out = _parse_json('{"list": ["a", {"b": 1}],}')
    assert out == {"list": ["a", {"b": 1}]}
