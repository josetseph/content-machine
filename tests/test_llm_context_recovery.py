"""A dead llama.cpp context is reloaded, not retried into.

"llama_decode returned -3" is the batch failing to run at all — the context is
unusable, not the prompt bad. Retrying into the same context reproduces it
exactly, which is what the logs showed: three attempts, all failing at the same
token position, seconds apart.

It happened twice at plan-scenes, after TTS and Whisper had each loaded and
unloaded in the same process, and both times a fresh process planned the
identical prompt without complaint. Each occurrence cost a run.
"""

from __future__ import annotations

import pytest

from content_machine.llm_client import _is_context_corrupt


class TestRecognisingADeadContext:
    def test_a_decode_failure_is_a_dead_context(self):
        assert _is_context_corrupt(RuntimeError("llama_decode returned -3"))
        assert _is_context_corrupt(RuntimeError("llama_decode returned -1"))
        assert _is_context_corrupt(RuntimeError("failed to decode batch"))

    def test_an_ordinary_bad_answer_is_not(self):
        """Reloading a 7 GB model because the model wrote sloppy JSON would
        turn a one-second retry into a minute of loading."""
        assert not _is_context_corrupt(ValueError("Expecting value: line 1"))
        assert not _is_context_corrupt(RuntimeError("no JSON object found"))
        assert not _is_context_corrupt(RuntimeError("context window exceeded"))

    def test_matching_is_case_insensitive(self):
        assert _is_context_corrupt(RuntimeError("LLAMA_DECODE RETURNED -3"))


class TestTheRecoveryPath:
    def test_a_hard_unload_ignores_the_keep_warm_setting(self):
        """`unload_after_use` decides whether to keep a model warm between
        stages. A warm model is precisely what is broken here."""
        import inspect

        from content_machine.llm_client import LLMClient

        import ast

        # The docstring names the setting it ignores, so check the code: no
        # attribute read of `unload_after_use` anywhere in the body.
        tree = ast.parse(inspect.getsource(LLMClient._hard_unload).strip())
        reads = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}

        assert "unload_after_use" not in reads

    def test_the_retry_loop_reloads_before_trying_again(self):
        import inspect

        from content_machine.llm_client import LLMClient

        src = inspect.getsource(LLMClient.complete_json)
        assert "_is_context_corrupt(exc)" in src
        assert "_hard_unload()" in src
        # The reload has to happen before the retry, not after the loop.
        assert src.index("_hard_unload()") < src.index("LLM JSON parse failed")

    def test_a_prompt_that_cannot_fit_still_fails_immediately(self):
        """PromptTooLargeError is deterministic — reloading changes nothing."""
        import inspect

        from content_machine.llm_client import LLMClient

        src = inspect.getsource(LLMClient.complete_json)
        assert src.index("PromptTooLargeError") < src.index("_is_context_corrupt")
