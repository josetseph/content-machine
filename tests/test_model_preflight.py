"""Configured model paths are checked before a run does any work.

A models directory was reorganised mid-session and the run found out four
stages later, as a FileNotFoundError raised from inside llama.cpp — after ten
minutes of TTS. One stage further along and it would have been after the GPU
started billing.

Every one of these paths is knowable before anything is generated, so they are
all checked before anything is.
"""

from __future__ import annotations

import pytest

from content_machine.config import (
    LOCAL_MODEL_PATHS,
    check_model_paths,
    missing_model_paths,
)


def _cfg(tmp_path, **overrides):
    real = tmp_path / "model.gguf"
    real.write_bytes(b"x")
    cfg = {
        "llm": {"model_path": str(real)},
        "tts": {"model_path": str(real)},
        "transcribe": {"model_path": str(real)},
        "punctuate": {"model_path": str(real)},
        "dialogue": {"booknlp_model_path": str(real)},
    }
    for dotted, value in overrides.items():
        section, key = dotted.split(".")
        cfg[section][key] = value
    return cfg


def test_a_complete_config_passes(tmp_path):
    assert missing_model_paths(_cfg(tmp_path)) == []
    check_model_paths(_cfg(tmp_path))


def test_a_moved_model_is_named_along_with_what_needed_it(tmp_path):
    cfg = _cfg(tmp_path, **{"llm.model_path": "/gone/orb/gguf/gemma.gguf"})

    missing = missing_model_paths(cfg)
    assert len(missing) == 1
    key, stage, path = missing[0]
    assert key == "llm.model_path"
    assert "LLM" in stage, "knowing which stage breaks is half the fix"
    assert str(path) == "/gone/orb/gguf/gemma.gguf"


def test_the_error_lists_every_missing_path_not_just_the_first(tmp_path):
    """Fixing one path and re-running to find the next is the slow version."""
    cfg = _cfg(
        tmp_path,
        **{"llm.model_path": "/gone/a.gguf", "tts.model_path": "/gone/b"},
    )

    with pytest.raises(FileNotFoundError) as exc:
        check_model_paths(cfg)

    assert "/gone/a.gguf" in str(exc.value)
    assert "/gone/b" in str(exc.value)


def test_an_unset_path_is_not_a_missing_one(tmp_path):
    """Optional stages leave their key empty; that is a choice, not a fault."""
    cfg = _cfg(tmp_path, **{"punctuate.model_path": ""})

    assert missing_model_paths(cfg) == []


def test_a_section_the_config_does_not_have_is_not_a_failure(tmp_path):
    cfg = _cfg(tmp_path)
    del cfg["dialogue"]

    assert missing_model_paths(cfg) == []


def test_every_checked_key_says_which_stage_needs_it():
    for key, stage in LOCAL_MODEL_PATHS:
        assert stage.strip(), f"{key} has no stage named"


def test_the_pipeline_checks_before_it_starts():
    """After the first print is too late — by then a stage has begun."""
    import inspect

    from content_machine import pipeline

    src = inspect.getsource(pipeline.run_pipeline)
    check = src.index("check_model_paths()")
    first_stage = src.index("initialize_project(")
    assert check < first_stage
