from pathlib import Path

import pytest

from content_machine import config as config_mod
from content_machine.config import (
    find_repo_root,
    load_config,
    repo_root,
    resolve_path,
)


@pytest.fixture(autouse=True)
def _fresh_caches(monkeypatch):
    monkeypatch.setattr(config_mod, "_config_cache", None)
    monkeypatch.setattr(config_mod, "_repo_root_cache", False)


def test_find_repo_root_locates_checkout():
    root = find_repo_root()
    assert root is not None
    assert (root / "config" / "default.yaml").is_file()
    assert repo_root() == root


def test_load_config_prefers_checkout():
    cfg = load_config()
    assert cfg["llm"] and cfg["video"]


def test_load_config_falls_back_to_packaged_data(monkeypatch, tmp_path: Path):
    """Installed-package mode: no checkout anywhere → packaged data/default.yaml."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "default.yaml").write_text("llm:\n  provider: llama_cpp\n")
    monkeypatch.setattr(config_mod, "find_repo_root", lambda: None)
    monkeypatch.setattr(config_mod, "_packaged_data", lambda: data)
    cfg = load_config()
    assert cfg == {"llm": {"provider": "llama_cpp"}}


def test_load_config_clear_error_when_nothing_found(monkeypatch):
    monkeypatch.setattr(config_mod, "find_repo_root", lambda: None)
    monkeypatch.setattr(config_mod, "_packaged_data", lambda: None)
    with pytest.raises(RuntimeError, match="No config found"):
        load_config()


def test_resolve_path_absolute_passthrough(tmp_path: Path):
    assert resolve_path(tmp_path) == tmp_path


def test_resolve_path_prefers_checkout():
    assert resolve_path("config/default.yaml") == repo_root() / "config" / "default.yaml"


def test_resolve_path_packaged_fallback(monkeypatch, tmp_path: Path):
    data = tmp_path / "data"
    (data / "comfy-ui").mkdir(parents=True)
    (data / "comfy-ui" / "wf.json").write_text("{}")
    monkeypatch.setattr(config_mod, "find_repo_root", lambda: None)
    monkeypatch.setattr(config_mod, "_packaged_data", lambda: data)
    assert resolve_path("comfy-ui/wf.json") == data / "comfy-ui" / "wf.json"
    # Writable locations that aren't packaged resolve against the cwd.
    assert resolve_path("secrets/token.json") == Path.cwd() / "secrets" / "token.json"


def test_repo_root_raises_clear_error_when_missing(monkeypatch):
    monkeypatch.setattr(config_mod, "find_repo_root", lambda: None)
    with pytest.raises(RuntimeError, match="checkout not found"):
        config_mod.repo_root()
