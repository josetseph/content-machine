"""Tests for console ProgressReporter (plain + ContextVar bind)."""

from __future__ import annotations

import io
from contextlib import redirect_stdout

from content_machine.progress import (
    PlainProgressReporter,
    bind_reporter,
    create_reporter,
    current_reporter,
    format_duration,
    format_eta,
    use_rich_progress,
)


def test_format_duration_and_eta():
    assert format_duration(12) == "12s"
    assert format_duration(125) == "2m 05s"
    assert format_duration(3725) == "1h 02m"
    assert format_eta(600, 0, 10) is None
    assert format_eta(600, 10, 10) is None
    assert format_eta(600, 2, 10) == "40m 00s"


def test_create_reporter_force_plain():
    r = create_reporter(force_plain=True)
    assert isinstance(r, PlainProgressReporter)


def test_plain_stage_and_task(capsys):
    r = PlainProgressReporter()
    with r.stage("demo"):
        with r.task("items", total=3):
            r.advance(1, description="one")
            r.update(completed=2, description="two")
            r.advance(1)
    out = capsys.readouterr().out
    assert "▶ demo" in out
    assert "✓ demo · done ·" in out
    assert "items" in out


def test_plain_indeterminate_and_log(capsys):
    r = PlainProgressReporter()
    with r.indeterminate("waiting"):
        r.log("hello")
    out = capsys.readouterr().out
    assert "waiting" in out
    assert "hello" in out
    assert "done" in out


def test_bind_reporter_contextvar():
    outer = current_reporter()
    with bind_reporter(create_reporter(force_plain=True)) as r:
        assert current_reporter() is r
        assert isinstance(r, PlainProgressReporter)
    # Fallback still available after unbind
    assert current_reporter() is not None
    assert current_reporter() is outer or isinstance(current_reporter(), PlainProgressReporter)


def test_update_without_task_logs_description(capsys):
    r = PlainProgressReporter()
    r.update(description="orphan detail")
    assert "orphan detail" in capsys.readouterr().out


def test_use_rich_progress_respects_ci(monkeypatch):
    monkeypatch.setenv("CI", "1")
    assert use_rich_progress() is False
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("CONTENT_MACHINE_PLAIN_PROGRESS", "1")
    assert use_rich_progress() is False


def test_nested_stage_task_no_raise():
    buf = io.StringIO()
    r = PlainProgressReporter()
    with redirect_stdout(buf):
        with r.stage("outer"):
            with r.task("inner", total=2):
                r.advance(1)
                r.advance(1)
    text = buf.getvalue()
    assert "▶ outer" in text
    assert "✓ outer" in text
