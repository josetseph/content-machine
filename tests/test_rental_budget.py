"""A rental that runs out of time stops between clips, not mid-clip.

The pod-side watchdog already bounds the worst case, but it kills the container
wherever it happens to be. These cover the client-side stop that gets in first,
and the loop that turns one long render into several rentals.
"""
from __future__ import annotations

import pytest

from content_machine import pipeline, remote


@pytest.fixture
def clock(monkeypatch):
    """Drive the rental clock by hand instead of waiting eleven hours."""
    now = [1000.0]
    monkeypatch.setattr(remote.time, "time", lambda: now[0])
    monkeypatch.setattr(remote, "_RENTAL_STARTED", now[0])
    return now


def test_nothing_rented_has_no_budget(monkeypatch):
    monkeypatch.setattr(remote, "_RENTAL_STARTED", None)
    assert remote.rental_elapsed() is None
    remote.check_budget()  # local runs are free; this must never raise


def test_budget_is_under_the_pod_side_ceiling():
    cfg = remote.runpod_cfg()
    assert remote.session_seconds() < float(cfg["max_hours"]) * 3600.0


def test_inside_the_budget_is_silent(clock, monkeypatch):
    monkeypatch.setattr(remote, "session_seconds", lambda: 3600.0)
    clock[0] += 3599.0
    remote.check_budget()


def test_past_the_budget_raises(clock, monkeypatch):
    monkeypatch.setattr(remote, "session_seconds", lambda: 3600.0)
    clock[0] += 3601.0
    with pytest.raises(remote.BudgetExceeded):
        remote.check_budget()


def test_zero_disables_it(clock, monkeypatch):
    monkeypatch.setattr(remote, "session_seconds", lambda: 0.0)
    clock[0] += 10**6
    remote.check_budget()


def _stub_session(monkeypatch, attempts: list[int], budgeted: int):
    """generate_ref_clips that runs out of rental for its first N calls."""
    from contextlib import contextmanager

    @contextmanager
    def fake_session(keep: bool = False):
        yield None

    def fake_clips(project_dir, plan=None, force=False, preview=False):
        attempts.append(1)
        if len(attempts) <= budgeted:
            raise remote.BudgetExceeded("out of time")
        return ["clip.mp4"]

    monkeypatch.setattr(remote, "gpu_session", fake_session)
    monkeypatch.setattr(remote, "active_pod", lambda: None)
    monkeypatch.setattr(
        "content_machine.video_client.generate_ref_clips", fake_clips
    )


def test_a_second_rental_finishes_what_the_first_could_not(monkeypatch, tmp_path):
    attempts: list[int] = []
    _stub_session(monkeypatch, attempts, budgeted=1)
    assert pipeline.render_clips(tmp_path, sessions=2) == ["clip.mp4"]
    assert len(attempts) == 2


def test_running_out_of_rentals_still_raises(monkeypatch, tmp_path):
    attempts: list[int] = []
    _stub_session(monkeypatch, attempts, budgeted=5)
    with pytest.raises(remote.BudgetExceeded):
        pipeline.render_clips(tmp_path, sessions=2)
    assert len(attempts) == 2


def test_a_borrowed_pod_is_not_re_rented(monkeypatch, tmp_path):
    """Inside a pipeline run the session belongs to the caller, not to us."""
    attempts: list[int] = []
    _stub_session(monkeypatch, attempts, budgeted=5)
    monkeypatch.setattr(remote, "active_pod", lambda: object())
    with pytest.raises(remote.BudgetExceeded):
        pipeline.render_clips(tmp_path, sessions=9)
    assert len(attempts) == 1
