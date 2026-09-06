"""A pod that outlived its run is billing, and you should be told.

Teardown works by calling RunPod's API, which needs the network — and the case
where teardown matters most is a network outage, which is exactly when the API
cannot be reached. One pod was left RUNNING that way while its process died.

The pod-side watchdog does bound the damage: twenty idle minutes and the
container stops itself. This is about knowing, not rescue. Twenty minutes of a
rented Blackwell is real money, and being told at the start of the next run
beats discovering it later.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from content_machine import remote


def _pod(pid: str, status: str = "RUNNING"):
    return SimpleNamespace(id=pid, status=status, gpu="RTX PRO 6000", name=pid)


def test_a_pod_this_process_did_not_rent_is_an_orphan(monkeypatch):
    monkeypatch.setattr(remote, "list_pods", lambda: [_pod("abc")])
    monkeypatch.setattr(remote, "active_pod", lambda: None)

    assert [p.id for p in remote.orphaned_pods()] == ["abc"]


def test_the_pod_this_run_is_using_is_not_an_orphan(monkeypatch):
    """Warning about your own rental every run would train you to ignore it."""
    mine = _pod("mine")
    monkeypatch.setattr(remote, "list_pods", lambda: [mine, _pod("other")])
    monkeypatch.setattr(remote, "active_pod", lambda: mine)

    assert [p.id for p in remote.orphaned_pods()] == ["other"]


def test_a_pod_that_is_not_running_is_not_billing(monkeypatch):
    monkeypatch.setattr(
        remote, "list_pods",
        lambda: [_pod("stopped", "EXITED"), _pod("live", "RUNNING")],
    )
    monkeypatch.setattr(remote, "active_pod", lambda: None)

    assert [p.id for p in remote.orphaned_pods()] == ["live"]


def test_being_offline_is_not_evidence_of_an_orphan(monkeypatch):
    """The check itself needs the network. Failing to read the account must
    not invent a warning, and must never break the run."""
    def boom():
        raise OSError("no route to host")

    monkeypatch.setattr(remote, "list_pods", boom)
    monkeypatch.setattr(remote, "active_pod", lambda: None)

    assert remote.orphaned_pods() == []


def test_the_warning_names_the_pod_and_how_to_release_it(monkeypatch):
    logged: list[str] = []
    monkeypatch.setattr(remote, "list_pods", lambda: [_pod("abc123")])
    monkeypatch.setattr(remote, "active_pod", lambda: None)
    monkeypatch.setattr(
        remote, "current_reporter",
        lambda: SimpleNamespace(log=logged.append),
    )

    assert remote.warn_about_orphans() == ["abc123"]
    text = "\n".join(logged)
    assert "abc123" in text
    assert "remote down --all" in text, "a warning you cannot act on is noise"


def test_no_orphans_means_no_noise(monkeypatch):
    logged: list[str] = []
    monkeypatch.setattr(remote, "list_pods", lambda: [])
    monkeypatch.setattr(remote, "active_pod", lambda: None)
    monkeypatch.setattr(
        remote, "current_reporter",
        lambda: SimpleNamespace(log=logged.append),
    )

    assert remote.warn_about_orphans() == []
    assert logged == []


def test_the_run_checks_before_it_rents(monkeypatch):
    import inspect

    from content_machine import pipeline

    src = inspect.getsource(pipeline.run_pipeline)

    assert "warn_about_orphans()" in src
    assert src.index("warn_about_orphans()") < src.index("initialize_project(")


def test_a_local_run_does_not_ask_runpod_anything(monkeypatch):
    """No account to check, and no reason to make a network call."""
    import inspect

    from content_machine import pipeline

    src = inspect.getsource(pipeline.run_pipeline)
    guard = src[: src.index("warn_about_orphans()")]

    assert "active_target().remote" in guard
