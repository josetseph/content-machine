"""A pod with a slow link is given back, not waited out.

Measured across four pods doing identical work: 577, 90, 90 and 10 MB/s. The
slow one had pulled 11 GB of 135 in nineteen minutes — 3.7 hours to finish, and
about $7.75 of billed time before a frame rendered, against $0.15 for the fast
one. The card was fine. The link was not, and waiting does not fix a link.
"""

from __future__ import annotations

import pytest

from content_machine import remote


class _Pod:
    id = "p"

    def ssh(self):
        return ("1.2.3.4", 22)


def _rate(megabytes: float, monkeypatch) -> float | None:
    class _Done:
        returncode = 0
        stdout = f"{megabytes:.0f}\n"
        stderr = ""

    monkeypatch.setattr(remote.subprocess, "run", lambda *a, **k: _Done())
    monkeypatch.setattr(remote, "_ssh_key", lambda: "/dev/null")
    return remote._download_rate(_Pod(), elapsed=100.0)


def test_a_fast_link_measures_fast(monkeypatch):
    assert _rate(57_700, monkeypatch) == pytest.approx(577.0)


def test_the_slow_pod_measures_slow(monkeypatch):
    """11 GB in 19 minutes, the one that would have cost $7.75 to provision."""
    assert _rate(1_000, monkeypatch) == pytest.approx(10.0)
    assert _rate(1_000, monkeypatch) < remote._SLOW_LINK_MB_S


def test_an_unreadable_pod_gives_no_rate_rather_than_a_wrong_one(monkeypatch):
    def _boom(*a, **k):
        raise OSError("ssh died")

    monkeypatch.setattr(remote.subprocess, "run", _boom)
    monkeypatch.setattr(remote, "_ssh_key", lambda: "/dev/null")
    assert remote._download_rate(_Pod(), elapsed=100.0) is None


def test_the_floor_sits_between_the_speeds_actually_seen():
    """Not a guess: 10 must fail and 90 must pass, or the rule is wrong."""
    assert 10.0 < remote._SLOW_LINK_MB_S < 90.0


def test_judgement_waits_for_a_stable_rate():
    """The first seconds are noise — a check at t=0 abandons every pod."""
    assert remote._SLOW_LINK_AFTER >= 120.0


def test_a_slow_pod_is_a_remote_error_so_teardown_still_runs():
    assert issubclass(remote.SlowPodError, remote.RemoteError)


def test_swapping_machines_is_bounded():
    """'Rent another' against a datacentre-wide problem is a spending loop."""
    import inspect

    src = inspect.getsource(remote.gpu_session)
    assert "_SLOW_LINK_TRIES" in src
    assert remote._SLOW_LINK_TRIES <= 4
