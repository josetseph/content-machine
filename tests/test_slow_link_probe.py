"""A rate the probe cannot measure is unknown, not zero.

The slow-link check exists because a pod's card can be fine while its link is
not: four pods doing identical work pulled at 577, 90, 90 and 10 MB/s, and the
slow one would have burned about $7.75 of billed time before a frame rendered.
Giving that pod back is right.

But the probe runs `du -sm` against a directory provisioning may not have
created yet. `du` prints nothing, the error is swallowed, and the old code read
that silence as a confident 0 MB/s — so three healthy Blackwells in a row were
rented, measured against a directory that did not exist, declared too slow, and
released. The run then gave up entirely.

A check with a high false-positive rate that aborts an expensive operation is
worse than no check.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from content_machine import remote


class FakePod:
    id = "pod-1"

    def ssh(self):
        return ("1.2.3.4", 22)


def _probe(monkeypatch, stdout: str):
    monkeypatch.setattr(remote, "_ssh_key", lambda: "/dev/null")
    monkeypatch.setattr(
        remote.subprocess, "run",
        lambda *a, **k: SimpleNamespace(stdout=stdout, stderr="", returncode=0),
    )
    return remote._download_rate(FakePod(), elapsed=600.0)


def test_a_missing_directory_reads_as_unknown(monkeypatch):
    """`du` on a path that is not there prints nothing."""
    assert _probe(monkeypatch, "") is None


def test_a_measured_zero_also_reads_as_unknown(monkeypatch):
    """Nothing landed yet is not the same as a slow link, and the overall
    provisioning timeout is what catches a pod that never downloads."""
    assert _probe(monkeypatch, "0\n") is None


def test_scaffolding_is_not_throughput(monkeypatch):
    """Provisioning installs ComfyUI's Python packages before it fetches any
    weights. On a pod whose pip runs at 4 MB/s that outlasts the five minutes
    before this check starts judging, leaving models/ holding ~1 MB.

    Dividing that by elapsed time measures how long pip took, and reading it
    as link speed condemned three healthy Blackwells in a row."""
    assert _probe(monkeypatch, "1\n") is None
    assert _probe(monkeypatch, "500\n") is None, "half a GB is still setup"


def test_a_download_genuinely_under_way_is_measured(monkeypatch):
    """Past the gate, the number means what it says."""
    rate = _probe(monkeypatch, "3000\n")

    assert rate == pytest.approx(5.0), "3 GB over 600 s"
    assert rate < remote._SLOW_LINK_MB_S, "and that is genuinely too slow"


def test_a_real_rate_is_returned(monkeypatch):
    rate = _probe(monkeypatch, "60000\n")

    assert rate == pytest.approx(100.0), "60 GB over 600 s is 100 MB/s"


def test_a_genuinely_slow_link_is_still_caught(monkeypatch):
    """The check must keep doing the job it was added for: four pods doing
    identical work pulled at 577, 90, 90 and 10 MB/s."""
    rate = _probe(monkeypatch, "6000\n")

    assert rate == pytest.approx(10.0)
    assert rate < remote._SLOW_LINK_MB_S


def test_unreadable_output_is_unknown(monkeypatch):
    assert _probe(monkeypatch, "not a number\n") is None


def test_a_pod_with_no_ssh_yet_is_unknown(monkeypatch):
    class Unreachable:
        id = "pod-2"

        def ssh(self):
            return None

    assert remote._download_rate(Unreachable(), elapsed=600.0) is None


def test_only_a_known_rate_can_condemn_a_pod():
    """The guard reads `rate is not None and rate < threshold`, so an unknown
    rate can never abort a rental."""
    import inspect

    src = inspect.getsource(remote.wait_comfy)

    assert "rate is not None" in src and "rate < floor" in src


def test_a_crawling_link_does_not_report_as_a_flat_zero():
    """"%.0f" printed 0.33 MB/s as "0 MB/s" — the same text the probe produced
    when it could not measure at all. That ambiguity sent one investigation
    after a measurement bug while the link really was crawling."""
    import inspect

    src = inspect.getsource(remote.wait_comfy)

    assert 'f"{rate:.2f}" if rate < 1' in src, (
        "sub-1 MB/s rates need decimals to be distinguishable from zero"
    )
    assert "floor:.0f} MB/s floor" in src, (
        "the message should say what it is being measured against"
    )


class TestTheFloorIsRealAdvice:
    """The give-up message has always ended "…or raise runpod.min_link_mb_s".

    Nothing read that setting. The only mention of it in the codebase was the
    sentence telling people to change it — so the one lever offered to someone
    whose every candidate pod is being rejected did nothing at all.
    """

    def test_the_setting_the_error_names_is_read(self, monkeypatch):
        monkeypatch.setattr(remote, "runpod_cfg", lambda: {"min_link_mb_s": 8})

        assert remote.slow_link_floor() == 8.0

    def test_it_falls_back_to_the_measured_default(self, monkeypatch):
        monkeypatch.setattr(remote, "runpod_cfg", lambda: {})

        assert remote.slow_link_floor() == remote._SLOW_LINK_MB_S

    def test_a_nonsense_value_does_not_break_a_rental(self, monkeypatch):
        monkeypatch.setattr(remote, "runpod_cfg", lambda: {"min_link_mb_s": "fast"})

        assert remote.slow_link_floor() == remote._SLOW_LINK_MB_S

    def test_the_config_ships_the_key_the_message_names(self):
        from content_machine.config import load_config

        assert "min_link_mb_s" in (load_config().get("runpod") or {})

    def test_the_judgement_uses_the_configured_floor(self):
        import inspect

        src = inspect.getsource(remote.wait_comfy)

        assert "floor = slow_link_floor()" in src
        assert "rate < floor" in src
