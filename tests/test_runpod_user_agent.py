"""Every RunPod request carries a real User-Agent.

Cloudflare sits in front of RunPod's API and blocks urllib's default signature
outright: "Python-urllib/3.14" returns 403 with code 1010 — Cloudflare's
"browser signature banned" — on every route, while the same key with any other
User-Agent returns 200.

    GET /pods  -A "Python-urllib/3.14"  -> 403
    GET /pods  -A "content-machine/1.0" -> 200
    GET /pods  (curl default)           -> 200

It began mid-session, under a client that had been renting pods all day, and it
presents as an auth failure or a rate limit when it is neither. Two runs died
at pod creation before the cause was found.
"""

from __future__ import annotations

import json
import urllib.request

import pytest

from content_machine import remote


def test_a_user_agent_is_set(monkeypatch):
    seen = {}

    class FakeResponse:
        def read(self):
            return b"[]"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        return FakeResponse()

    monkeypatch.setattr(remote, "api_key", lambda: "k")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    remote._api("GET", "/pods")

    assert "user-agent" in seen["headers"]


def test_it_is_not_urllib_s_default(monkeypatch):
    """The whole point: urllib's own signature is the blocked one."""
    assert "urllib" not in remote.USER_AGENT.lower()
    assert "python" not in remote.USER_AGENT.lower()
    assert remote.USER_AGENT.strip()


def test_the_agent_identifies_this_client(monkeypatch):
    """A UA that says nothing is how the next person spends an hour on it."""
    assert "content-machine" in remote.USER_AGENT


def test_the_auth_and_content_headers_survived(monkeypatch):
    seen = {}

    class FakeResponse:
        def read(self):
            return b"{}"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        return FakeResponse()

    monkeypatch.setattr(remote, "api_key", lambda: "secret")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    remote._api("POST", "/pods", {"name": "x"})

    assert seen["headers"]["authorization"] == "Bearer secret"
    assert seen["headers"]["content-type"] == "application/json"
