from __future__ import annotations

import gzip
import pytest

from content_machine.wattpad import (
    _html_to_text,
    fetch_wattpad_part_text,
    parse_wattpad_part_id,
    write_wattpad_script,
)


def test_parse_wattpad_part_id_from_url():
    assert (
        parse_wattpad_part_id(
            "https://www.wattpad.com/632967598-the-african-folktale-collection-of-tales-completed"
        )
        == 632967598
    )
    assert (
        parse_wattpad_part_id(
            "https://www.wattpad.com/632966567-the-african-folktale-collection-of-tales-completed/page/2"
        )
        == 632966567
    )
    assert parse_wattpad_part_id("632967598") == 632967598


def test_parse_wattpad_part_id_rejects_junk():
    with pytest.raises(ValueError, match="Not a Wattpad"):
        parse_wattpad_part_id("https://example.com/story")


def test_html_to_text_strips_tags_and_entities():
    raw = "<p>Hello&nbsp;<b>world</b></p><p>Next</p>"
    text = _html_to_text(raw)
    assert "Hello" in text
    assert "world" in text
    assert "Next" in text
    assert "<" not in text


def test_fetch_wattpad_part_text_paginates(monkeypatch):
    # _fetch_page_bytes already decompresses; return plain HTML bytes here.
    pages = {
        1: b"<p>First page.</p>",
        2: b"<p>Second page.</p>",
        3: b"",
    }

    def fake_fetch(part_id, page, *, timeout=30.0):
        assert part_id == 42
        return pages.get(page, b"")

    monkeypatch.setattr(
        "content_machine.wattpad._fetch_page_bytes", fake_fetch
    )
    part_id, text = fetch_wattpad_part_text("42")
    assert part_id == 42
    assert "First page." in text
    assert "Second page." in text


def test_fetch_page_bytes_decompresses_gzip(monkeypatch):
    payload = gzip.compress(b"<p>Gzipped.</p>")

    class FakeResp:
        headers = {"Content-Encoding": "gzip"}

        def read(self):
            return payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "content_machine.wattpad.urllib.request.urlopen",
        lambda *a, **k: FakeResp(),
    )
    from content_machine.wattpad import _fetch_page_bytes

    assert _fetch_page_bytes(1, 1) == b"<p>Gzipped.</p>"


def test_write_wattpad_script(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "content_machine.wattpad.fetch_wattpad_part_text",
        lambda url_or_id, **kwargs: (99, "Once upon a time.\n"),
    )
    dest = write_wattpad_script(
        tmp_path, "https://www.wattpad.com/99-demo", output_name="next_script.txt"
    )
    assert dest == tmp_path / "next_script.txt"
    assert dest.read_text(encoding="utf-8") == "Once upon a time.\n"
