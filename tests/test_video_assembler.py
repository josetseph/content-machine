from pathlib import Path

from content_machine.video_assembler import (
    _caption_burn_vf,
    _ffmpeg_filter_path,
    _ffmpeg_has_filter,
)


def test_ffmpeg_filter_path_escapes_specials(tmp_path: Path):
    weird = tmp_path / "a,b[c].ass"
    weird.write_text("x")
    escaped = _ffmpeg_filter_path(weird)
    assert r"\," in escaped
    assert r"\[" in escaped
    assert r"\]" in escaped


def test_ffmpeg_filter_path_double_escapes_option_level_specials(tmp_path: Path):
    """Filter option values pass TWO parsers — `'` and `:` need double escaping
    (single-level escaping breaks O'Brien-style paths and C:\\ drives)."""
    quoted = tmp_path / "O'Brien story"
    quoted.mkdir()
    target = quoted / "captions.ass"
    target.write_text("x")
    escaped = _ffmpeg_filter_path(target)
    # Level 1 turns ' into \'; level 2 escapes both chars again: \\\'
    assert "\\\\\\'" in escaped

    colon = tmp_path / "part: two.ass"
    colon.write_text("x")
    escaped_colon = _ffmpeg_filter_path(colon)
    # ':' is option-level only → level-1 \: whose backslash is re-escaped: \\:
    assert "\\\\:" in escaped_colon


def test_caption_burn_vf_none_without_libass(monkeypatch):
    monkeypatch.setattr(
        "content_machine.video_assembler._ffmpeg_has_filter",
        lambda _name: False,
    )
    assert _caption_burn_vf(Path("/tmp/captions.ass")) is None


def test_caption_burn_vf_uses_filename_option(monkeypatch, tmp_path: Path):
    ass = tmp_path / "captions.ass"
    ass.write_text("x")

    def has(name: str) -> bool:
        return name == "ass"

    monkeypatch.setattr(
        "content_machine.video_assembler._ffmpeg_has_filter",
        has,
    )
    vf = _caption_burn_vf(ass)
    assert vf is not None
    assert vf.startswith("ass=filename=")
    assert "captions.ass" in vf


def test_ffmpeg_has_filter_smoke():
    # Whatever filters this environment has — call must not raise.
    assert isinstance(_ffmpeg_has_filter("scale"), bool)
