from pathlib import Path

from content_machine import paths
from content_machine.thumbnail_generator import thumbnail_render_path
from content_machine.video_assembler import (
    _caption_burn_vf,
    _ffmpeg_filter_path,
    _ffmpeg_has_filter,
)


def test_ffmpeg_filter_path_escapes_specials(tmp_path: Path):
    paths.ensure_project(tmp_path)
    weird = tmp_path / "a,b[c].ass"
    weird.write_text("x")
    escaped = _ffmpeg_filter_path(weird)
    assert r"\," in escaped
    assert r"\[" in escaped
    assert r"\]" in escaped


def test_ffmpeg_filter_path_double_escapes_option_level_specials(tmp_path: Path):
    paths.ensure_project(tmp_path)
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
    paths.ensure_project(tmp_path)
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


def test_end_card_is_absent_without_a_scored_soundtrack(tmp_path):
    paths.ensure_project(tmp_path)
    """Projects with no music assemble exactly as before."""
    from content_machine.video_assembler import _end_card_for

    narration = paths.narration(tmp_path)
    narration.write_bytes(b"x")
    assert _end_card_for(tmp_path, narration) == (None, 0.0)


def test_end_card_falls_back_when_the_plate_is_missing(tmp_path):
    paths.ensure_project(tmp_path)
    from content_machine.models import MusicCue, MusicPlan
    from content_machine.music_mixer import soundtrack_path
    from content_machine.video_assembler import _end_card_for

    (paths.music_plan(tmp_path)).write_text(
        MusicPlan(
            cues=[MusicCue(index=0, start=0, end=60, caption="x")],
            outro=MusicCue(index=1, start=60, end=72, caption="x"),
        ).model_dump_json()
    )
    card, seconds = _end_card_for(tmp_path, soundtrack_path(tmp_path))
    assert (card, seconds) == (None, 0.0), "no thumbnail_raw.png → hold the last scene"


def test_end_card_uses_the_thumbnail_plate_and_outro_length(tmp_path, monkeypatch):
    """Composite mode only, which is where the premise holds: the plate is the
    art without the caption. Baked mode letters the hook into the plate itself
    and is refused — see tests/test_end_card.py."""
    import content_machine.thumbnail_generator as tg

    monkeypatch.setattr(tg, "renders_text_in_image", lambda: False)
    paths.ensure_project(tmp_path)
    from content_machine.models import MusicCue, MusicPlan
    from content_machine.music_mixer import soundtrack_path
    from content_machine.video_assembler import _end_card_for

    (paths.music_plan(tmp_path)).write_text(
        MusicPlan(
            cues=[MusicCue(index=0, start=0, end=60, caption="x")],
            outro=MusicCue(index=1, start=60, end=72, caption="x"),
        ).model_dump_json()
    )
    plate = thumbnail_render_path(tmp_path)
    plate.parent.mkdir(parents=True, exist_ok=True)
    plate.write_bytes(b"png")

    card, seconds = _end_card_for(tmp_path, soundtrack_path(tmp_path))
    assert card == plate
    assert seconds == 12.0
