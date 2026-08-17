from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from content_machine.caption_overlay import (
    MAX_OVERLAY_CUES,
    build_caption_overlay,
    resolve_caption_font,
)
from content_machine.captions import CaptionCue, CaptionSettings


def _settings(**over) -> CaptionSettings:
    base = dict(font_size=48, margin_v=80, play_res_y=1080)
    base.update(over)
    return CaptionSettings(**base)


def test_resolve_caption_font_finds_something():
    assert Path(resolve_caption_font()).is_file()


def test_explicit_font_must_exist():
    with pytest.raises(FileNotFoundError):
        resolve_caption_font("/nope/not-a-font.ttf")


def test_no_cues_yields_no_overlay(tmp_path: Path):
    assert build_caption_overlay(
        tmp_path, [], width=640, height=360, duration=5.0, settings=_settings()
    ) is None


def test_blank_cues_yield_no_overlay(tmp_path: Path):
    cues = [CaptionCue(start=0.0, end=1.0, text="   ")]
    assert build_caption_overlay(
        tmp_path, cues, width=640, height=360, duration=5.0, settings=_settings()
    ) is None


def test_overlay_chains_one_filter_per_cue_with_exact_timing(tmp_path: Path):
    cues = [
        CaptionCue(start=1.0, end=2.0, text="first line"),
        CaptionCue(start=3.0, end=4.5, text="second\\Nwrapped"),
    ]
    ov = build_caption_overlay(
        tmp_path, cues, width=640, height=360, duration=6.0, settings=_settings()
    )
    assert ov is not None and ov.cue_count == 2
    assert len(ov.pngs) == 2 and all(p.exists() for p in ov.pngs)
    # inputs 0/1 are video+audio, so cue PNGs start at 2
    assert "[0:v][2:v]overlay" in ov.filter_complex
    assert "[c0][3:v]overlay" in ov.filter_complex
    assert "between(t,1.000,2.000)" in ov.filter_complex
    assert "between(t,3.000,4.500)" in ov.filter_complex
    assert ov.out_label == "c1"
    assert ov.input_args() == ["-i", str(ov.pngs[0]), "-i", str(ov.pngs[1])]


def test_overlay_clamps_a_cue_running_past_the_video(tmp_path: Path):
    cues = [CaptionCue(start=1.0, end=99.0, text="overrun")]
    ov = build_caption_overlay(
        tmp_path, cues, width=320, height=180, duration=5.0, settings=_settings()
    )
    assert "between(t,1.000,5.000)" in ov.filter_complex


def test_overlay_drops_cues_starting_after_the_video_ends(tmp_path: Path):
    cues = [CaptionCue(start=90.0, end=95.0, text="way late")]
    assert build_caption_overlay(
        tmp_path, cues, width=320, height=180, duration=5.0, settings=_settings()
    ) is None


def test_too_many_cues_falls_back_rather_than_building_a_huge_graph(tmp_path: Path):
    cues = [
        CaptionCue(start=float(i), end=float(i) + 0.5, text=f"cue {i}")
        for i in range(MAX_OVERLAY_CUES + 1)
    ]
    assert build_caption_overlay(
        tmp_path, cues, width=320, height=180,
        duration=float(len(cues) + 1), settings=_settings(),
    ) is None


def test_rendered_cue_png_has_text_in_the_lower_band(tmp_path: Path):
    cues = [CaptionCue(start=0.0, end=1.0, text="LOW")]
    ov = build_caption_overlay(
        tmp_path, cues, width=320, height=180, duration=1.0,
        settings=_settings(font_size=40),
    )
    with Image.open(ov.pngs[0]) as img:
        px = img.convert("RGBA").load()
        ys = [y for y in range(180) for x in range(0, 320, 2) if px[x, y][3] > 200]
        xs = [x for y in range(180) for x in range(0, 320, 2) if px[x, y][3] > 200]
    assert ys, "cue PNG must contain drawn glyphs"
    assert min(ys) > 180 * 0.5, "captions belong in the lower half"
    # horizontally centred
    assert abs((min(xs) + max(xs)) / 2 - 160) < 30


def test_rest_of_the_cue_png_is_transparent(tmp_path: Path):
    """Anything opaque outside the text would tint the video underneath."""
    cues = [CaptionCue(start=0.0, end=1.0, text="X")]
    ov = build_caption_overlay(
        tmp_path, cues, width=320, height=180, duration=1.0,
        settings=_settings(font_size=30),
    )
    with Image.open(ov.pngs[0]) as img:
        px = img.convert("RGBA").load()
        opaque = sum(
            1 for y in range(180) for x in range(320) if px[x, y][3] > 0
        )
    assert 0 < opaque < 320 * 180 * 0.2, "only the glyphs should be opaque"


def test_find_ffmpeg_prefers_a_libass_build(tmp_path: Path):
    """A static build with libass wins over a PATH binary without it."""
    from content_machine import audio_utils

    static = "/opt/ffmpeg/bin/ffmpeg"
    with (
        patch.object(audio_utils, "_find_tool", return_value="/usr/bin/ffmpeg"),
        patch.object(audio_utils, "_STATIC_FFMPEG_CANDIDATES", (static,)),
        patch.object(Path, "is_file", lambda self: str(self) == static),
        patch.object(audio_utils, "_has_ass_filter", lambda b: b == static),
        patch("content_machine.config.load_config", return_value={}),
    ):
        assert audio_utils.find_ffmpeg() == static


def test_find_ffmpeg_keeps_path_binary_when_it_has_libass():
    from content_machine import audio_utils

    with (
        patch.object(audio_utils, "_find_tool", return_value="/usr/bin/ffmpeg"),
        patch.object(audio_utils, "_has_ass_filter", lambda b: True),
        patch("content_machine.config.load_config", return_value={}),
    ):
        assert audio_utils.find_ffmpeg() == "/usr/bin/ffmpeg"


def test_configured_ffmpeg_path_wins(tmp_path: Path):
    from content_machine import audio_utils

    custom = tmp_path / "ffmpeg"
    custom.write_text("#!/bin/sh\n")
    cfg = {"video": {"captions": {"ffmpeg_path": str(custom)}}}
    with patch("content_machine.config.load_config", return_value=cfg):
        assert audio_utils.find_ffmpeg() == str(custom)
