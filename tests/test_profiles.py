from __future__ import annotations

from pathlib import Path

import pytest

from content_machine import profiles
from content_machine.config import load_config, load_raw_config
from content_machine.profiles import (
    active_profile,
    bind_project_profile,
    format_listing,
    list_profiles,
    profile_from_config,
    project_profile_path,
    set_active_profile,
)


@pytest.fixture(autouse=True)
def _restore_active_profile():
    """Profile selection is process-level state; never leak it between tests."""
    before = profiles._active_name
    yield
    profiles._active_name = before


def test_every_shipped_profile_parses():
    rows = list_profiles()
    assert rows, "config should ship at least one video profile"
    for p in rows:
        assert p.width > 0 and p.height > 0
        assert p.still_width > 0 and p.still_height > 0
        assert p.label and p.aspect


def test_motion_resolution_divides_by_64_on_every_profile():
    """Pass 1 samples at half size and the upsampler doubles it, so an odd
    dimension silently renders a different size than the profile promises."""
    for p in list_profiles():
        assert p.motion_width % 64 == 0, p.name
        assert p.motion_height % 64 == 0, p.name


def test_motion_resolution_must_divide_by_64():
    cfg = {
        "video": {
            "profile": "bad",
            "profiles": {
                "bad": {"resolution": "1920x1080", "motion_resolution": "1280x720"}
            },
        }
    }
    with pytest.raises(RuntimeError, match="multiple of 64"):
        profile_from_config(cfg, "bad")


def test_unknown_profile_lists_the_alternatives():
    with pytest.raises(RuntimeError, match="landscape"):
        set_active_profile("widescreen-4k")


def test_overlay_rewrites_resolution_captions_and_thumbnail():
    set_active_profile("landscape")
    landscape = load_config()
    set_active_profile("shorts")
    shorts = load_config()

    assert landscape["video"]["resolution"] == "1920x1080"
    assert shorts["video"]["resolution"] == "1080x1920"
    # Captions are merged, not replaced — unset keys keep the shared defaults.
    assert shorts["video"]["captions"]["font_size"] != landscape["video"]["captions"]["font_size"]
    assert shorts["video"]["captions"]["max_cps"] == landscape["video"]["captions"]["max_cps"]
    assert shorts["thumbnail"]["width"] == 1080


def test_overlay_does_not_touch_the_raw_config():
    set_active_profile("shorts")
    load_config()
    raw = load_raw_config()
    assert raw["video"]["profile"] == "landscape", "raw config must stay as written"


def test_bind_writes_the_choice_into_the_project(tmp_path: Path):
    profile = bind_project_profile(tmp_path, "shorts")
    assert profile.name == "shorts"
    assert project_profile_path(tmp_path).read_text().strip() == "shorts"

    # A later command with no flag follows the project's stored choice.
    set_active_profile("landscape")
    assert bind_project_profile(tmp_path, None).name == "shorts"
    assert active_profile().name == "shorts"


def test_bind_without_a_project_falls_back_to_config_default(tmp_path: Path):
    assert bind_project_profile(None, None).name == "landscape"


def test_bind_does_not_pin_a_project_that_never_chose(tmp_path: Path):
    """Otherwise the first read-only command would pin the config default, and
    changing video.profile later would quietly do nothing."""
    assert bind_project_profile(tmp_path, None).name == "landscape"
    assert not project_profile_path(tmp_path).exists()


def test_vertical_profile_carries_framing_guidance():
    """A 16:9 composition cropped to 9:16 loses its subject, so a vertical run
    has to ask for a vertical composition rather than crop a horizontal one."""
    shorts = set_active_profile("shorts")
    assert shorts.vertical
    assert "9:16" in shorts.framing
    assert not set_active_profile("landscape").framing


def test_listing_marks_the_active_profile():
    set_active_profile("shorts")
    lines = [ln for ln in format_listing().splitlines() if " shorts " in ln]
    assert lines and lines[0].lstrip().startswith("*")


# --- per-profile artifact scoping -----------------------------------------


def test_stills_and_clips_are_kept_apart_by_profile(tmp_path: Path):
    """Every skip-if-exists check in the pipeline is by filename, so a shared
    path would make a 9:16 run silently reuse the 16:9 stills."""
    from content_machine.thumbnail_generator import thumbnail_render_path
    from content_machine.video_assembler import images_dir_for
    from content_machine.video_client import clip_path

    set_active_profile("landscape")
    land = (images_dir_for(tmp_path), clip_path(tmp_path, 3), thumbnail_render_path(tmp_path))
    set_active_profile("shorts")
    short = (images_dir_for(tmp_path), clip_path(tmp_path, 3), thumbnail_render_path(tmp_path))

    for a, b in zip(land, short):
        assert a != b, f"{a} collides across profiles"
    assert land[0].name == "landscape" and short[0].name == "shorts"


def test_profile_independent_artifacts_are_not_scoped(tmp_path: Path):
    """Audio, alignment and the plans do not depend on aspect — a second
    profile must reuse them rather than redo hours of work."""
    from content_machine.motion_planner import motion_plan_path
    from content_machine.music_mixer import soundtrack_path

    set_active_profile("landscape")
    before = (motion_plan_path(tmp_path), soundtrack_path(tmp_path))
    set_active_profile("shorts")
    assert (motion_plan_path(tmp_path), soundtrack_path(tmp_path)) == before


def test_a_flat_legacy_layout_migrates_into_the_profile_that_rendered_it(tmp_path: Path):
    from content_machine.video_assembler import images_dir_for

    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "scene_000.png").write_bytes(b"img")
    (tmp_path / "profile.txt").write_text("landscape\n")

    set_active_profile("landscape")
    scoped = images_dir_for(tmp_path)

    assert (scoped / "scene_000.png").read_bytes() == b"img"
    assert not (tmp_path / "images" / "scene_000.png").exists()


def test_another_profile_does_not_claim_legacy_files(tmp_path: Path):
    """Files rendered as 16:9 must not be adopted by a 9:16 run."""
    from content_machine.video_assembler import images_dir_for

    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "scene_000.png").write_bytes(b"img")
    (tmp_path / "profile.txt").write_text("landscape\n")

    set_active_profile("shorts")
    scoped = images_dir_for(tmp_path)

    assert not (scoped / "scene_000.png").exists()
    assert (tmp_path / "images" / "scene_000.png").exists()
