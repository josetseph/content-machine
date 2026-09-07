from __future__ import annotations

from pathlib import Path

import pytest

from content_machine import paths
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
        assert p.ref_width % 32 == 0 and p.ref_height % 32 == 0
        assert p.label and p.aspect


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
    # Landscape used to be "", on the assumption 16:9 needs no saying. The
    # model has no default: one clip came back square with hard black bars.
    assert "16:9" in set_active_profile("landscape").framing


def test_listing_marks_the_active_profile():
    set_active_profile("shorts")
    lines = [ln for ln in format_listing().splitlines() if " shorts " in ln]
    assert lines and lines[0].lstrip().startswith("*")


# --- per-profile artifact scoping -----------------------------------------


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


# --- what the layout keeps apart ------------------------------------------


def test_renders_are_kept_apart_by_profile(tmp_path):
    """A shorts run must not overwrite the landscape stills, clips, captions or
    soundtrack. The old layout scoped images and clips but not the rest, so it
    did exactly that."""
    for fn in (paths.images_dir, paths.clips_dir, paths.thumbnail,
               paths.soundtrack, paths.captions_ass, paths.segments_dir):
        assert fn(tmp_path, "landscape") != fn(tmp_path, "shorts")


def test_the_deliverables_are_named_by_profile(tmp_path):
    assert paths.video(tmp_path, "landscape").name == "landscape.mp4"
    assert paths.video(tmp_path, "shorts").name == "shorts.mp4"


def test_profile_independent_work_is_shared_not_duplicated(tmp_path):
    """Plates, narration, the plan and the score do not depend on frame shape,
    so scoping them would pay for each of them twice."""
    for fn in (paths.plates_dir, paths.music_dir, paths.plan_dir,
               paths.narration, paths.scenes):
        got = fn(tmp_path)
        assert "landscape" not in got.parts and "shorts" not in got.parts
