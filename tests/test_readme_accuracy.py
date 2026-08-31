"""The README must name things that exist.

It documented Z-Image and LTX for weeks after both were removed, output.mp4
after the deliverable moved to out/<profile>.mp4, and a #Shorts title suffix
after that moved to the description. A README that names things that are not
there is worse than one that is merely thin: it is read as instructions.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from content_machine import cli, paths, profiles

README = Path("README.md").read_text()
REMOTE_SUBCOMMANDS = {"up", "down", "status"}


def test_every_command_it_names_exists():
    real = set(cli.main.commands)
    used = set(re.findall(r"content-machine ([a-z][a-z-]+)", README))
    unknown = sorted(used - real - REMOTE_SUBCOMMANDS)
    assert not unknown, f"README names commands that do not exist: {unknown}"


def test_every_flag_it_shows_is_offered_by_that_command():
    positional = {"--url", "--out", "--index", "--scene"}
    bad = []
    for name, flag in re.findall(
        r"content-machine ([a-z][a-z-]+)[^\n`]*?(--[a-z-]+)", README
    ):
        cmd = cli.main.commands.get(name)
        if cmd is None or flag in positional:
            continue
        # secondary_opts holds the off half of a --x/--no-x pair.
        if not any(
            flag in p.opts or flag in getattr(p, "secondary_opts", [])
            for p in cmd.params
        ):
            bad.append(f"{name} {flag}")
    assert not bad, f"README shows flags that do not exist: {sorted(set(bad))}"


@pytest.mark.parametrize(
    "shown,fn",
    [
        ("plan/style.yaml", paths.style),
        ("plan/story/scenes.json", paths.scenes),
        ("plan/shots/motion.json", paths.motion_plan),
        ("plan/sound/music.json", paths.music_plan),
        ("audio/narration.mp3", paths.narration),
        ("out/landscape.mp4", paths.video),
    ],
)
def test_the_layout_matches_paths(shown, fn):
    """The tree is drawn as `story/  bible.json, scenes.json`, so check the
    directory and the filename appear — not the concatenated path, which the
    README never spells out and should not have to."""
    try:
        profiles.set_active_profile("landscape")
        assert str(fn(Path("/p"))) == f"/p/{shown}", "paths.py moved without the README"
        parent, name = shown.rsplit("/", 1)
        leaf = parent.rsplit("/", 1)[-1]
        assert name in README, f"README does not mention {name}"
        assert f"{leaf}/" in README, f"README does not show the {leaf}/ directory"
    finally:
        profiles.set_active_profile(None)


@pytest.mark.parametrize(
    "gone", ["Z-Image", "LTX", "image_manifests", "motion_plan.json", "audio.mp3"]
)
def test_removed_things_are_not_still_documented(gone):
    assert gone not in README, f"README still documents {gone}, which is gone"


def test_output_mp4_is_not_promised_anywhere():
    """The deliverable is out/<profile>.mp4; nothing writes output.mp4."""
    assert "output.mp4" not in README


def test_the_public_upload_warning_survives():
    """Upload publishes immediately. Losing this line loses the only warning."""
    assert "public" in README.lower()
    assert "no draft" in README.lower() or "draft or unlisted" in README.lower()
