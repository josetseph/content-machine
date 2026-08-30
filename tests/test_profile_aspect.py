"""Instruction text must name the aspect the profile actually renders.

The first shorts run planned every scene with "Medium wide 16:9 shot" in its
Composition line, because the rules and their worked examples asserted 16:9
outright. The profile's own 9:16 framing clause was then appended to the same
prompt, so the model was handed both and split the difference.
"""

from __future__ import annotations

import re

import pytest

from content_machine import profiles
from content_machine.llm_instructions import THUMBNAIL_PLANNING_RULES, for_profile
from content_machine.scene_planner import _scene_detail_system

WRONG = {"landscape": "9:16", "shorts": "16:9"}


@pytest.fixture(autouse=True)
def _restore():
    yield
    profiles.set_active_profile(None)


@pytest.mark.parametrize("name", ["landscape", "shorts"])
def test_the_scene_text_never_contradicts_the_profile(name):
    """It used to assert 16:9 outright while the profile appended 9:16. The fix
    is not to state the other ratio — it is to state none, and let the framing
    clause be the single answer."""
    profiles.set_active_profile(name)
    text = _scene_detail_system()
    assert WRONG[name] not in text
    assert profiles.active_profile().aspect not in text, (
        "naming even the RIGHT ratio here re-breaks switching profiles without "
        "a new planning pass"
    )


@pytest.mark.parametrize("name", ["landscape", "shorts"])
def test_no_unbound_placeholders_reach_the_model(name):
    profiles.set_active_profile(name)
    for text in (_scene_detail_system(), for_profile(THUMBNAIL_PLANNING_RULES)):
        leaked = set(re.findall(r"__[A-Z_]+__", text))
        assert not leaked, f"unsubstituted placeholders sent to the LLM: {leaked}"


@pytest.mark.parametrize("name", ["landscape", "shorts"])
def test_the_worked_examples_demonstrate_no_shape(name):
    """The examples are copied verbatim, so a ratio in one is a ratio in every
    scene the model writes."""
    profiles.set_active_profile(name)
    text = _scene_detail_system()
    examples = re.findall(r"(?:Medium|Wide)[^\\]{0,60}shot", text)
    assert examples, "worked examples disappeared from the rules"
    for example in examples:
        assert not re.search(r"\d+:\d+", example), f"{example!r} names a shape"


@pytest.mark.parametrize("name", ["landscape", "shorts"])
def test_thumbnail_clause_quotes_the_render_size(name):
    """Not the upload size: the model renders at the former and is downscaled."""
    profiles.set_active_profile(name)
    from content_machine.config import load_config

    cfg = load_config().get("thumbnail") or {}
    expected = f"{cfg['width']}×{cfg['height']}"
    assert expected in for_profile(THUMBNAIL_PLANNING_RULES)


def test_the_thumbnail_still_names_its_shape():
    """A thumbnail is one fixed frame, not a plan rendered at two shapes, so it
    keeps the orientation and size it is actually rendered at."""
    profiles.set_active_profile("shorts")
    thumb = for_profile(THUMBNAIL_PLANNING_RULES)
    assert "vertical" in thumb and "9:16" in thumb
    profiles.set_active_profile("landscape")
    thumb = for_profile(THUMBNAIL_PLANNING_RULES)
    assert "horizontal" in thumb and "16:9" in thumb


def test_the_thumbnail_plan_is_per_profile(tmp_path):
    """A scene plan is one description rendered at whatever shape is asked for.
    A thumbnail is not: its composition and the corner its lettering sits in are
    chosen for one frame. The shorts plan says "vertical 9:16" in its own text,
    so rendering it at 1920x1080 composes for a frame that is not there."""
    from content_machine import paths

    profiles.set_active_profile("shorts")
    vertical = paths.thumbnail_plan(tmp_path)
    profiles.set_active_profile("landscape")
    horizontal = paths.thumbnail_plan(tmp_path)
    assert vertical != horizontal, "one plan cannot serve both shapes"
    assert "shorts" in vertical.name and "landscape" in horizontal.name
    assert vertical.parent == horizontal.parent == paths.publish_dir(tmp_path)
