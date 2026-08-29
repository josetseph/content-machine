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
def test_scene_instructions_name_only_the_profile_aspect(name):
    profiles.set_active_profile(name)
    profile = profiles.active_profile()
    text = _scene_detail_system()

    assert profile.aspect in text
    assert WRONG[name] not in text, (
        f"{name} scene instructions still name {WRONG[name]} — the model gets "
        "two contradictory framings in one prompt"
    )


@pytest.mark.parametrize("name", ["landscape", "shorts"])
def test_no_unbound_placeholders_reach_the_model(name):
    profiles.set_active_profile(name)
    for text in (_scene_detail_system(), for_profile(THUMBNAIL_PLANNING_RULES)):
        leaked = set(re.findall(r"__[A-Z_]+__", text))
        assert not leaked, f"unsubstituted placeholders sent to the LLM: {leaked}"


@pytest.mark.parametrize("name", ["landscape", "shorts"])
def test_worked_examples_follow_the_profile(name):
    """The examples are copied, so they must not demonstrate the wrong shape."""
    profiles.set_active_profile(name)
    aspect = profiles.active_profile().aspect
    text = _scene_detail_system()
    examples = re.findall(r"(?:Medium|Wide) \d+:\d+ [a-z-]+shot", text)
    assert examples, "worked examples disappeared from the rules"
    for example in examples:
        assert aspect in example, f"example {example!r} contradicts {aspect}"


@pytest.mark.parametrize("name", ["landscape", "shorts"])
def test_thumbnail_clause_quotes_the_render_size(name):
    """Not the upload size: the model renders at the former and is downscaled."""
    profiles.set_active_profile(name)
    from content_machine.config import load_config

    cfg = load_config().get("thumbnail") or {}
    expected = f"{cfg['width']}×{cfg['height']}"
    assert expected in for_profile(THUMBNAIL_PLANNING_RULES)


def test_orientation_word_matches_the_frame():
    profiles.set_active_profile("shorts")
    assert "vertical" in _scene_detail_system()
    profiles.set_active_profile("landscape")
    assert "horizontal" in _scene_detail_system()
