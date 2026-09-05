"""The motion planner must be told how the shot was composed.

The scene planner is instructed to return only `characters` and
`positive_prompt`, so `location`, `action`, `camera`, `emotion` and `objects`
come back empty on every scene — verified across two complete runs, 11 and 13
scenes, all five empty in every one. The motion payload was built from exactly
those fields, so each clip was planned from narration and a cast list, never
seeing the staging an LLM call had just produced. A figure ends one shot caught
in a net and opens the next standing free, because nothing downstream was ever
told about the net.
"""

from __future__ import annotations

from content_machine.models import Scene
from content_machine.motion_planner import _staging

PROMPT = (
    "1. Subject: Character A: [the_stork], wings pinned, looking up. "
    "2. Scene: A planting field at midday. "
    "3. Composition: Low-angle shot, the Stork in the lower centre. "
    "4. Lighting: Harsh sun from the upper right, deep shadows. "
    "5. Style: Flat cel-shaded illustration, muted palette. "
    "6. Constraints: ONLY one character, accurate anatomy, no watermark, no text."
)


def _scene(**kw) -> Scene:
    base = dict(
        id=1, start=0.0, end=2.0, cue_text="c", narration="n",
        sentence_ids=[], characters=["The Stork"], positive_prompt=PROMPT,
    )
    base.update(kw)
    return Scene(**base)


def test_staging_keeps_who_where_and_how_it_is_framed():
    out = _staging(_scene())
    for kept in ("Subject", "Scene:", "Composition", "Lighting", "wings pinned"):
        assert kept in out, f"{kept!r} must reach the motion planner"


def test_staging_drops_style_and_constraints():
    """Style arrives separately; a still's constraints are not this stage's job."""
    out = _staging(_scene())
    for dropped in ("cel-shaded", "watermark", "accurate anatomy", "no text"):
        assert dropped not in out, f"{dropped!r} should not be in the motion payload"


def test_staging_is_empty_when_there_is_no_prompt():
    assert _staging(_scene(positive_prompt="")) == ""


def test_staging_survives_a_prompt_with_no_style_block():
    text = "1. Subject: a lone figure. 3. Composition: wide shot."
    assert _staging(_scene(positive_prompt=text)) == text


def test_the_payload_carries_staging_not_just_empty_fields():
    """The regression itself: the five structured fields are always empty."""
    import inspect

    from content_machine import motion_planner

    src = inspect.getsource(motion_planner._plan_one_beat)
    assert '"staging": _staging(scene)' in src, (
        "the motion payload must carry the scene's staging — the five "
        "structured scene fields it otherwise relies on are never populated"
    )


def test_the_scene_planner_now_populates_location():
    """It used to return only characters and positive_prompt, so location was
    empty on every scene and each shot re-invented its background. It is now
    bound to a story-bible place, which is what the location plate keys off."""
    from content_machine.scene_planner import _SCENE_DETAIL_SYSTEM_TEMPLATE as tpl

    assert "characters, location, positive_prompt" in tpl
    assert "story_bible.locations" in tpl
