"""The text-to-video shot document.

With no start frame the prompt owns the whole shot, so these check the two
things that were measured rather than assumed: the medium has to lead (a style
named as a genre and placed last was ignored, and the picture came back as 3D
CGI), and figures have to be bound to positions rather than to names.
"""

from __future__ import annotations

import pytest

from content_machine.models import FigureBlocking, MotionBeat
from content_machine.prompt_builder import build_shot_prompt, shot_negative, style_medium

STYLE = {
    "medium": "2D hand-drawn cel animation, painted by hand and photographed on film",
    "style_prompt": "vibrant cel-shaded anime art, saturated pastel colour grade",
}
SHEETS = {
    "The Stork": "A tall, elegant bird with crisp stark white plumage and a peach beak.",
    "The Cranes": "A group of sturdy cinnamon-brown birds with dusty rose beaks.",
}


def _beat(**overrides) -> MotionBeat:
    base = dict(
        scene_id=1,
        start=0.0,
        end=2.0,
        seconds=2.0,
        frames=49,
        subject_motion="A turns his head toward B and blinks once.",
        camera="both figures fully in frame",
        shot="wide two-shot, eye level",
        hold="A and B stay in their positions throughout.",
        lighting="low sun from the upper right, long shadows across the soil",
        ambience="soft wind through the field throughout",
        effects="a light rustle of feathers",
        blocking=[
            FigureBlocking(
                handle="A",
                character="The Stork",
                position="screen-left",
                facing="screen-right",
                gaze="on B",
                anchor="both feet on the soil between the rows",
            ),
            FigureBlocking(
                handle="B",
                character="The Cranes",
                position="screen-right",
                facing="toward A",
                gaze="raised toward A",
            ),
        ],
    )
    base.update(overrides)
    return MotionBeat(**base)


def _doc(**overrides) -> str:
    return build_shot_prompt(_beat(**overrides), style=STYLE, characters=SHEETS)


# --- the medium ------------------------------------------------------------


def test_the_medium_leads_the_document():
    """Measured: with the style last, LTX rendered 3D CGI and ignored it — and a
    65-word caption with the style in the middle was ignored too."""
    doc = _doc()
    assert doc.startswith("STYLE\n")
    assert "2D hand-drawn cel animation" in doc.splitlines()[1]


def test_a_style_with_no_medium_is_a_clear_error():
    """A genre name is not a medium, and without one the picture comes back 3D."""
    with pytest.raises(RuntimeError, match="plan-style"):
        style_medium({"style_prompt": "vibrant cel-shaded anime art"})


def test_the_medium_survives_a_style_prompt_that_lacks_punctuation():
    doc = build_shot_prompt(
        _beat(), style={**STYLE, "style_prompt": "flat colour"}, characters=SHEETS
    )
    assert doc.splitlines()[1].endswith(".")


# --- identity --------------------------------------------------------------


def test_character_sheets_are_carried_at_full_weight():
    """The inverse of Higgsfield's advice, on purpose: they tell you to keep prose
    off a referenced character. There is no reference here, so the sheet is the
    only thing holding identity."""
    doc = _doc()
    assert SHEETS["The Stork"] in doc
    assert SHEETS["The Cranes"] in doc


def test_only_the_characters_staged_in_this_shot_appear():
    doc = build_shot_prompt(
        _beat(blocking=[FigureBlocking(handle="A", character="The Stork", position="screen-left")]),
        style=STYLE,
        characters=SHEETS,
    )
    assert SHEETS["The Stork"] in doc
    assert SHEETS["The Cranes"] not in doc


def test_figures_are_bound_to_positions_not_names():
    doc = _doc()
    assert "A — The Stork: positioned screen-left in the midground" in doc
    assert "body facing screen-right" in doc
    assert "gaze on B" in doc


def test_a_plural_character_is_not_given_a_singular_verb():
    assert "The Cranes: positioned" in _doc()


# --- the locks -------------------------------------------------------------


def test_every_lock_is_present_without_the_model_being_asked_for_it():
    """The locks are boilerplate precisely so they cannot go missing."""
    doc = _doc()
    for fragment in (
        "FIRST FRAME",
        "already contains every figure",
        "Single continuous take",
        "Real weight and momentum",
        "natural blink",
    ):
        assert fragment in doc, fragment


def test_the_action_block_states_the_clip_length():
    assert "ACTION 0:00–2.00" in _doc()
    assert "ACTION 0:00–5.00" in _doc(seconds=5.0, frames=121)


def test_audio_always_ends_with_no_music():
    """Without it LTX scores the scene against the bed that is mixed under it."""
    assert _doc().rstrip().endswith("no music.")
    assert _doc(ambience="", effects="").rstrip().endswith("No music.")


def test_a_beat_with_no_blocking_still_produces_a_usable_document():
    """Image-to-video beats carry no blocking; the assembler must not crash on one."""
    doc = build_shot_prompt(_beat(blocking=[]), style=STYLE, characters=SHEETS)
    assert "BLOCKING" not in doc
    assert doc.startswith("STYLE\n")


# --- negative --------------------------------------------------------------


def test_the_negative_guards_against_a_second_copy_of_each_character():
    neg = shot_negative(_beat(), "3D render, ugly")
    assert "second stork" in neg
    assert "second cranes" in neg
    assert "duplicate character" in neg
    assert neg.startswith("3D render, ugly")
