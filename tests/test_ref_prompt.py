"""The reference-to-video shot document.

Same document as text-to-video with one substitution, and the substitution is
the whole pipeline: identity stops being prose and becomes a picture. A sheet
describes a character well enough to draw a plausible one each time; a plate is
the character and stays it for every clip.

The tests that matter most here are the numbering ones. ``<Picture 1>`` in the
prompt and ``ref_images.ref_image_0`` in the workflow are one fact expressed
twice, and if they drift the model binds the action to the wrong character with
no error raised anywhere — which is the failure this pipeline exists to remove.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from content_machine.models import FigureBlocking, MotionBeat
from content_machine.prompt_builder import build_ref_prompt

STYLE = {
    "medium": "2D hand-drawn cel animation, painted by hand and photographed on film",
    "style_prompt": "vibrant cel-shaded anime art, saturated pastel colour grade",
}
SHEETS = {
    "The Stork": "A tall, elegant bird with crisp stark white plumage and a peach beak.",
    "The Cranes": "A group of sturdy cinnamon-brown birds with dusty rose beaks.",
    "The Farmer": "A stout, broad-shouldered man in a faded olive tunic.",
}
PLATES = {
    "The Stork": Path("/p/characters/plates/the_stork.png"),
    "The Cranes": Path("/p/characters/plates/the_cranes.png"),
}


def _fig(handle: str, character: str, **kw) -> FigureBlocking:
    base = dict(handle=handle, character=character, position="screen-left", facing="screen-right")
    base.update(kw)
    return FigureBlocking(**base)


def _beat(**overrides) -> MotionBeat:
    base = dict(
        scene_id=1,
        start=0.0,
        end=3.04,
        seconds=3.04,
        frames=73,
        subject_motion="A turns his head toward B and blinks once.",
        camera="both figures fully in frame",
        shot="wide two-shot, eye level",
        hold="A and B stay in their positions throughout.",
        lighting="low sun from the upper right, long shadows across the soil",
        ambience="soft wind through the field throughout",
        effects="a light rustle of feathers",
        blocking=[
            _fig("A", "The Stork", gaze="on B"),
            _fig("B", "The Cranes", position="screen-right", facing="toward A"),
        ],
    )
    base.update(overrides)
    return MotionBeat(**base)


def _shot(plates=PLATES, **overrides):
    return build_ref_prompt(
        _beat(**overrides), style=STYLE, characters=SHEETS, plates=plates
    )


# --- the substitution ------------------------------------------------------


def test_a_plated_figure_is_named_by_picture():
    assert "A — The Stork: <Picture 1>" in _shot().prompt


def test_a_plated_figure_carries_no_prose():
    """Higgsfield's rule, and the inverse of what text-to-video does here: a
    description sitting beside a reference competes with it and degrades it."""
    prompt = _shot().prompt
    assert "crisp stark white plumage" not in prompt
    assert "dusty rose beaks" not in prompt


def test_an_unplated_figure_falls_back_to_its_sheet():
    """A partly-plated cast must still render rather than losing a character."""
    shot = _shot(
        blocking=[_fig("A", "The Stork"), _fig("B", "The Farmer", position="screen-right")],
        subject_motion="A turns his head toward B and blinks once.",
    )
    assert "A — The Stork: <Picture 1>" in shot.prompt
    assert "faded olive tunic" in shot.prompt


def test_an_unplated_cast_produces_no_pictures_at_all():
    shot = _shot(plates={})
    assert "<Picture" not in shot.prompt
    assert shot.plates == []


# --- numbering -------------------------------------------------------------


def test_picture_numbers_are_one_indexed_and_the_plate_list_is_zero_indexed():
    """The off-by-one that binds an action to the wrong character."""
    shot = _shot()
    assert "<Picture 1>" in shot.prompt
    assert shot.plates[0] == PLATES["The Stork"]
    assert "<Picture 2>" in shot.prompt
    assert shot.plates[1] == PLATES["The Cranes"]


def test_plate_order_follows_blocking_order_not_dictionary_order():
    shot = _shot(
        blocking=[
            _fig("A", "The Cranes"),
            _fig("B", "The Stork", position="screen-right"),
        ],
        subject_motion="A lifts its head toward B and settles again.",
    )
    assert "A — The Cranes: <Picture 1>" in shot.prompt
    assert shot.plates[0] == PLATES["The Cranes"]


def test_a_character_staged_twice_is_one_picture_not_two():
    """Two handles on one character must not send the same plate twice — the
    second slot would be spent on a duplicate instead of a second character."""
    shot = _shot(
        blocking=[
            _fig("A", "The Stork"),
            _fig("B", "The Stork", position="screen-right"),
        ],
        subject_motion="A turns toward B and blinks once slowly.",
    )
    assert shot.plates == [PLATES["The Stork"]]
    assert "A — The Stork: <Picture 1>" in shot.prompt
    assert "B — The Stork: <Picture 1>" in shot.prompt


def test_every_picture_referenced_in_the_prompt_has_a_plate():
    """The invariant, stated directly: no prompt may name a picture that the
    workflow will not be given."""
    import re

    shot = _shot()
    referenced = {int(n) for n in re.findall(r"<Picture (\d+)>", shot.prompt)}
    assert referenced == set(range(1, len(shot.plates) + 1))


# --- what survives from text-to-video --------------------------------------


def test_the_medium_still_leads():
    """A plate fixes the cast, not the world. Backgrounds, props and unplated
    figures still come back as 3D CGI unless the medium is named."""
    prompt = _shot().prompt
    assert prompt.startswith("STYLE\n")
    assert "2D hand-drawn cel animation" in prompt.splitlines()[1]


def test_a_style_with_no_medium_is_still_refused():
    with pytest.raises(RuntimeError, match="plan-style"):
        build_ref_prompt(
            _beat(), style={"style_prompt": "anime"}, characters=SHEETS, plates=PLATES
        )


def test_blocking_and_the_locks_are_unchanged():
    prompt = _shot().prompt
    for fragment in (
        "FIRST FRAME",
        "already contains every figure",
        "BLOCKING",
        "positioned screen-left",
        "Single continuous take",
        "Real weight and momentum",
        "natural blink",
    ):
        assert fragment in prompt, fragment


def test_the_reference_lock_appears_only_when_there_are_plates():
    assert "numbered reference image" in _shot().prompt
    assert "numbered reference image" not in _shot(plates={}).prompt


def test_the_action_block_states_the_clip_length():
    assert "ACTION 0:00–3.04" in _shot().prompt


def test_the_music_lock_survives():
    """MiniMax scores the scene against the bed we mix under it otherwise. We
    want its foley, not its score."""
    assert "no music." in _shot().prompt


def test_a_beat_with_no_blocking_still_produces_a_usable_document():
    shot = _shot(blocking=[])
    assert shot.plates == []
    assert "BLOCKING" not in shot.prompt
    assert shot.prompt.startswith("STYLE\n")


# --- audio -----------------------------------------------------------------


def test_the_document_forbids_generated_speech():
    """MiniMax generates speech unprompted — it is an audio-video model trained
    on people talking. Every clip's audio is extracted and laid under the
    finished video, so an invented voice arrives as a second person talking over
    the narration."""
    prompt = _shot().prompt
    assert "no speech" in prompt.lower()
    assert "Narration is recorded separately" in prompt


def test_the_speech_lock_does_not_reach_the_text_to_video_document():
    """LTX's audio is foley in practice, and changing its prompt invalidates
    every clip already rendered — hours of sampling, for a lock it does not
    need."""
    from content_machine.prompt_builder import build_shot_prompt

    doc = build_shot_prompt(_beat(), style=STYLE, characters=SHEETS)
    assert "no speech" not in doc.lower()
    assert doc.rstrip().endswith("no music.")


def test_the_audio_block_still_ends_the_document():
    assert _shot().prompt.rstrip().endswith("mixed over this.")
