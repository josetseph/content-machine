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


def _shot(plates=PLATES, voice=None, **overrides):
    return build_ref_prompt(
        _beat(**overrides), style=STYLE, characters=SHEETS, plates=plates, voice=voice
    )


# --- references have stated roles ------------------------------------------


def test_a_reference_says_what_it_defines():
    """MiniMax's first rule is that every reference gets an explicit role. The
    old document named pictures without saying what they were for."""
    prompt = _shot().prompt
    assert "<Picture 1> defines The Stork (S1)" in prompt
    assert "Preserve that build, marking, colouring and wardrobe exactly" in prompt


def test_identity_is_reinforced_by_anchors_not_by_the_whole_sheet():
    """The guide asks for "a few recognizable details" repeated per shot. The
    full sheet beside a reference competes with it; nothing at all lets the
    cast drift."""
    from content_machine.prompt_builder import identity_anchor

    long_sheet = (
        "A tall elegant bird with crisp white plumage. It has spindly legs and a "
        "long neck and a habit of standing very still for long periods of time. "
        "A single distinct identity anchor is a heart-shaped lavender patch at "
        "the throat. It prefers wet ground."
    )
    anchor = identity_anchor(long_sheet)
    assert "crisp white plumage" in anchor
    assert "heart-shaped lavender patch" in anchor
    assert "prefers wet ground" not in anchor, "an anchor is not the whole sheet"
    assert len(anchor) < len(long_sheet)


def test_figures_get_speaker_ids():
    prompt = _shot().prompt
    assert "(S1)" in prompt and "(S2)" in prompt


def test_a_character_staged_twice_is_one_picture_not_two():
    shot = _shot(
        blocking=[_fig("A", "The Stork"), _fig("B", "The Stork", position="screen-right")],
        subject_motion="A turns toward B and blinks once slowly.",
    )
    assert shot.plates == [PLATES["The Stork"]]


def test_plate_order_follows_blocking_order():
    shot = _shot(
        blocking=[_fig("A", "The Cranes"), _fig("B", "The Stork", position="screen-right")],
        subject_motion="A lifts its head toward B and settles again.",
    )
    assert shot.plates[0] == PLATES["The Cranes"]
    assert "<Picture 1> defines The Cranes" in shot.prompt


def test_an_unplated_figure_still_gets_named_with_its_anchor():
    shot = _shot(
        blocking=[_fig("A", "The Stork"), _fig("B", "The Farmer", position="screen-right")],
        subject_motion="A turns his head toward B and blinks once.",
    )
    assert "<Picture 1> defines The Stork" in shot.prompt
    assert "The Farmer (S2): A stout" in shot.prompt


# --- the shot reads in playback order ---------------------------------------


def test_the_medium_still_leads_the_description():
    """A plate fixes the cast, not the world."""
    body = _shot().prompt.split("DESCRIPTION\n", 1)[1]
    assert body.startswith("2D hand-drawn cel animation")


def test_state_carried_from_the_previous_shot_is_stated():
    """Every shot is generated independently, so anything not restated is
    re-invented — a bird tangled in a net stands free in the next shot."""
    shot = _shot(continuity="the cranes are tangled in the net, wings pinned")
    assert "Already true as this shot opens: the cranes are tangled in the net" in shot.prompt


def test_a_beat_with_no_carried_state_says_nothing_about_it():
    assert "Already true as this shot opens" not in _shot().prompt


def test_the_action_is_timed_and_bound_to_speaker_ids():
    prompt = _shot().prompt
    assert "Then, over 3.04 seconds:" in prompt
    assert "A (S1) turns his head toward B (S2)" in prompt


def test_the_locks_survive():
    prompt = _shot().prompt
    for fragment in (
        "first frame already contains every figure",
        "Single continuous take",
        "Real weight and momentum",
        "natural blink",
    ):
        assert fragment in prompt, fragment


# --- dialogue ---------------------------------------------------------------


def _cue(handle="A", speaker="The Stork", line="Please spare me."):
    from content_machine.lipsync import VoiceCue

    return VoiceCue(handle=handle, speaker=speaker, track=Path("/v/a.wav"), line=line)


def test_dialogue_is_written_out_not_only_supplied_as_audio():
    """The documented failure is the model reading reference audio from 0 s
    regardless of where the silence says the line starts. The text is what
    actually drives the mouth, so it has to be in the prompt."""
    shot = _shot(voice=[_cue()])
    assert "<d>[English] Please spare me.</d>" in shot.prompt
    assert "A (S1) speaks with natural lip movement" in shot.prompt
    assert shot.audios == [Path("/v/a.wav")]


def test_dialogue_is_told_to_begin_at_the_start_of_the_shot():
    """Padding the track with leading silence does not move the mouth — the
    model starts at 0 s anyway — so the shot is cut to the line instead."""
    assert "beginning at the very start of the shot" in _shot(voice=[_cue()]).prompt


def test_a_speaking_shot_still_forbids_every_other_voice():
    assert "No other figure speaks" in _shot(voice=[_cue()]).prompt


def test_a_silent_shot_keeps_the_blanket_speech_ban():
    shot = _shot()
    assert shot.audios == []
    assert "no speech" in shot.prompt.lower()
    assert "<d>" not in shot.prompt


# --- sound ------------------------------------------------------------------


def test_ambience_and_score_are_separate_sections():
    """MiniMax separates diegetic sound from score. Asking for music here gets a
    second, unrelated piece fighting the one we mix under the video."""
    prompt = _shot().prompt
    assert "SOUNDSCAPE\nsoft wind through the field" in prompt
    assert prompt.rstrip().endswith("MUSIC\nN/A")


def test_a_beat_with_no_blocking_still_produces_a_usable_document():
    shot = _shot(blocking=[])
    assert shot.plates == []
    assert "SUBJECTS" not in shot.prompt
    assert shot.prompt.startswith("DESCRIPTION\n")


def test_a_style_with_no_medium_is_still_refused():
    with pytest.raises(RuntimeError, match="plan-style"):
        build_ref_prompt(
            _beat(), style={"style_prompt": "anime"}, characters=SHEETS, plates=PLATES
        )
