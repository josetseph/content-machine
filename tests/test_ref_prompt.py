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
    assert "<Picture 1> is The Stork (S1)" in prompt
    assert "the only source for their face, body, proportions, markings" in prompt


def test_the_plate_is_the_authority_on_clothing_and_stance_too():
    """It used to claim only face, body, proportions and markings, and the two
    things left off the list are exactly the two that drifted: a fox wore a
    vest in half his shots, and walked on two legs in some and four in others.
    The plate settles both; it just never said so."""
    prompt = _shot().prompt

    assert "clothing and stance" in prompt
    assert "Match it exactly." in prompt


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
    assert "<Picture 1> is The Cranes" in shot.prompt


def test_an_unplated_figure_still_gets_named_with_its_anchor():
    shot = _shot(
        blocking=[_fig("A", "The Stork"), _fig("B", "The Farmer", position="screen-right")],
        subject_motion="A turns his head toward B and blinks once.",
    )
    assert "<Picture 1> is The Stork" in shot.prompt
    assert "The Farmer (S2): A stout" in shot.prompt


# --- the shot reads in playback order ---------------------------------------


def test_the_medium_still_leads_the_description():
    """A plate fixes the cast, not the world."""
    body = _shot().prompt.split("STYLE\n", 1)[1]
    assert body.startswith("2D hand-drawn cel animation")


def test_state_carried_from_the_previous_shot_is_stated():
    """Every shot is generated independently, so anything not restated is
    re-invented — a bird tangled in a net stands free in the next shot."""
    shot = _shot(continuity="the cranes are tangled in the net, wings pinned")
    assert "ALREADY TRUE AS THIS SHOT OPENS" in shot.prompt


def test_a_beat_with_no_carried_state_says_nothing_about_it():
    assert "Already true as this shot opens" not in _shot().prompt


def test_the_action_is_timed_and_bound_to_speaker_ids():
    prompt = _shot().prompt
    assert "Over 3.04 seconds:" in prompt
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
    assert shot.prompt.startswith("STYLE\n"), (
        "with no cast the style block leads, since SUBJECTS is omitted"
    )


def test_a_style_with_no_medium_is_still_refused():
    with pytest.raises(RuntimeError, match="plan-style"):
        build_ref_prompt(
            _beat(), style={"style_prompt": "anime"}, characters=SHEETS, plates=PLATES
        )


# --- optics -----------------------------------------------------------------


def test_the_lens_is_an_observable_outcome_not_a_focal_length():
    """The guidance is explicit that a model responds better to observable lens
    results than to camera metadata — millimetres and f-stops are weak control,
    a field of view plus a camera distance plus the visible outcome is strong."""
    from content_machine.prompt_builder import optics_for

    block = optics_for("tight close-up")
    assert "diagonal field of view" in block
    assert "camera 6 to 8 m away" in block
    for banned in ("mm", "f/", "ISO"):
        assert banned not in block


def test_the_lens_follows_the_shot_type():
    from content_machine.prompt_builder import optics_for

    assert optics_for("tight close-up").startswith("18")
    assert optics_for("medium portrait").startswith("29")
    assert optics_for("wide two-shot").startswith("47")
    assert optics_for("extreme wide landscape").startswith("84")


def test_an_unnamed_framing_gets_the_least_opinionated_lens():
    from content_machine.prompt_builder import optics_for

    assert optics_for("").startswith("47")
    assert optics_for("low angle").startswith("47")


def test_a_drawn_style_is_framed_without_a_lens():
    """The style here is cel animation, which has no lens. Describing one —
    bokeh, razor focus, "background softly dissolved" — is what H3's anime
    guidance says pulls the render toward a 3D hybrid."""
    prompt = _shot().prompt

    assert "diagonal field of view" not in prompt
    assert "no lens blur" in prompt
    assert "bokeh" not in prompt


def test_a_photographic_style_still_gets_the_lens():
    from content_machine.prompt_builder import optics_for

    photo = {"medium": "live-action film photography", "family": "photoreal"}

    assert "diagonal field of view" in optics_for("medium close", photo)
    assert "diagonal field of view" not in optics_for("medium close", STYLE)


def test_the_family_decides_when_the_medium_is_ambiguous():
    from content_machine.prompt_builder import _is_drawn

    assert _is_drawn({"family": "illustrative", "medium": "photography"})
    assert not _is_drawn({"family": "photoreal", "medium": "hand-drawn"})
    assert _is_drawn({"medium": "2D cel animation"}), "falls back to the medium"


# --- dialogue timing --------------------------------------------------------


def test_the_line_is_told_to_start_immediately():
    """Padding the track with leading silence does not move the mouth — the
    model reads the reference from 0 s regardless — so the timing is stated."""
    prompt = _shot(voice=[_cue()]).prompt
    assert "within the first 0.3 seconds" in prompt


def test_other_figures_are_told_to_keep_their_lips_still():
    """A mouth moving through a whole clip for one short line, and speech from
    figures never given any, are both failures the guidance names directly."""
    prompt = _shot(voice=[_cue()]).prompt
    assert "listens in silence with still lips" in prompt
    assert "no offscreen or additional voice" in prompt


def test_the_reference_is_declared_the_source_of_truth():
    assert "Match it exactly." in _shot().prompt


# --- one block, one job -----------------------------------------------------


def test_every_instruction_lives_under_a_label():
    """DESCRIPTION used to carry eleven concerns in one paragraph — style,
    continuity, staging, optics, camera, lighting, action, hold, dialogue,
    physics and take discipline — run together with full stops, while every
    other block in the document had exactly one job."""
    prompt = _shot(continuity="the net still holds the cranes").prompt

    for label in (
        "STYLE", "ALREADY TRUE AS THIS SHOT OPENS", "STAGING", "CAMERA",
        "LIGHTING", "ACTION", "DIALOGUE", "CONSTRAINTS", "SOUNDSCAPE",
    ):
        assert f"\n{label}\n" in f"\n{prompt}", f"{label} block missing"
    assert "DESCRIPTION" not in prompt


def test_the_blocks_arrive_in_the_order_the_shot_is_built():
    """Identity, then place, then how it looks, then what happens."""
    prompt = _shot(continuity="the net still holds the cranes").prompt
    order = [
        "SUBJECTS", "STYLE", "ALREADY TRUE AS THIS SHOT OPENS", "STAGING",
        "CAMERA", "LIGHTING", "ACTION", "DIALOGUE", "CONSTRAINTS", "SOUNDSCAPE",
    ]
    seen = [prompt.index(x) for x in order]

    assert seen == sorted(seen), "blocks are out of order"


def test_the_hold_is_labelled_rather_than_trailing_the_action():
    """It used to be a bare sentence after the action, indistinguishable from
    more action. It is the anti-drift field and reads as a separate rule."""
    prompt = _shot().prompt

    assert "Unchanged throughout:" in prompt


def test_a_silent_shot_still_gets_a_dialogue_block():
    """'Nobody speaks' is an instruction, not an absence — a mouth moving
    through a narrated shot is a failure this pipeline has seen."""
    prompt = _shot().prompt

    body = prompt.split("DIALOGUE\n", 1)[1].split("\n\n", 1)[0]
    assert "no speech" in body or "Nobody here is speaking" in body
