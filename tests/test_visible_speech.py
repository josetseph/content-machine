"""A mouth only moves in a shot where that character actually speaks.

Beat 5 played under "The Stork begged the Farmer to let him go" — narrator
text, no character line; the Stork's own words come in the next beat. The
planner turned that into "A's beak opens slightly as its head trembles … of
pleading", and the model rendered exactly that. So the bird was seen talking at
12-13s while the voice arrived at 15-16s, and it read as the video running
ahead of the audio.

_NO_SPEECH_LOCK did not stop it: that forbade speech in the AUDIO and said
nothing about the picture, so a silent clip of a visibly talking bird satisfied
it completely.
"""

from __future__ import annotations

import pytest

from content_machine.models import FigureBlocking, MotionBeat
from content_machine.motion_planner import validate_beat


def _beat(motion: str) -> MotionBeat:
    """A beat valid in every other respect, so only the mouth rule is tested."""
    return MotionBeat(
        scene_id=5, start=12.04, end=15.08, seconds=3.04, frames=73,
        subject_motion=motion,
        camera="locked-off static",
        hold="A stays in the lower centre of frame throughout.",
        ambience="wind across the field",
        effects="a faint rustle of rope",
        motion_reason="the bird is trapped and straining",
        shot="medium shot, eye level",
        lighting="overcast light from above, soft shadows",
        continuity="The Stork is tangled in a heavy rope net.",
        blocking=[
            FigureBlocking(
                handle="A", character="The Stork", position="screen-centre",
                depth="midground", facing="toward camera", gaze="upward",
                anchor="tangled in the net",
            )
        ],
    )


THE_REAL_ONE = (
    "A's beak opens slightly as its head trembles with a rapid, rhythmic "
    "shudder of pleading"
)


def test_the_beat_that_caused_this_is_rejected():
    with pytest.raises(RuntimeError, match="mouth working"):
        validate_beat(_beat(THE_REAL_ONE), speaks=False)


@pytest.mark.parametrize(
    "motion",
    [
        "A's beak opens and closes rapidly",
        "A's mouth opens as he protests",
        "A is speaking urgently to B",
        "A's lips move as he pleads",
        "A cries out and strains against the net",
    ],
)
def test_visible_speech_is_rejected_when_no_one_speaks(motion):
    with pytest.raises(RuntimeError, match="mouth working"):
        validate_beat(_beat(motion), speaks=False)


def test_the_same_motion_is_fine_when_the_character_does_speak():
    """The rule is about whether there is a line, not about mouths in general."""
    validate_beat(_beat(THE_REAL_ONE), speaks=True)


@pytest.mark.parametrize(
    "motion",
    [
        "A's wide amber eyes fix upward as its head trembles with pleading",
        "A strains against the mesh, wings pressing outward",
        "A's head tilts back and its shoulders sag",
    ],
)
def test_pleading_carried_without_a_mouth_is_accepted(motion):
    """A bird can plead with its whole body and a closed beak."""
    validate_beat(_beat(motion), speaks=False)


def test_the_lock_forbids_the_picture_not_only_the_audio():
    from content_machine.prompt_builder import _NO_SPEECH_LOCK

    lowered = _NO_SPEECH_LOCK.lower()
    assert "no speech" in lowered, "the audio rule must survive"
    assert "closed and still" in lowered, (
        "a silent clip of a visibly talking character satisfied the old lock"
    )


def _two_speaker_beat(staged: list[str]) -> MotionBeat:
    return MotionBeat(
        scene_id=9, start=26.76, end=31.22, seconds=4.46, frames=107,
        subject_motion="A tilts its head back while B's grip tightens.",
        camera="locked-off static",
        hold="Both stay in frame throughout.",
        ambience="wind across the field",
        effects="rope creaking",
        motion_reason="the exchange between them",
        shot="medium two-shot, eye level",
        lighting="overcast light from above",
        continuity="The Stork is tangled in a heavy rope net.",
        blocking=[
            FigureBlocking(
                handle=chr(65 + i), character=name, position="screen-centre",
                depth="midground", facing="toward camera", gaze="forward",
                anchor="in the net",
            )
            for i, name in enumerate(staged)
        ],
    )


def test_a_speaker_missing_from_the_shot_is_rejected():
    """Beat 9 carried the Farmer's answer for 2.16s while staging only the
    Cranes and the Stork, so his line landed on the Stork's beak and he
    appeared a shot later."""
    beat = _two_speaker_beat(["The Cranes", "The Stork"])
    with pytest.raises(RuntimeError, match="not in `blocking`"):
        validate_beat(beat, speakers=["The Stork", "The Farmer"])


def test_staging_both_speakers_is_accepted():
    """Two speakers in one shot is a normal exchange, not a problem."""
    beat = _two_speaker_beat(["The Stork", "The Farmer"])
    validate_beat(beat, speakers=["The Stork", "The Farmer"])


def test_the_speaker_check_tolerates_the_planner_s_spelling():
    beat = _two_speaker_beat(["the_stork", "the_farmer"])
    validate_beat(beat, speakers=["The Stork", "The Farmer"])


def _empty_shot() -> MotionBeat:
    """An establishing frame with nobody in it."""
    return MotionBeat(
        scene_id=0, start=0.0, end=1.62, seconds=1.62, frames=39,
        subject_motion="The last light slides down the field and the grass stills.",
        camera="slow push in",
        hold="The horizon stays level throughout.",
        ambience="wind over open ground",
        effects="a distant rustle",
        motion_reason="the evening settling before the story starts",
        shot="wide establishing shot, horizon-level",
        lighting="low sun from the left, long shadows",
        blocking=[],
    )


def test_a_shot_with_no_cast_needs_no_blocking():
    """Scene 0 was planned with characters=[] — "One bright evening, as the sun
    was sinking over a glorious world". It has nothing to block and no letter to
    name, so demanding both is unsatisfiable: it burned three retries and killed
    a 43-minute run."""
    validate_beat(_empty_shot(), speaks=False, has_cast=False)


def test_a_shot_with_a_cast_still_requires_blocking():
    """The exemption is for empty shots, not a way to skip staging."""
    with pytest.raises(RuntimeError, match="blocking is required"):
        validate_beat(_empty_shot(), speaks=False, has_cast=True)


def test_the_planner_tells_the_validator_whether_there_is_a_cast():
    import inspect

    from content_machine import motion_planner

    src = inspect.getsource(motion_planner._plan_one_beat)
    assert "has_cast=bool(scene.characters)" in src, (
        "a validator that is never told about empty shots will reject them"
    )


def test_the_render_path_also_allows_a_cast_free_beat():
    """The planner's blocking rule has a twin in the render path. Fixing only
    the planner let the run get as far as renting a GPU, provisioning 117 GB
    and rendering the plates before dying on the same beat."""
    import inspect

    from content_machine import video_client

    src = inspect.getsource(video_client.generate_ref_clips)
    assert "cast_by_scene" in src, (
        "the render path must know which scenes have nobody in them"
    )
    i = src.index("unblocked = ")
    assert "cast_by_scene.get" in src[i:i + 300], (
        "the check must consult the cast, not just the blocking list"
    )
