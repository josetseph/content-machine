"""A shot needs somewhere to put what is neither cast nor scenery.

The shot document could say who is in frame (`blocking`, backed by character
plates) and where the shot happens (the location plate). It had no way to say
what *else* is in the picture.

So a scene whose staging read "in the distance, a blurred silhouette of an
angry mob carrying clubs approaches", framed "low-angle to emphasize the scale
of the approaching crowd", rendered two men flinching at an empty road. The
scene planner had described the mob three times. The motion planner read it and
had nowhere to write it down.
"""

from __future__ import annotations

from pathlib import Path

from content_machine.models import FigureBlocking, MotionBeat
from content_machine.prompt_builder import build_ref_prompt

STYLE = {"medium": "2D cel animation", "style_prompt": "flat cel shading"}
SHEETS = {"The Greedy Traveler": "A short, stout man.", "The Principled Traveler": "A tall man."}
PLATES = {
    "The Greedy Traveler": Path("/p/plates/greedy.png"),
    "The Principled Traveler": Path("/p/plates/principled.png"),
}
PLACE = {"The Road": Path("/p/plates/locations/the_road.png")}
MOB = (
    "a dozen figures with raised clubs come up the road in the far distance at "
    "screen-left, silhouetted and hazy with dust"
)


def _beat(**overrides) -> MotionBeat:
    base = dict(
        scene_id=6, start=0.0, end=5.17, seconds=5.17, frames=124,
        subject_motion="A recoils slightly and pulls the purse closer to his chest.",
        camera="slow push in", shot="wide shot, low-angle",
        hold="A keeps the purse pressed to his chest throughout.",
        lighting="harsh midday sun from above", ambience="dry wind",
        effects="cloth rustle", location="The Road",
        blocking=[
            FigureBlocking(handle="A", character="The Greedy Traveler",
                           position="screen-right", depth="foreground", facing="screen-left"),
            FigureBlocking(handle="B", character="The Principled Traveler",
                           position="screen-right", depth="midground", facing="screen-left"),
        ],
    )
    base.update(overrides)
    return MotionBeat(**base)


def _prompt(**overrides) -> str:
    return build_ref_prompt(
        _beat(**overrides), style=STYLE, characters=SHEETS,
        plates=PLATES, locations=PLACE,
    ).prompt


def test_the_mob_reaches_the_shot_document():
    prompt = _prompt(world=MOB)

    assert "ALSO IN FRAME" in prompt
    assert "raised clubs" in prompt
    assert "screen-left" in prompt


def test_it_is_stated_as_something_to_draw_not_as_context():
    """A model handed a sentence about a mob may treat it as backstory. The
    whole failure was the mob being described and not drawn."""
    prompt = _prompt(world=MOB)

    block = prompt.split("ALSO IN FRAME\n", 1)[1].split("\n\n", 1)[0]
    assert "part of the picture, not background information" in block
    assert "draw it where it is described" in block


def test_a_shot_of_only_people_in_a_place_gains_no_block():
    """Most shots are the cast and the setting, and should not get a paragraph
    saying nothing else is there."""
    assert "ALSO IN FRAME" not in _prompt(world="")


def test_the_clause_is_capitalised_and_terminated():
    """The model writes a fragment; the document is prose."""
    prompt = _prompt(world="a cart rolls past at screen-right")

    assert "A cart rolls past at screen-right." in prompt


def test_it_does_not_displace_the_setting_or_the_cast():
    """The place is still Picture 1 and the figures still follow it."""
    shot = build_ref_prompt(
        _beat(world=MOB), style=STYLE, characters=SHEETS,
        plates=PLATES, locations=PLACE,
    )

    assert shot.plates[0] == PLACE["The Road"]
    assert "<Picture 1> is the place" in shot.prompt
    assert "<Picture 2> defines The Greedy Traveler" in shot.prompt


def test_the_world_survives_a_shot_with_no_location_plate():
    """The two are independent: a mob is in the frame whether or not the place
    has a reference of its own."""
    prompt = build_ref_prompt(
        _beat(world=MOB), style=STYLE, characters=SHEETS,
        plates=PLATES, locations={},
    ).prompt

    assert "ALSO IN FRAME" in prompt
    assert "SETTING" not in prompt


def test_the_planner_is_asked_for_it_and_told_why():
    rules = _all_motion_rules()

    assert '"world"' in rules, "the field has to be in the schema it returns"
    assert "flinching at an empty road" in rules


class TestTheFieldStaysReservedForRealAdditions:
    """First time out, six of eight shots filled `world` with scenery.

    "a dusty dirt road stretching toward a flat horizon under an open sky" is
    the location — which already has its own reference image, and is the one
    thing this field is not for. Harmless, but it dilutes the block on the two
    shots that genuinely needed it.
    """

    def test_empty_is_named_as_the_normal_answer(self):
        from content_machine.llm_instructions import MOTION_BLOCKING_RULES as rules

        world = rules[rules.index("WORLD (`world`)"):]
        world = world[: world.index("SHOT AND LIGHTING")]

        assert "MOST SHOTS HAVE NOTHING HERE" in world
        assert "Empty string is the normal answer" in world

    def test_restating_the_setting_is_explicitly_forbidden(self):
        from content_machine.llm_instructions import MOTION_BLOCKING_RULES as rules

        assert "Do NOT describe the setting" in rules
        assert "already has a reference image" in rules

    def test_the_actual_wrong_answer_is_quoted_back(self):
        """The rule names the sentence the planner really wrote, not a
        hypothetical one."""
        from content_machine.llm_instructions import MOTION_BLOCKING_RULES as rules

        assert "dusty dirt road stretching toward an open horizon" in rules

    def test_a_test_for_deciding_is_given_not_just_a_prohibition(self):
        from content_machine.llm_instructions import MOTION_BLOCKING_RULES as rules

        assert "delete your sentence and lose nothing" in rules

    def test_the_case_it_exists_for_is_still_there(self):
        """Tightening must not talk the planner out of the mob."""
        from content_machine.llm_instructions import MOTION_BLOCKING_RULES as rules

        assert "flinching at an empty road" in rules
        assert "raised clubs" in rules


def _all_motion_rules() -> str:
    """The system prompt as motion_planner actually composes it."""
    from content_machine.llm_instructions import (
        MOTION_BLOCKING_RULES, MOTION_CONTINUITY_RULES,
        MOTION_PLANNING_RULES, MOTION_STAGING_RULES,
    )

    return "\n".join((
        MOTION_PLANNING_RULES, MOTION_BLOCKING_RULES,
        MOTION_CONTINUITY_RULES, MOTION_STAGING_RULES,
    ))
