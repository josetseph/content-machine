"""The instructions must not contradict themselves or the document they produce.

Three have shipped. The planner was told it had a start frame in one block and
that it had none in the next. A two-speaker shot asserted "It is the only thing
said in this shot" of both lines, then added that everyone else listens in
silence. And the ban on negative language justified itself with "the model has
no negative prompt here" while the document we hand that model closed with a
dozen of our own negatives.

None was caught by reading; each cost a render.
"""

from __future__ import annotations

import re

from content_machine.llm_instructions import (
    MOTION_BLOCKING_RULES,
    MOTION_CONTINUITY_RULES,
    MOTION_PLANNING_RULES,
    MOTION_STAGING_RULES,
)

RULES = "\n".join((
    MOTION_PLANNING_RULES, MOTION_BLOCKING_RULES,
    MOTION_CONTINUITY_RULES, MOTION_STAGING_RULES,
))


def test_the_negation_ban_does_not_claim_the_model_ignores_all_negatives():
    """It scopes to the motion fields. The shot document itself closes with
    format negatives, on H3's own guidance that "the constraints protect the
    frame as much as the direction fills it"."""
    assert "no negative prompt here" not in RULES
    assert "about your motion fields" in RULES


def test_the_duration_example_matches_the_configured_window():
    """It described a 2-second clip long after the floor became 5s — telling
    the planner to size an action for a length that can no longer occur."""
    from content_machine.config import load_config

    cfg = load_config()["scene_planner"]
    assert "2-second clip" not in RULES
    assert f"{cfg['min_hold_sec']:.0f} to {cfg['max_hold_sec']:.0f} seconds" in RULES


def test_the_one_shot_rule_does_not_forbid_the_crowd():
    """"Never introduce a character who is not in blocking" read as banning the
    mob that WORLD exists to carry, and the mob has gone missing once."""
    line = next(l for l in RULES.split("\n") if l.strip().startswith("- ONE shot"))

    assert "lettered figure" in line
    assert "see WORLD" in line


def test_no_two_rules_claim_opposite_things_about_a_start_frame():
    stale = re.compile(
        r"still is the first frame|first frame already carries|starts from an image", re.I
    )
    assert not stale.search(RULES)
    assert RULES.lower().count("no start frame") + RULES.lower().count(
        "no start image"
    ) == 1


def test_only_one_schema_is_declared():
    assert RULES.count("Return JSON only") == 1
    assert "EXTRA" not in RULES
