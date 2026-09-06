"""The planner is told once what kind of shot it is planning.

This pipeline used image-to-video: a still was rendered per scene and became
the clip's first frame. It now uses reference-to-video — character plates and a
location plate, and no start frame at all. The opening paragraph never moved.

So every planning call carried both:

    "You are planning ONE short video clip that starts from an image that
     already exists. The still is the first frame..."

and, further down:

    "THIS CLIP HAS NO START IMAGE. Nothing exists until you describe it..."

The two rule blocks are concatenated unconditionally, so the contradiction was
in every call, on the most basic fact of the task.
"""

from __future__ import annotations

import re

import pytest

from content_machine.llm_instructions import (
    MOTION_BLOCKING_RULES,
    MOTION_CONTINUITY_RULES,
    MOTION_PLANNING_RULES,
    MOTION_STAGING_RULES,
)

BLOCKS = {
    "MOTION_PLANNING_RULES": MOTION_PLANNING_RULES,
    "MOTION_BLOCKING_RULES": MOTION_BLOCKING_RULES,
    "MOTION_CONTINUITY_RULES": MOTION_CONTINUITY_RULES,
    "MOTION_STAGING_RULES": MOTION_STAGING_RULES,
}

# Phrasings that assert a rendered first frame exists. `still.staging` is fine —
# that is a payload key naming the scene planner's composition, not a picture.
STALE = re.compile(
    r"still is the first frame"
    r"|first frame already"
    r"|starts from an image"
    r"|already in the still"
    r"|image that already exists",
    re.I,
)


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_no_block_claims_a_start_frame_exists(name):
    offenders = [ln for ln in BLOCKS[name].split("\n") if STALE.search(ln)]

    assert not offenders, (
        f"{name} still describes image-to-video: {offenders}"
    )


def test_the_opening_says_there_is_no_start_frame():
    assert "There is NO start frame" in MOTION_PLANNING_RULES


def test_the_two_blocks_that_both_mention_it_agree():
    """They are concatenated into one system prompt, in this order."""
    assert "NO start frame" in MOTION_PLANNING_RULES
    assert "NO START IMAGE" in MOTION_BLOCKING_RULES


def test_appearance_is_owned_by_the_plates_not_by_a_still():
    """The rule not to re-describe appearance is right; its reason was not."""
    rules = MOTION_PLANNING_RULES

    assert "NEVER re-describe appearance" in rules
    assert "reference picture" in rules
    assert "source of truth" in rules


def test_the_cast_is_bounded_by_blocking_not_by_a_still():
    assert "not in `blocking`" in MOTION_PLANNING_RULES


def test_the_assembled_system_prompt_has_no_contradiction():
    """The real artefact: what motion_planner actually concatenates."""
    whole = "\n".join(
        [MOTION_PLANNING_RULES, MOTION_BLOCKING_RULES,
         MOTION_CONTINUITY_RULES, MOTION_STAGING_RULES]
    )

    assert not STALE.search(whole)
