"""A field the model must fill has to be *asked for*, not merely explained.

This bug has now cost three stages. `medium` was described in the style rules
but absent from the style schema, so the model never returned it and a 52
minute planning pass produced an empty field. The five structured scene fields
are the same story. Then `continuity` — the field added specifically to stop a
bird ending one shot caught in a net and opening the next standing free — was
explained at length in MOTION_CONTINUITY_RULES and declared in no schema, so it
came back empty on all 13 beats of a run while `shot` and `lighting`, which sit
in an explicit "Return these EXTRA fields" block, filled 13 of 13.

Prose about a field reads like a schema to a person and like nothing at all to
the model. So: every model-owned field must appear as a JSON key in the
instructions that ask for it.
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
from content_machine.models import MotionBeat

MOTION_INSTRUCTIONS = "\n".join(
    [
        MOTION_PLANNING_RULES,
        MOTION_BLOCKING_RULES,
        MOTION_CONTINUITY_RULES,
        MOTION_STAGING_RULES,
    ]
)

# Set by the pipeline from the scene and the clock, never by the model.
# `location` is among them: the scene is already bound to a story-bible place,
# and asking the model to name it again invites a second, different answer.
CODE_OWNED = {"scene_id", "start", "end", "seconds", "frames", "seed", "location"}

MODEL_OWNED = sorted(set(MotionBeat.model_fields) - CODE_OWNED)


def _declared_keys(text: str) -> set[str]:
    """Keys the instructions actually ask for, i.e. written as JSON keys."""
    return set(re.findall(r'"(\w+)"\s*:', text))


@pytest.mark.parametrize("field", MODEL_OWNED)
def test_every_model_owned_beat_field_is_declared_as_json(field):
    declared = _declared_keys(MOTION_INSTRUCTIONS)
    assert field in declared, (
        f"MotionBeat.{field} is filled by the model but never appears as a JSON "
        "key in the motion instructions. Describing it in prose is not asking "
        "for it — the model will return nothing and the field stays empty."
    )


@pytest.mark.parametrize("field", MODEL_OWNED)
def test_every_model_owned_beat_field_is_read_when_assembling(field):
    """Declared is not enough — the constructor has to name it too.

    `continuity` was fixed once by adding it to the schema and still came back
    empty on all 13 beats, because _assemble_beat listed every field except
    that one and silently dropped the model's answer.
    """
    import inspect

    from content_machine import motion_planner

    src = inspect.getsource(motion_planner._assemble_beat)
    assert f'detail.get("{field}")' in src, (
        f"MotionBeat.{field} is asked for but never read out of the response — "
        "the model answers and the constructor drops it"
    )


def test_the_guard_covers_the_field_that_motivated_it():
    assert "continuity" in MODEL_OWNED
    assert "continuity" in _declared_keys(MOTION_INSTRUCTIONS), (
        "continuity must be declared in the schema the planner is given. Which "
        "block holds that schema is not the point — the blocks are concatenated "
        "into one prompt, and there is now one schema rather than three "
        "fragments the model had to merge."
    )


def test_prose_alone_does_not_satisfy_the_guard():
    """The check must reject an explained-but-undeclared field."""
    prose_only = "continuity: one sentence naming what is already true.\n"
    assert "continuity" not in _declared_keys(prose_only)
