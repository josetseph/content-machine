"""`continuity` needs the shot before it in the payload.

Three separate defects kept this one field empty, each with the same symptom
and no error anywhere:

  1. it was explained in the rules but never declared as a returned key;
  2. it was declared, but _assemble_beat named every field except that one, so
     the answer was parsed and dropped;
  3. both fixed, and it was still empty — the payload carried `clip`, `still`
     and `style_prompt`, so the model was asked what carried over from a shot
     it had never been shown, and correctly answered nothing.

The field exists to stop a bird ending one shot tangled in a net and opening
the next standing free.
"""

from __future__ import annotations

import ast
import inspect

from content_machine import motion_planner


def _payload_keys() -> set[str]:
    """Keys assigned into `payload` inside _plan_one_beat."""
    fn = ast.parse(inspect.getsource(motion_planner)).body
    node = next(
        n for n in fn
        if isinstance(n, ast.FunctionDef) and n.name == "_plan_one_beat"
    )
    keys: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Dict):
            keys |= {k.value for k in sub.keys if isinstance(k, ast.Constant)}
        if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant):
            keys.add(sub.slice.value)
    return keys


def test_the_previous_shot_reaches_the_payload():
    assert "previous_shot" in _payload_keys(), (
        "continuity asks what carries over from the shot before, so the shot "
        "before must be in the payload"
    )


def test_the_first_shot_is_told_it_is_the_first():
    assert "note_first_shot" in _payload_keys(), (
        "without this the model invents a previous shot for beat 0"
    )


def test_the_planner_accepts_a_previous_beat():
    sig = inspect.signature(motion_planner._plan_one_beat)
    assert "previous" in sig.parameters
    assert "previous_scene" in sig.parameters


def test_the_loop_actually_passes_the_previous_beat():
    """A parameter nothing fills is the same as no parameter."""
    src = inspect.getsource(motion_planner.plan_motion)
    assert "previous=beats[-1] if beats else None" in src, (
        "the beat loop must hand the previous beat down, or the parameter is "
        "decoration and continuity stays empty"
    )


def test_the_rules_point_at_the_previous_shot_for_continuity():
    from content_machine.llm_instructions import MOTION_STAGING_RULES

    assert "previous_shot" in MOTION_STAGING_RULES
    assert "only source for `continuity`" in MOTION_STAGING_RULES
