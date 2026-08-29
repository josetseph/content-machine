import pytest

from content_machine.style_planner import _assemble_style, _slugify, _validate_style


def test_slugify_style_name():
    assert _slugify("Family Guy Cartoon") == "family_guy_cartoon"


def test_assemble_style_has_no_negative_prompt():
    raw = {
        "name": "rubber_hose",
        "medium": "2D hand-drawn cel animation photographed on film",
        "style_prompt": (
            "Classic rubber hose animation with squash and stretch, vibrant primaries, "
            "hand-drawn cel grain."
        ),
        "director_defaults": "exaggerated poses",
        "character_planning": {
            "guide": "Exaggerated silhouettes and one signature body trait; no wardrobe.",
            "example": "A tall lanky rabbit with spiral ears and large expressive eyes.",
        },
    }
    style = _assemble_style(raw, "rubber hose")
    assert "negative_prompt" not in style
    assert style["style_prompt"].startswith("Classic rubber hose")
    _validate_style(style)


def test_validate_style_rejects_empty_prompt():
    with pytest.raises(RuntimeError, match="empty style_prompt"):
        _validate_style(
            {
                "style_prompt": "",
                "character_planning": {"guide": "ok"},
            }
        )


def test_the_llm_is_asked_for_a_medium_not_just_told_the_rules():
    """It was told how to write a `medium` in a schema that had no such key, so
    it returned valid JSON without one — and the run died fifty minutes later at
    the first prompt that needed it."""
    import inspect

    from content_machine import style_planner

    src = inspect.getsource(style_planner.plan_style_from_brief)
    assert '"medium"' in src, "medium must appear in the JSON schema shown to the model"


def test_an_empty_medium_is_refused_at_planning_time():
    """Fatal wherever it is found; this is the cheap place to find it."""
    import pytest

    from content_machine.style_planner import _validate_style

    style = {
        "style_prompt": "vibrant cel-shaded anime",
        "medium": "",
        "character_planning": {"guide": "silhouette and face anchors"},
    }
    with pytest.raises(RuntimeError, match="empty `medium`"):
        _validate_style(style)
