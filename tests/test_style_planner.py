import pytest

from content_machine.style_planner import _assemble_style, _slugify, _validate_style


def test_slugify_style_name():
    assert _slugify("Family Guy Cartoon") == "family_guy_cartoon"


def test_assemble_style_has_no_negative_prompt():
    raw = {
        "name": "rubber_hose",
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
