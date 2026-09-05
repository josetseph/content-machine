from __future__ import annotations

from pathlib import Path

import pytest

from content_machine import paths
from content_machine import style_templates
from content_machine.style_planner import read_style_brief
from content_machine.style_templates import (
    MOTION_LEVELS,
    format_listing,
    list_templates,
    load_template,
)


def test_every_shipped_template_parses():
    rows = list_templates()
    assert rows, "styles/ should ship templates"
    for t in rows:
        assert t.slug == t.slug.lower().replace(" ", "-")
        assert t.label and t.family and t.brief
        assert t.motion in MOTION_LEVELS
        # The brief is pasted straight into an LLM prompt — it must be prose, not
        # leftover frontmatter.
        assert not t.brief.startswith("---")
        assert len(t.brief) > 200, f"{t.slug} brief looks truncated"


def test_slugs_are_unique():
    slugs = [t.slug for t in list_templates()]
    assert len(slugs) == len(set(slugs))


def test_load_template_roundtrip():
    t = load_template("neo-noir")
    assert t.slug == "neo-noir"
    assert t.motion == "good"
    assert "noir" in t.brief.lower()


def test_unknown_template_lists_alternatives():
    with pytest.raises(FileNotFoundError) as exc:
        load_template("does-not-exist")
    assert "neo-noir" in str(exc.value)


def test_listing_groups_by_family():
    out = format_listing()
    assert "photoreal:" in out and "illustrative:" in out
    assert "neo-noir" in out


def _write(tmp_path: Path, name: str, body: str) -> Path:
    paths.ensure_project(tmp_path)
    p = tmp_path / name
    p.write_text(body)
    return p


def test_bad_motion_value_is_rejected(tmp_path):
    paths.ensure_project(tmp_path)
    p = _write(tmp_path, "x.md", "---\nlabel: X\nmotion: sideways\n---\nbody text\n")
    with pytest.raises(RuntimeError, match="motion"):
        style_templates._parse(p)


def test_unterminated_frontmatter_is_rejected(tmp_path):
    paths.ensure_project(tmp_path)
    p = _write(tmp_path, "x.md", "---\nlabel: X\nmotion: good\nbody with no close\n")
    with pytest.raises(RuntimeError, match="unterminated"):
        style_templates._parse(p)


def test_empty_body_is_rejected(tmp_path):
    paths.ensure_project(tmp_path)
    p = _write(tmp_path, "x.md", "---\nlabel: X\nmotion: good\n---\n   \n")
    with pytest.raises(RuntimeError, match="no brief body"):
        style_templates._parse(p)


# --- resolution order: explicit template > config > style_brief.txt -----------


def test_explicit_template_wins_over_brief_file(tmp_path):
    paths.ensure_project(tmp_path)
    (paths.style_brief(tmp_path)).write_text("hand written brief")
    assert read_style_brief(tmp_path, template="neo-noir") == load_template("neo-noir").brief


def test_config_template_used_when_no_explicit(tmp_path, monkeypatch):
    paths.ensure_project(tmp_path)
    (paths.style_brief(tmp_path)).write_text("hand written brief")
    monkeypatch.setattr(
        "content_machine.style_planner.load_config",
        lambda: {"style": {"template": "cinematic-35mm"}},
    )
    assert read_style_brief(tmp_path) == load_template("cinematic-35mm").brief


def test_falls_back_to_brief_file_when_template_unset(tmp_path, monkeypatch):
    paths.ensure_project(tmp_path)
    (paths.style_brief(tmp_path)).write_text("hand written brief")
    monkeypatch.setattr(
        "content_machine.style_planner.load_config", lambda: {"style": {"template": None}}
    )
    assert read_style_brief(tmp_path) == "hand written brief"


def test_missing_brief_and_no_template_mentions_both_routes(tmp_path, monkeypatch):
    paths.ensure_project(tmp_path)
    monkeypatch.setattr("content_machine.style_planner.load_config", lambda: {})
    with pytest.raises(FileNotFoundError) as exc:
        read_style_brief(tmp_path)
    msg = str(exc.value)
    assert "style_brief.txt" in msg and "list-styles" in msg


def test_every_template_names_its_physical_medium():
    """A video model renders 3D CGI unless told what the picture IS. Measured:
    naming the genre ('cel-shaded anime art') did not steer it; naming the medium
    ('2D hand-drawn cel animation') did."""
    for t in list_templates():
        assert t.medium, f"{t.slug} has no medium"
        assert len(t.medium.split()) >= 4, f"{t.slug} medium is too thin: {t.medium!r}"


def test_the_medium_matches_the_family_rather_than_a_blanket_2d_clause():
    """The four photoreal templates are the ones rated best for motion — telling
    them they are hand-drawn would be exactly wrong, which is why the anchor is
    per-style and not one clause in code."""
    by_slug = {t.slug: t for t in list_templates()}
    for slug in ("cinematic-35mm", "neo-noir", "documentary-archival", "analogue-horror"):
        medium = by_slug[slug].medium.lower()
        assert "live-action" in medium or "video" in medium, slug
        assert "hand-drawn" not in medium and "2d" not in medium, slug
    assert "hand-drawn" in by_slug["anime-cel"].medium.lower()
    assert "plasticine" in by_slug["clay-render"].medium.lower()
    assert "paper" in by_slug["papercut-diorama"].medium.lower()


def test_a_template_without_a_medium_is_rejected(tmp_path, monkeypatch):
    paths.ensure_project(tmp_path)
    bad = tmp_path / "broken.md"
    bad.write_text("---\nlabel: Broken\nfamily: other\nmotion: good\n---\nA brief body long enough to pass.\n")
    monkeypatch.setattr(style_templates, "templates_dir", lambda: tmp_path)
    with pytest.raises(RuntimeError, match="no medium"):
        load_template("broken")


def test_a_template_says_which_project_brief_it_is_overriding(tmp_path, capsys):
    """The config sat on neo-noir while a project's brief asked for anime, and a
    fable came back as live-action on wet asphalt. The override is correct — a
    template is the more specific instruction — but it has to be visible."""
    from content_machine.style_planner import _resolve_brief

    (tmp_path / "style_brief.txt").write_text("Anime style with anime characters.")
    _resolve_brief(tmp_path, "anime-cel")
    out = capsys.readouterr().out

    assert "anime-cel" in out
    assert "ignoring style_brief.txt" in out
    assert "Anime style with anime characters." in out


def test_with_no_project_brief_there_is_nothing_to_announce(tmp_path, capsys):
    from content_machine.style_planner import _resolve_brief

    _resolve_brief(tmp_path, "anime-cel")

    assert "ignoring" not in capsys.readouterr().out
