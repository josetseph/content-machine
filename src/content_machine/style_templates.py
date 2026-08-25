"""Reusable style briefs shipped in ``styles/``.

A template is just a pre-written style brief with a little metadata on top, so
selecting one changes nothing downstream: ``plan-style`` expands it into
``style.yaml`` through the same LLM pass that handles a hand-written
``style_brief.txt``.

File format is YAML frontmatter followed by the brief body::

    ---
    label: Neo-noir
    family: photoreal
    motion: good
    reference: wet streets, sodium and neon
    ---
    Neo-noir cinematography: night exteriors on wet asphalt ...

``motion`` records how the style survives LTX image-to-video, since diffusion
motion boils flat colour fields and clean linework but hides inside grain and
texture. It is advisory metadata for picking a style — nothing reads it at
render time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from content_machine.config import repo_root

MOTION_LEVELS = ("good", "fair", "poor")


@dataclass(frozen=True)
class StyleTemplate:
    slug: str
    label: str
    family: str
    motion: str
    reference: str
    brief: str
    path: Path


def templates_dir() -> Path:
    return repo_root() / "styles"


def _parse(path: Path) -> StyleTemplate:
    text = path.read_text()
    meta: dict[str, Any] = {}
    body = text
    if text.startswith("---\n"):
        _, _, rest = text.partition("---\n")
        front, sep, body = rest.partition("\n---\n")
        if not sep:
            raise RuntimeError(f"{path} has an unterminated frontmatter block.")
        meta = yaml.safe_load(front) or {}
    brief = " ".join(body.split()).strip()
    if not brief:
        raise RuntimeError(f"{path} has no brief body below the frontmatter.")
    motion = str(meta.get("motion", "")).strip().lower()
    if motion not in MOTION_LEVELS:
        raise RuntimeError(
            f"{path} has motion={motion!r}; expected one of {', '.join(MOTION_LEVELS)}."
        )
    return StyleTemplate(
        slug=path.stem,
        label=str(meta.get("label", path.stem)).strip(),
        family=str(meta.get("family", "other")).strip(),
        motion=motion,
        reference=str(meta.get("reference", "")).strip(),
        brief=brief,
        path=path,
    )


def list_templates() -> list[StyleTemplate]:
    """Every template in ``styles/``, sorted by family then label."""
    d = templates_dir()
    if not d.is_dir():
        return []
    order = {"illustrative": 0, "photoreal": 1, "graphic": 2, "stylised": 3}
    found = [_parse(p) for p in sorted(d.glob("*.md"))]
    return sorted(found, key=lambda t: (order.get(t.family, 9), t.label))


def load_template(slug: str) -> StyleTemplate:
    """One template by slug, with a helpful error listing the alternatives."""
    slug = slug.strip()
    path = templates_dir() / f"{slug}.md"
    if not path.is_file():
        known = ", ".join(t.slug for t in list_templates()) or "(none found)"
        raise FileNotFoundError(
            f"Unknown style template {slug!r}. Available: {known}. "
            f"Templates live in {templates_dir()}."
        )
    return _parse(path)


def format_listing() -> str:
    """Human-readable table for ``content-machine list-styles``."""
    rows = list_templates()
    if not rows:
        return f"No style templates found in {templates_dir()}."
    width = max(len(t.slug) for t in rows)
    lines: list[str] = []
    family = None
    for t in rows:
        if t.family != family:
            family = t.family
            lines.append(f"\n{family}:")
        note = f" — {t.reference}" if t.reference else ""
        lines.append(f"  {t.slug:<{width}}  motion:{t.motion:<4}  {t.label}{note}")
    lines.append("\nSet style.template in config/default.yaml, or pass --style <slug>.")
    lines.append("motion = how the style holds up under image-to-video, not still quality.")
    return "\n".join(lines).lstrip("\n")
