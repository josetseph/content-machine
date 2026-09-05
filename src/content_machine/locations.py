"""Reference plates for places, on the same argument as plates for people.

A character plate exists because prose cannot hold a face still: describe a fox
twelve times and you get twelve foxes. The background has exactly the same
problem and had no answer — every shot re-invented its setting from the words
alone, so one run cut between a forest and a street inside a single scene, and
a tree in a barnyard fable acquired "wet asphalt reflections, neon-tinted
sunset" because nothing was holding the place still either.

So each location in the story bible gets one clean plate, and every shot set
there is handed it as a reference alongside its cast. A plate is a place the
model can see; a sentence is a place it has to imagine again each time.

Deliberately empty of characters: this is the stage, not a scene. A figure in
the plate would be a second, contradictory reference for a cast the shot
already supplies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from content_machine import paths
from content_machine.models import ImageJob
from content_machine.project_style import load_project_style
from content_machine.timing import slugify

LOCATIONS_MANIFEST = "locations.json"


def locations_dir(project_dir: Path) -> Path:
    """Shared across profiles: a place does not change shape with the frame."""
    return paths.plates_dir(project_dir) / "locations"


def location_path(project_dir: Path, name: str) -> Path:
    return locations_dir(project_dir) / f"{slugify(name)}.png"


def location_manifest_path(project_dir: Path) -> Path:
    return locations_dir(project_dir) / LOCATIONS_MANIFEST


def load_story_locations(project_dir: Path) -> dict[str, str]:
    """name -> visual description, from the story bible."""
    bible = paths.story_bible(Path(project_dir))
    if not bible.exists():
        return {}
    try:
        data = json.loads(bible.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, str] = {}
    for entry in data.get("locations") or []:
        if not isinstance(entry, dict):
            continue
        name = " ".join(str(entry.get("name") or "").split()).strip()
        visual = " ".join(str(entry.get("visual") or "").split()).strip()
        if name and visual:
            out[name] = visual
    return out


def build_location_prompt(name: str, visual: str, style: dict[str, Any]) -> str:
    """An empty stage, lit and dressed, with nobody standing on it."""
    style_prompt = " ".join(str(style.get("style_prompt") or "").split()).strip()
    medium = " ".join(str(style.get("medium") or "").split()).strip()
    parts = [
        f"1. Subject: {name} — {visual}",
        "2. Scene: the place itself, empty and still, seen from a natural "
        "eye-level vantage with the ground plane visible.",
        "3. Composition: wide establishing view, horizon level, the space "
        "readable from front to back so a figure could be placed anywhere in it.",
        "4. Lighting: the light this place has at this point in the story — "
        "state direction and quality.",
        f"5. Style: {medium}. {style_prompt}".strip(),
        "6. Constraints: no people, no animals, no characters, no figures of "
        "any kind — this is the empty setting. Accurate perspective, no "
        "watermark, no logo, no text.",
    ]
    return " ".join(p for p in parts if p.strip())


def build_location_jobs(project_dir: Path) -> list[ImageJob]:
    """One job per story location, in stable name order."""
    project_dir = Path(project_dir)
    # Places first: a project with no story bible has nothing to render here,
    # and load_project_style raises rather than returning empty, so asking it
    # first would turn "no locations" into a hard failure.
    places = load_story_locations(project_dir)
    if not places:
        return []
    style = load_project_style(project_dir)
    from content_machine.plates import plate_resolution

    width, height = plate_resolution()
    jobs: list[ImageJob] = []
    for index, name in enumerate(sorted(places)):
        jobs.append(
            ImageJob(
                # Negative ids mark "not a scene", offset past the character
                # plates so the two never collide in a batch.
                scene_id=-(1000 + index),
                prompt=build_location_prompt(name, places[name], style),
                filename=f"place_{slugify(name)}",
                width=width,
                height=height,
            )
        )
    return jobs


def load_location_map(project_dir: Path) -> dict[str, Path]:
    """name -> plate on disk, for the shots set there."""
    project_dir = Path(project_dir)
    out: dict[str, Path] = {}
    for name in load_story_locations(project_dir):
        path = location_path(project_dir, name)
        if path.exists() and path.stat().st_size:
            out[name] = path
    return out


def missing_locations(project_dir: Path) -> list[str]:
    have = load_location_map(project_dir)
    return sorted(n for n in load_story_locations(project_dir) if n not in have)
