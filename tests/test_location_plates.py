"""Places get reference plates for the same reason people do.

The character plate exists because prose cannot hold a face still. The
background had no such anchor, so every shot rebuilt its setting from the
words alone: one run cut between a forest and a street inside a single scene,
and a barnyard tree picked up "wet asphalt reflections, neon-tinted sunset"
because nothing was holding the place.

The ordering test is the one that matters. The place is ``<Picture 1>`` and
the cast follow it, so every character index in the prompt shifts by one. If
that numbering drifts, the model binds a line to the wrong figure — or to the
empty field — and nothing raises.
"""

from __future__ import annotations

import json
from pathlib import Path

from content_machine import paths
from content_machine.locations import (
    build_location_jobs,
    load_location_map,
    load_story_locations,
    location_path,
    missing_locations,
)
from content_machine.models import FigureBlocking, MotionBeat
from content_machine.prompt_builder import build_ref_prompt

STYLE = {"medium": "2D hand-drawn cel animation", "style_prompt": "vibrant cel-shaded"}
SHEETS = {"The Fox": "A lean russet fox.", "The Cock": "A glossy black cockerel."}
PLATES = {
    "The Fox": Path("/p/characters/plates/the_fox.png"),
    "The Cock": Path("/p/characters/plates/the_cock.png"),
}
PLACE = Path("/p/characters/plates/locations/the_farmyard.png")


def _beat(**overrides) -> MotionBeat:
    base = dict(
        scene_id=1,
        start=0.0,
        end=3.04,
        seconds=3.04,
        frames=73,
        subject_motion="A looks up at B.",
        camera="both figures in frame",
        shot="wide two-shot, eye level",
        hold="both hold position.",
        lighting="low morning sun",
        ambience="birdsong",
        effects="",
        location="The Farmyard",
        blocking=[
            FigureBlocking(
                handle="A", character="The Fox",
                position="screen-left", facing="screen-right",
            ),
            FigureBlocking(
                handle="B", character="The Cock",
                position="screen-right", facing="toward A",
            ),
        ],
    )
    base.update(overrides)
    return MotionBeat(**base)


def _shot(locations=None, **overrides):
    return build_ref_prompt(
        _beat(**overrides),
        style=STYLE,
        characters=SHEETS,
        plates=PLATES,
        locations=locations,
    )


# --- numbering ------------------------------------------------------------


def test_the_place_is_picture_one_and_the_cast_shift_behind_it():
    shot = _shot(locations={"The Farmyard": PLACE})

    assert shot.plates[0] == PLACE, "the place must lead the reference list"
    assert shot.plates[1:] == [PLATES["The Fox"], PLATES["The Cock"]]
    assert "<Picture 1> is the place" in shot.prompt
    assert "<Picture 2> defines The Fox" in shot.prompt
    assert "<Picture 3> defines The Cock" in shot.prompt


def test_without_a_place_plate_the_cast_start_at_picture_one():
    """The location plate is an upgrade, not a requirement — a project with no
    bible, or a place whose plate failed to render, still produces a shot."""
    shot = _shot(locations={})

    assert shot.plates == [PLATES["The Fox"], PLATES["The Cock"]]
    assert "<Picture 1> defines The Fox" in shot.prompt
    assert "SETTING" not in shot.prompt


def test_a_location_the_story_never_platted_is_ignored_not_faked():
    shot = _shot(locations={"The Farmyard": PLACE}, location="A Roadside Ditch")

    assert shot.plates == [PLATES["The Fox"], PLATES["The Cock"]]
    assert "SETTING" not in shot.prompt


def test_the_place_name_is_matched_the_way_character_names_are():
    """The model writes 'the farmyard', 'The Farmyard', 'the_farmyard'. All
    three are the same field, and an exact-match lookup silently dropped the
    plate for eight shots the last time this was done by hand."""
    for spelling in ("the farmyard", "THE FARMYARD", "the_farmyard"):
        shot = _shot(locations={"The Farmyard": PLACE}, location=spelling)
        assert shot.plates[0] == PLACE, f"{spelling!r} should resolve to the plate"


def test_the_setting_block_tells_the_model_the_plate_is_empty_on_purpose():
    """Without this the figures in the shot compete with an unstated
    expectation that the plate's contents are also part of the scene."""
    prompt = _shot(locations={"The Farmyard": PLACE}).prompt

    setting = prompt.split("SETTING\n", 1)[1].split("\n\n", 1)[0]
    assert "The Farmyard" in setting
    assert "shown empty" in setting
    assert "same place in every shot" in setting


# --- the plates themselves -------------------------------------------------


def _project(tmp_path: Path, locations: list[dict]) -> Path:
    paths.story_bible(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    paths.story_bible(tmp_path).write_text(
        json.dumps({"characters": [], "locations": locations})
    )
    style = paths.style(tmp_path)
    style.parent.mkdir(parents=True, exist_ok=True)
    style.write_text("medium: 2D cel animation\nstyle_prompt: vibrant\n")
    return tmp_path


def test_a_location_plate_is_rendered_empty(tmp_path):
    _project(tmp_path, [{"name": "The Farmyard", "visual": "a dirt yard, low fence"}])
    jobs = build_location_jobs(tmp_path)

    assert len(jobs) == 1
    prompt = jobs[0].prompt
    assert "a dirt yard, low fence" in prompt
    assert "no people, no animals" in prompt, (
        "a figure in the plate is a second, contradictory reference for a cast "
        "the shot already supplies"
    )


def test_location_ids_cannot_collide_with_character_plate_ids(tmp_path):
    """Both are negative 'not a scene' ids in the same batch. Character plates
    count down from -1; locations are offset past them."""
    _project(
        tmp_path,
        [{"name": f"Place {i}", "visual": "somewhere"} for i in range(5)],
    )
    ids = [j.scene_id for j in build_location_jobs(tmp_path)]

    assert len(set(ids)) == len(ids)
    assert all(i <= -1000 for i in ids)


def test_no_story_bible_is_not_an_error(tmp_path):
    """A project can reach plate generation before anyone writes locations."""
    assert build_location_jobs(tmp_path) == []
    assert load_story_locations(tmp_path) == {}
    assert load_location_map(tmp_path) == {}
    assert missing_locations(tmp_path) == []


def test_missing_locations_names_what_has_no_plate_yet(tmp_path):
    _project(
        tmp_path,
        [
            {"name": "The Farmyard", "visual": "a dirt yard"},
            {"name": "The Woods", "visual": "close birch"},
        ],
    )
    rendered = location_path(tmp_path, "The Farmyard")
    rendered.parent.mkdir(parents=True, exist_ok=True)
    rendered.write_bytes(b"not empty")

    assert missing_locations(tmp_path) == ["The Woods"]
    assert load_location_map(tmp_path) == {"The Farmyard": rendered}


def test_a_zero_byte_plate_does_not_count_as_rendered(tmp_path):
    """Stub files stamped as finished have cost this pipeline a run before."""
    _project(tmp_path, [{"name": "The Farmyard", "visual": "a dirt yard"}])
    stub = location_path(tmp_path, "The Farmyard")
    stub.parent.mkdir(parents=True, exist_ok=True)
    stub.write_bytes(b"")

    assert missing_locations(tmp_path) == ["The Farmyard"]


def test_regenerating_one_character_does_not_redraw_every_place(tmp_path, monkeypatch):
    """--only names a character. Places are not characters, and rendering all
    of them alongside is neither asked for nor free."""
    from content_machine import plates
    from content_machine.models import ImageJob

    _project(tmp_path, [{"name": "The Farmyard", "visual": "a dirt yard"}])
    submitted: dict = {}

    class FakeClient:
        def health_check(self):
            return True

        def generate_images_batch(self, jobs, out_dir, **kw):
            submitted["filenames"] = [j.filename for j in jobs]
            return [out_dir / f"{j.filename}.png" for j in jobs]

    import content_machine.pipeline as pipeline

    monkeypatch.setattr(pipeline, "get_image_client", lambda: FakeClient())
    monkeypatch.setattr(
        plates, "load_character_prompt_map", lambda d: {"The Fox": "a fox"}
    )
    monkeypatch.setattr(
        plates, "build_plate_jobs",
        lambda d: [ImageJob(scene_id=-1, prompt="a fox", filename="plate_the_fox")],
    )
    monkeypatch.setattr(plates, "plate_resolution", lambda: (1024, 1024))
    monkeypatch.setattr(plates, "_read_manifest", lambda d: {})
    monkeypatch.setattr(plates, "_write_manifest", lambda d, m: None)

    plates.generate_plates(tmp_path, force=True, only="The Fox")

    assert submitted["filenames"] == ["plate_the_fox"]


def test_show_shot_prints_the_shot_the_renderer_sends(tmp_path):
    """The command's whole promise is fidelity — its docstring says it prints
    'the exact prompt one beat will be rendered from'. It was building the shot
    without the location plate, so the one reference holding the background
    still was missing from the thing you inspect to check the background."""
    import inspect

    from content_machine import cli

    src = inspect.getsource(cli.show_shot_cmd.callback)

    assert "load_location_map" in src, (
        "an inspector that shows a different prompt than the renderer is worse "
        "than no inspector"
    )
    call = src[src.index("_shot_for("):]
    assert "load_location_map(project_dir)" in call[: call.index(")\n")+2]
