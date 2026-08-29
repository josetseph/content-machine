"""Character reference plates.

These pin the three properties that were measured rather than assumed: the plate
has to be clean (background bleed was total without it), the medium has to lead
(a style named late came back as 3D CGI), and the plate has to be independent of
the output profile (it answers who, not how it is framed).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from content_machine import paths
from content_machine import profiles
from content_machine.plates import (
    build_plate_jobs,
    build_plate_prompt,
    load_plate_map,
    missing_plates,
    plate_is_current,
    plate_is_unmanaged,
    plate_manifest_path,
    plate_path,
    plate_resolution,
    plate_signature,
    plates_dir,
)
from content_machine.sanitize import sanitize_visual_text

STYLE = {
    "medium": "2D hand-drawn cel animation, painted by hand and photographed on film",
    "style_prompt": "vibrant cel-shaded anime art, saturated pastel colour grade",
}
STORK = (
    "A tall, elegant bird with crisp stark white plumage, a long peach beak and a "
    "single slate-grey feather standing proud of the crown."
)
CRANES = (
    "A group of sturdy cinnamon-brown birds with dusty rose beaks and a pale ring "
    "of down around each eye."
)


@pytest.fixture(autouse=True)
def _restore_active_profile():
    before = profiles._active_name
    yield
    profiles._active_name = before


def _project(tmp_path: Path, characters: dict[str, str] | None = None) -> Path:
    paths.ensure_project(tmp_path)
    paths.ensure_project(tmp_path)
    characters = characters if characters is not None else {"The Stork": STORK, "The Cranes": CRANES}
    (paths.style(tmp_path)).write_text(yaml.safe_dump(STYLE))
    cdir = paths.characters_dir(tmp_path)
    cdir.mkdir(parents=True, exist_ok=True)
    for name, description in characters.items():
        slug = name.lower().replace(" ", "_")
        (cdir / f"{slug}.yaml").write_text(
            yaml.safe_dump({"name": name, "description": description})
        )
    return tmp_path


# --- the prompt ------------------------------------------------------------


def test_the_medium_leads_the_plate_prompt():
    """Same finding as the shot document: a style named late is ignored and the
    picture comes back 3D."""
    prompt = build_plate_prompt(STORK, STYLE)
    assert prompt.startswith("2D hand-drawn cel animation")


def test_a_style_with_no_medium_is_a_clear_error():
    with pytest.raises(RuntimeError, match="plan-style"):
        build_plate_prompt(STORK, {"style_prompt": "vibrant cel-shaded anime art"})


def test_the_character_sheet_is_carried_at_full_weight():
    """The plate IS the identity lock; a summarised sheet locks less."""
    prompt = build_plate_prompt(STORK, STYLE)
    assert "single slate-grey feather standing proud of the crown" in prompt


def test_an_empty_description_is_refused():
    with pytest.raises(RuntimeError, match="will not lock"):
        build_plate_prompt("   ", STYLE)


def test_the_plate_is_described_as_empty_not_as_exclusions():
    """This pipeline strips negation clauses from positive prompts because naming
    a thing to exclude summons it. The plate prompt must survive its own
    sanitiser untouched — if it does not, the clean-plate rule is being written
    as a list of nos and will be silently deleted downstream."""
    prompt = build_plate_prompt(STORK, STYLE)
    assert sanitize_visual_text(prompt) == prompt


def test_the_pose_makes_no_assumption_about_anatomy():
    """This cast is birds. "arms at their sides" either confuses a non-human
    figure or grows it a pair of arms."""
    prompt = build_plate_prompt(STORK, STYLE).lower()
    assert "arms" not in prompt
    assert "hands" not in prompt


def test_the_clean_plate_locks_are_all_present():
    """Measured: any set dressing in the plate bleeds into every shot that
    references it. These four clauses are what removed the bleed."""
    prompt = build_plate_prompt(STORK, STYLE).lower()
    for fragment in ("empty", "grey", "head to feet", "neutral pose"):
        assert fragment in prompt, fragment


# --- profile independence --------------------------------------------------


def test_plates_are_identical_under_every_profile():
    """One plate serves both runs. If the profile leaked in we would be paying
    for two plates per character and biasing each clip's composition."""
    prompts = {}
    sizes = {}
    for name in (p.name for p in profiles.list_profiles()):
        profiles.set_active_profile(name)
        prompts[name] = build_plate_prompt(STORK, STYLE)
        sizes[name] = plate_resolution()
    assert len(set(prompts.values())) == 1
    assert len(set(sizes.values())) == 1


def test_the_vertical_framing_clause_never_reaches_a_plate():
    """`framing` stages a 9:16 composition. On a reference image that would bias
    the composition of every clip that uses it."""
    profiles.set_active_profile("shorts")
    assert "middle third" not in build_plate_prompt(STORK, STYLE)


def test_the_plate_is_square():
    w, h = plate_resolution()
    assert w == h > 0


# --- jobs ------------------------------------------------------------------


def test_one_job_per_character_in_stable_order(tmp_path: Path):
    paths.ensure_project(tmp_path)
    jobs = build_plate_jobs(_project(tmp_path))
    assert [j.filename for j in jobs] == ["plate_the_cranes", "plate_the_stork"]


def test_job_ids_are_negative_so_a_plate_is_never_read_as_a_scene(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """Plates share the batch client with scene stills; a plate logged as scene 0
    would be indistinguishable from a real beat."""
    assert all(j.scene_id < 0 for j in build_plate_jobs(_project(tmp_path)))


def test_each_job_carries_its_own_character(tmp_path: Path):
    paths.ensure_project(tmp_path)
    jobs = {j.filename: j.prompt for j in build_plate_jobs(_project(tmp_path))}
    assert "peach beak" in jobs["plate_the_stork"]
    assert "peach beak" not in jobs["plate_the_cranes"]
    assert "dusty rose beaks" in jobs["plate_the_cranes"]


def test_jobs_carry_the_plate_size_not_the_profile_size(tmp_path: Path):
    paths.ensure_project(tmp_path)
    profiles.set_active_profile("shorts")
    w, h = plate_resolution()
    for job in build_plate_jobs(_project(tmp_path)):
        assert (job.width, job.height) == (w, h)


# --- staleness -------------------------------------------------------------


def test_a_replanned_sheet_invalidates_its_plate():
    """The expensive mistake is a plate that silently no longer matches the sheet
    every prompt is written against."""
    before = plate_signature(build_plate_prompt(STORK, STYLE), 1024, 1024)
    after = plate_signature(build_plate_prompt(STORK + " Wears a red scarf.", STYLE), 1024, 1024)
    assert before != after


def test_an_unchanged_sheet_keeps_its_plate():
    a = plate_signature(build_plate_prompt(STORK, STYLE), 1024, 1024)
    b = plate_signature(build_plate_prompt(STORK, STYLE), 1024, 1024)
    assert a == b


def test_resolution_is_part_of_the_signature():
    prompt = build_plate_prompt(STORK, STYLE)
    assert plate_signature(prompt, 1024, 1024) != plate_signature(prompt, 768, 768)


def _write_plate(project: Path, name: str, signature: str | None) -> None:
    path = plate_path(project, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG")
    if signature is not None:
        slug = name.lower().replace(" ", "_")
        plate_manifest_path(project).write_text(
            json.dumps({slug: {"name": name, "file": path.name, "signature": signature}})
        )


def test_a_plate_with_a_matching_signature_is_current(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project = _project(tmp_path)
    _write_plate(project, "The Stork", "abc123")
    assert plate_is_current(project, "The Stork", "abc123")


def test_a_plate_with_a_stale_signature_is_not_current(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project = _project(tmp_path)
    _write_plate(project, "The Stork", "abc123")
    assert not plate_is_current(project, "The Stork", "different")


def test_a_missing_file_is_not_current_even_with_a_manifest_entry(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """The manifest is a claim; the file is the evidence."""
    project = _project(tmp_path)
    _write_plate(project, "The Stork", "abc123")
    plate_path(project, "The Stork").unlink()
    assert not plate_is_current(project, "The Stork", "abc123")


def test_a_corrupt_manifest_does_not_crash_the_run(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project = _project(tmp_path)
    _write_plate(project, "The Stork", "abc123")
    plate_manifest_path(project).write_text("{ not json")
    assert not plate_is_current(project, "The Stork", "abc123")


# --- lookup ----------------------------------------------------------------


def test_load_plate_map_reports_only_plates_that_exist(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project = _project(tmp_path)
    _write_plate(project, "The Stork", "abc123")
    assert set(load_plate_map(project)) == {"The Stork"}


def test_missing_plates_lists_the_uncovered_characters(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project = _project(tmp_path)
    _write_plate(project, "The Stork", "abc123")
    assert missing_plates(project) == ["The Cranes"]


def test_a_hand_made_plate_is_adopted_not_overwritten(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """The plates that proved the clean-plate rule were made by hand. Generating
    over them would destroy working assets whose only fault is that this module
    did not write them."""
    project = _project(tmp_path)
    _write_plate(project, "The Stork", None)  # file, no manifest entry
    assert plate_is_unmanaged(project, "The Stork")
    assert not plate_is_current(project, "The Stork", "whatever")


def test_a_generated_plate_is_not_treated_as_unmanaged(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project = _project(tmp_path)
    _write_plate(project, "The Stork", "abc123")
    assert not plate_is_unmanaged(project, "The Stork")


def test_an_absent_plate_is_not_unmanaged(tmp_path: Path):
    paths.ensure_project(tmp_path)
    assert not plate_is_unmanaged(_project(tmp_path), "The Stork")


def test_plates_live_outside_the_profile_scoped_directories(tmp_path: Path):
    """Under render/, beside the profile directories rather than inside one —
    a plate answers who a character is, so one serves every profile."""
    project = _project(tmp_path)
    assert plates_dir(project) == paths.plates_dir(project)
    for prof in profiles.list_profiles():
        assert plates_dir(project) != paths.profile_render_dir(project, prof.name)
