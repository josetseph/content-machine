"""`extra` work must actually reach the batch.

generate_plates collected `extra_jobs` and `extra_dests` and then submitted
`stale` alone. So the pipeline announced "generate-plates + thumbnail (one
image batch)", built the thumbnail job, handed it over, rendered three plates
in 32 minutes, dropped the thumbnail on the floor, and failed one stage later
on a file nothing had ever been asked to produce.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from content_machine import plates
from content_machine.models import ImageJob


def _generate_plates_source() -> str:
    return inspect.getsource(plates.generate_plates)


def test_extra_jobs_are_submitted_not_just_collected(tmp_path, monkeypatch):
    """Behavioural: the extra job must appear in what the client is handed."""
    submitted: dict = {}

    class FakeClient:
        def health_check(self):
            return True

        def generate_images_batch(self, jobs, out_dir, **kw):
            submitted["filenames"] = [j.filename for j in jobs]
            submitted["overrides"] = kw.get("dest_overrides") or {}
            return [out_dir / f"{j.filename}.png" for j in jobs]

    import content_machine.pipeline as pipeline
    monkeypatch.setattr(pipeline, "get_image_client", lambda: FakeClient())
    monkeypatch.setattr(plates, "load_character_prompt_map", lambda d: {"The Stork": "a stork"})
    monkeypatch.setattr(
        plates, "build_plate_jobs",
        lambda d: [ImageJob(scene_id=-1, prompt="a stork", filename="plate_the_stork")],
    )
    monkeypatch.setattr(plates, "plate_resolution", lambda: (1024, 1024))
    monkeypatch.setattr(plates, "_read_manifest", lambda d: {})
    monkeypatch.setattr(plates, "_write_manifest", lambda d, m: None)

    thumb_dest = tmp_path / "thumbnail_raw.png"
    thumb = ImageJob(scene_id=-99, prompt="a thumbnail", filename="thumbnail")

    plates.generate_plates(tmp_path, force=True, extra=[(thumb, thumb_dest)])

    assert "thumbnail" in submitted["filenames"], (
        "the thumbnail was accepted and never submitted — this is the bug that "
        "wasted a 32 minute plate batch and failed the run one stage later"
    )
    assert "plate_the_stork" in submitted["filenames"]
    assert submitted["overrides"].get("thumbnail") == thumb_dest, (
        "the extra must render to the destination the caller gave"
    )


def test_extra_destinations_reach_the_overrides():
    src = _generate_plates_source()
    assert "overrides.update(extra_dests)" in src, (
        "extra destinations must be merged, or the extra renders to the wrong path"
    )


def test_no_local_is_computed_and_never_used():
    """The shape of the bug: two locals built from `extra`, neither ever read.

    Assigned-then-unused names are how this survived review — the code looked
    like it handled `extra` because the variables were right there.
    """
    fn = next(
        n for n in ast.parse(inspect.getsource(plates)).body
        if isinstance(n, ast.FunctionDef) and n.name == "generate_plates"
    )
    assigned: dict[str, ast.AST] = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    assigned.setdefault(t.id, node)
    loaded = {
        n.id for n in ast.walk(fn)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    dead = sorted(set(assigned) - loaded - {"_"})
    assert not dead, f"computed and never used in generate_plates: {dead}"
