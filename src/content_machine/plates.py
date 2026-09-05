"""Character reference plates for the reference-to-video pipeline.

A plate is one image per character that *every* ref2v clip conditions on. That
is the whole difference between pipeline 2 and pipeline 3: image-to-video holds
identity in a start frame and loses it a little with every clip, while
reference-to-video holds it in a plate that never changes.

Three rules here were measured, not assumed:

**The plate must be clean.** Any set dressing in the plate bleeds into every
shot that references it — a character photographed in a kitchen drags that
kitchen into the forest scene. A plate on an empty neutral field does not. This
is the single most important property of the file and is why the prompt spends
as many words on what is *not* in the frame as on the character.

**The medium leads.** With the style named late (or named as a genre rather than
a physical medium) the model returns 3D CGI and ignores it. Same finding as the
text-to-video shot document; see :func:`prompt_builder.style_medium`.

**Plates are not profile-scoped.** A plate answers "who is this", not "how is
this shot framed", so one plate serves both the landscape and shorts runs. They
deliberately do not go through ``scoped_artifact_dir`` and deliberately do not
pick up the profile's framing clause — a 9:16 staging instruction on a reference
image would bias the composition of every clip that uses it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from content_machine import paths
from content_machine.characters import load_character_prompt_map
from content_machine.config import load_config
from content_machine.models import ImageJob
from content_machine.project_style import load_project_style

# Private, but importing it is the point: plates must be seeded exactly the way
# scene stills are, so a pinned project seed reproduces both.
from content_machine.prompt_builder import _apply_project_seed, style_medium
from content_machine.sanitize import sanitize_visual_text
from content_machine.timing import slugify

# Fallbacks matching config/default.yaml, so the module works on a config that
# predates the character_plates block.
_DEFAULTS: dict[str, Any] = {
    "resolution": "1024x1024",
    "background": (
        "against a completely empty, flat, evenly lit neutral grey backdrop"
    ),
    # Anatomy-neutral on purpose: this cast is birds. "arms at their sides" is a
    # human instruction and either confuses a non-human character or grows one a
    # pair of arms.
    "pose": (
        "standing at full height in a relaxed, neutral pose, facing the viewer "
        "directly, with the whole silhouette clearly readable"
    ),
    "framing": (
        "the entire figure from head to feet, centred in frame with even clearance on "
        "all sides"
    ),
    # Phrased positively on purpose. This pipeline strips negation clauses out of
    # every positive prompt (see sanitize.sanitize_visual_text) because naming a
    # thing to exclude tends to summon it. So the clean plate is described as an
    # emptiness that IS there, not as a list of things that are not.
    "locks": (
        "The figure stands alone in an otherwise empty frame, plain unbroken grey "
        "filling the background from edge to edge. Flat, even, neutral studio lighting."
    ),
}


def plate_cfg() -> dict[str, Any]:
    cfg = dict(_DEFAULTS)
    cfg.update(load_config().get("character_plates") or {})
    return cfg


def plates_dir(project_dir: Path) -> Path:
    return paths.plates_dir(project_dir)


def plate_path(project_dir: Path, name: str) -> Path:
    return paths.plate(project_dir, slugify(name))


def plate_manifest_path(project_dir: Path) -> Path:
    return paths.plates_manifest(project_dir)


def plate_resolution() -> tuple[int, int]:
    """Square by default, and independent of the output profile.

    A square plate resizes cleanly into either a 16:9 or a 9:16 render, and a
    full-figure subject fits it without the crop that a landscape plate would
    force on a standing character.
    """
    raw = str(plate_cfg()["resolution"]).lower().strip()
    try:
        w, h = (int(part) for part in raw.split("x", 1))
    except ValueError as exc:  # pragma: no cover - config typo
        raise RuntimeError(
            f"character_plates.resolution must look like 1024x1024, got {raw!r}"
        ) from exc
    return w, h


def build_plate_prompt(description: str, style: dict[str, Any]) -> str:
    """Compose one plate prompt: medium, then identity, then the clean-plate locks.

    Order matters — the medium has to lead or the picture comes back 3D.
    """
    cfg = plate_cfg()
    medium = style_medium(style)
    if not medium.endswith("."):
        medium += "."

    sheet = sanitize_visual_text(str(description or "").strip())
    if not sheet:
        raise RuntimeError(
            "Character has an empty description; a plate generated from nothing "
            "will not lock anything. Fix characters/*.yaml or re-run plan-characters."
        )
    if not sheet.endswith("."):
        sheet += "."

    style_prompt = " ".join(str(style.get("style_prompt") or "").split()).strip()
    if style_prompt and not style_prompt.endswith("."):
        style_prompt += "."

    parts = [
        medium,
        style_prompt,
        "Character reference sheet.",
        sheet,
        f"Showing {cfg['framing']},",
        f"{cfg['pose']},",
        f"{cfg['background']}.",
        str(cfg["locks"]).strip(),
    ]
    return " ".join(part for part in parts if part).strip()


def plate_signature(prompt: str, width: int, height: int) -> str:
    """Identifies the inputs that decide the picture.

    A re-planned character sheet changes the prompt and must invalidate the
    plate; re-running with the same sheet must not.
    """
    payload = json.dumps([prompt, width, height], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def build_plate_jobs(project_dir: Path) -> list[ImageJob]:
    """One job per character in ``characters/*.yaml``, in stable name order."""
    project_dir = Path(project_dir)
    style = load_project_style(project_dir)
    characters = load_character_prompt_map(project_dir)
    width, height = plate_resolution()

    jobs: list[ImageJob] = []
    for index, name in enumerate(sorted(characters)):
        jobs.append(
            ImageJob(
                # Negative ids mark "not a scene". Plates share the batch client
                # with scene stills, and a plate must never be mistaken for
                # scene 0 in a log line or a manifest.
                scene_id=-(index + 1),
                prompt=build_plate_prompt(characters[name], style),
                filename=f"plate_{slugify(name)}",
                width=width,
                height=height,
            )
        )
    return _apply_project_seed(jobs, style)


def _read_manifest(project_dir: Path) -> dict[str, Any]:
    path = plate_manifest_path(project_dir)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_manifest(project_dir: Path, entries: dict[str, Any]) -> None:
    path = plate_manifest_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2, sort_keys=True))


def plate_is_current(project_dir: Path, name: str, signature: str) -> bool:
    """True when a plate exists on disk *and* was made from the current sheet."""
    if not plate_path(project_dir, name).exists():
        return False
    entry = _read_manifest(project_dir).get(slugify(name))
    return bool(entry) and entry.get("signature") == signature


def plate_is_unmanaged(project_dir: Path, name: str) -> bool:
    """A plate file this module did not write and cannot vouch for.

    Hand-made plates predate this code — the ones used to prove the clean-plate
    rule were produced by hand. They are working assets, so the default is to
    adopt them rather than silently overwrite them with a generated plate whose
    only advantage is that we know where it came from. ``--force`` still wins.
    """
    if not plate_path(project_dir, name).exists():
        return False
    return slugify(name) not in _read_manifest(project_dir)


def load_plate_map(project_dir: Path) -> dict[str, Path]:
    """Character name → plate file, for the plates that actually exist.

    The ref2v client reads this to decide which figures can be bound to a
    ``<Picture N>`` reference and which must fall back to sheet prose.
    """
    project_dir = Path(project_dir)
    found: dict[str, Path] = {}
    for name in load_character_prompt_map(project_dir):
        path = plate_path(project_dir, name)
        if path.exists():
            found[name] = path
    return found


def missing_plates(project_dir: Path, names: list[str] | None = None) -> list[str]:
    """Characters with no plate on disk, in stable order."""
    project_dir = Path(project_dir)
    wanted = names if names is not None else sorted(load_character_prompt_map(project_dir))
    have = load_plate_map(project_dir)
    return [name for name in wanted if name not in have]


def generate_plates(
    project_dir: Path,
    force: bool = False,
    only: str | None = None,
    extra: "list[tuple[ImageJob, Path]] | None" = None,
) -> dict[str, Path]:
    """Render one clean plate per character into ``render/plates/``.

    Reuses the scene-still batch client, so the CLIP → diffusion → VAE phase
    split and its per-phase resume apply here unchanged.

    ``extra`` is other image work to put through the SAME batch — the thumbnail,
    in a full run. Batching is the whole point of the phase split: one model
    load for everything, rather than one per stage. Two calls to this on a cold
    run load the image backend twice for no reason.
    """
    from content_machine.pipeline import get_image_client

    project_dir = Path(project_dir)
    characters = load_character_prompt_map(project_dir)
    if not characters:
        raise RuntimeError(
            f"No character sheets in {paths.characters_dir(project_dir)}. "
            "Run: content-machine plan-characters <project>"
        )

    jobs = build_plate_jobs(project_dir)
    names_by_file = {
        f"plate_{slugify(name)}": name for name in characters
    }

    # Places ride the same batch as people: one model load for both, and a
    # background that is held still the way a face is.
    from content_machine.locations import (
        build_location_jobs,
        location_path,
        load_story_locations,
    )

    place_jobs = build_location_jobs(project_dir)
    places_by_file = {
        f"place_{slugify(name)}": name for name in load_story_locations(project_dir)
    }

    if only:
        # --only names one character. Places are not characters, and rendering
        # every one of them alongside is not what was asked for.
        place_jobs = []
        wanted = slugify(only)
        jobs = [job for job in jobs if job.filename == f"plate_{wanted}"]
        if not jobs:
            known = ", ".join(sorted(characters)) or "none"
            raise RuntimeError(f"No character named {only!r}. Known: {known}")

    width, height = plate_resolution()
    manifest = _read_manifest(project_dir)

    # A location plate is stale on the same terms as a character plate.
    for job in place_jobs:
        name = places_by_file.get(job.filename)
        if name is None:
            continue
        dest = location_path(project_dir, name)
        signature = plate_signature(job.prompt, width, height)
        if force or not dest.exists() or manifest.get(job.filename, {}).get(
            "signature"
        ) != signature:
            extra = list(extra or []) + [(job, dest)]
            manifest[job.filename] = {
                "name": name,
                "file": dest.name,
                "signature": signature,
                "width": width,
                "height": height,
            }

    stale: list[ImageJob] = []
    fresh: dict[str, Path] = {}
    adopted: list[str] = []
    for job in jobs:
        name = names_by_file[job.filename]
        signature = plate_signature(job.prompt, width, height)
        if force:
            stale.append(job)
        elif plate_is_current(project_dir, name, signature):
            fresh[name] = plate_path(project_dir, name)
        elif plate_is_unmanaged(project_dir, name):
            adopted.append(name)
            fresh[name] = plate_path(project_dir, name)
        else:
            stale.append(job)

    if fresh and not adopted:
        print(f"Skipping {len(fresh)} plate(s) already current", flush=True)
    if adopted:
        print(
            f"Keeping {len(adopted)} existing plate(s) not made by this command "
            f"({', '.join(sorted(adopted))}). Use --force to replace them.",
            flush=True,
        )

    out_dir = plates_dir(project_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_jobs = [job for job, _ in (extra or [])]
    extra_dests = {job.filename: dest for job, dest in (extra or [])}
    if extra_jobs and not stale:
        # Nothing to re-plate, but the caller still has work; run it anyway so
        # the batch is not silently dropped.
        stale = []

    if stale or extra_jobs:
        client = get_image_client()
        if not client.health_check():
            raise RuntimeError(
                "ComfyUI is not reachable. Start ComfyUI before generate-plates."
            )
        overrides = {
            job.filename: plate_path(project_dir, names_by_file[job.filename])
            for job in stale
        }
        # The caller's work goes through the SAME batch — that is the whole
        # point of `extra`. It used to be collected here and then left out of
        # the submission, so the stage announced "plates + thumbnail (one image
        # batch)", rendered the plates, silently dropped the thumbnail, and
        # failed a stage later on a file that was never asked for.
        overrides.update(extra_dests)
        batch = list(stale) + extra_jobs
        print(
            f"Generating {len(stale)} character plate(s)"
            + (f" + {len(extra_jobs)} extra image(s)" if extra_jobs else "")
            + "...",
            flush=True,
        )
        produced = client.generate_images_batch(
            batch,
            out_dir,
            force=True,  # staleness is decided above, by signature, not by mtime
            project_dir=project_dir,
            dest_overrides=overrides,
        )
        for job, path in zip(batch, produced):
            name = names_by_file.get(job.filename)
            if name is None:
                continue  # an extra: the caller owns it, it is not a plate
            fresh[name] = path
            manifest[slugify(name)] = {
                "name": name,
                "file": path.name,
                "signature": plate_signature(job.prompt, width, height),
                "width": width,
                "height": height,
            }
        _write_manifest(project_dir, manifest)

    return {name: fresh[name] for name in sorted(fresh)}
