from __future__ import annotations

import re
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from content_machine.characters import (
    character_token,
    character_token_lookup,
    load_character_prompt_map,
)
from content_machine.models import (
    ImageJob,
    ImageManifest,
    ImageManifestEntry,
    Scene,
    SceneManifest,
)
from content_machine.project_style import load_project_style
from content_machine.sanitize import sanitize_visual_text
from content_machine.timing import scene_image_basename


_TOKEN_RE = re.compile(r"\[([a-z0-9_]+)\]", re.IGNORECASE)


def expand_character_tokens(
    text: str,
    characters: dict[str, str],
    *,
    inline: bool = False,
    describe: "Callable[[str], str] | None" = None,
) -> tuple[str, set[str]]:
    """Replace [hare]-style tokens with the canonical character name.

    When ``inline`` is set, the first mention of each character is expanded to
    ``Name (description)`` (via ``describe``) and later mentions to the bare name,
    so identity travels with the character in the action itself. Otherwise the
    token is replaced with the name only.
    Returns (expanded_text, set of canonical names that were substituted).
    """
    if not text or not characters:
        return text, set()
    by_slug = character_token_lookup(characters)
    used: set[str] = set()

    def _replace(match: re.Match[str]) -> str:
        slug = match.group(1).lower()
        name = by_slug.get(slug)
        if not name:
            return match.group(0)
        first = name not in used
        used.add(name)
        if inline and first and describe is not None:
            desc = describe(name)
            if desc:
                return f"{name} ({desc})"
        return name

    return _TOKEN_RE.sub(_replace, text), used


def collapse_inline_sheets_to_tokens(
    text: str,
    characters: dict[str, str],
) -> str:
    """Replace ``Name (description)`` with ``[token]`` for manifest storage."""
    if not text or not characters:
        return text
    for name in sorted(characters, key=len, reverse=True):
        pattern = re.compile(
            rf"\b{re.escape(name)}\s*\([^)]*\)",
            re.IGNORECASE,
        )
        text = pattern.sub(character_token(name), text)
    return text


def refresh_baked_character_sheets(
    text: str,
    characters: dict[str, str],
) -> str:
    """Update stale ``Name (…)`` inline sheets from live YAML (legacy manifests)."""
    if not text or not characters:
        return text
    for name in sorted(characters, key=len, reverse=True):
        desc = sanitize_visual_text(characters.get(name, "").strip())
        if not desc:
            continue
        pattern = re.compile(
            rf"\b{re.escape(name)}\s*\([^)]*\)",
            re.IGNORECASE,
        )
        text = pattern.sub(f"{name} ({desc})", text)
    return text


def framing_clause() -> str:
    """The active profile's framing guidance, appended to every still prompt.

    Aspect is the one thing a profile cannot fix downstream: a 16:9 composition
    cropped to 9:16 loses its subject. Rather than replan every scene per
    profile, the same scene plan is rendered with a framing instruction, so a
    project can switch shape without a new LLM pass.
    """
    from content_machine.profiles import active_profile

    return active_profile().framing


def build_scene_prompt(
    scene: Scene,
    characters: dict[str, str] | None = None,
) -> str:
    """Return the scene's planned Z-Image positive (token-expand if still needed)."""
    prompt = " ".join(str(scene.positive_prompt or "").split()).strip()
    if not prompt:
        raise ValueError(
            f"Scene {scene.id} has empty positive_prompt. Re-run plan-scenes."
        )
    characters = characters or {}
    if not characters:
        return prompt

    def _describe(name: str) -> str:
        return sanitize_visual_text(characters.get(name, "").strip())

    if _TOKEN_RE.search(prompt):
        prompt, _ = expand_character_tokens(
            prompt, characters, inline=True, describe=_describe
        )
    else:
        prompt = refresh_baked_character_sheets(prompt, characters)
    return prompt


def _job_opts_from_style(
    style: dict[str, Any],
    *,
    scene: Scene | None = None,
) -> dict[str, Any]:
    """Render size for one still: the profile decides, a pinned style may override."""
    from content_machine.profiles import active_profile

    del scene  # scene negatives unused for turbo backends
    profile = active_profile()
    opts: dict[str, Any] = {
        "width": profile.still_width,
        "height": profile.still_height,
    }
    gen = style.get("generation") or {}
    if gen.get("width"):
        opts["width"] = int(gen["width"])
    if gen.get("height"):
        opts["height"] = int(gen["height"])
    return opts


def _project_seed(style: dict[str, Any]) -> int | None:
    """Read a pinned per-project base seed from style.yaml."""
    gen = style.get("generation") or {}
    raw = gen.get("seed", style.get("seed"))
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = raw.strip().lower()
        if raw in ("", "random", "-1", "none", "auto"):
            return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val >= 0 else None


def _scene_seed(base_seed: int, filename: str) -> int:
    """Deterministic per-scene seed from project base + filename."""
    return base_seed + zlib.crc32(filename.encode("utf-8"))


def _apply_project_seed(jobs: list[ImageJob], style: dict[str, Any]) -> list[ImageJob]:
    base = _project_seed(style)
    if base is None:
        return jobs
    seeded: list[ImageJob] = []
    for job in jobs:
        if job.seed is None:
            job = job.model_copy(update={"seed": _scene_seed(base, job.filename)})
        seeded.append(job)
    return seeded


MOTION_MODE = "scene"


def _with_framing(prompt: str) -> str:
    clause = framing_clause()
    return f"{prompt} {clause}".strip() if clause else prompt


def build_image_jobs(
    project_dir: Path,
    manifest: SceneManifest,
    **_ignored: Any,
) -> list[ImageJob]:
    """One ImageJob per scene — positive comes from plan-scenes."""
    style = load_project_style(project_dir)
    characters = load_character_prompt_map(project_dir)
    jobs: list[ImageJob] = []
    for scene in manifest.scenes:
        job_opts = _job_opts_from_style(style, scene=scene)
        jobs.append(
            ImageJob(
                scene_id=scene.id,
                prompt=_with_framing(build_scene_prompt(scene, characters)),
                filename=scene_image_basename(scene.id),
                start=scene.start,
                end=scene.end,
                **job_opts,
            )
        )
    return _apply_project_seed(jobs, style)


def write_image_manifest(
    project_dir: Path,
    motion_mode: str,
    jobs: list[ImageJob],
    paths: list[Path],
) -> ImageManifest:
    entries: list[ImageManifestEntry] = []
    for job, path in zip(jobs, paths):
        entries.append(
            ImageManifestEntry(
                start=job.start,
                end=job.end,
                filename=path.name,
                scene_id=job.scene_id,
                beat_id=job.beat_id,
                motion_mode=motion_mode,
            )
        )
    manifest = ImageManifest(motion_mode=motion_mode, images=entries)
    out = project_dir / "image_manifests" / f"{motion_mode}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(manifest.model_dump_json(indent=2))
    return manifest


def load_image_manifest(project_dir: Path, motion_mode: str) -> ImageManifest | None:
    path = project_dir / "image_manifests" / f"{motion_mode}.json"
    if not path.exists():
        return None
    return ImageManifest.model_validate_json(path.read_text())


def normalize_image_query(query: str) -> str:
    q = query.strip()
    if q.lower().endswith(".png"):
        q = q[:-4]
    return q


def select_job(jobs: list[ImageJob], query: str) -> ImageJob:
    """Resolve a job by 1-based ``#index`` (or bare integer) or by filename prefix."""
    if not jobs:
        raise ValueError("No image jobs available for this project.")
    q = query.strip()
    idx_str = q[1:] if q.startswith("#") else q
    if idx_str.isdigit():
        idx = int(idx_str)
        if 1 <= idx <= len(jobs):
            return jobs[idx - 1]
        raise ValueError(
            f"Scene index {idx} out of range (1..{len(jobs)}). Run list-scenes to see them."
        )
    return find_job_by_filename(jobs, query)


def find_job_by_filename(jobs: list[ImageJob], query: str) -> ImageJob:
    q = normalize_image_query(query)
    exact = [j for j in jobs if j.filename == q]
    if len(exact) == 1:
        return exact[0]
    prefix = [j for j in jobs if j.filename.startswith(q)]
    if len(prefix) == 1:
        return prefix[0]
    if len(prefix) > 1:
        names = ", ".join(j.filename for j in prefix[:5])
        raise ValueError(f"Ambiguous image name {query!r}; matches: {names}")
    contains = [j for j in jobs if q in j.filename]
    if len(contains) == 1:
        return contains[0]
    if not jobs:
        raise ValueError("No image jobs available for this project.")
    available = ", ".join(j.filename for j in jobs[:8])
    raise ValueError(f"No image job matches {query!r}. Examples: {available}")


def update_image_manifest_entry(
    project_dir: Path,
    motion_mode: str,
    job: ImageJob,
    path: Path,
) -> None:
    manifest = load_image_manifest(project_dir, motion_mode)
    if manifest is None:
        return
    for entry in manifest.images:
        if entry.scene_id == job.scene_id and entry.beat_id == job.beat_id:
            entry.filename = path.name
            break
    out = project_dir / "image_manifests" / f"{motion_mode}.json"
    out.write_text(manifest.model_dump_json(indent=2))
