from __future__ import annotations

import re
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

from content_machine.characters import (
    character_token,
    character_token_lookup,
    load_character_prompt_map,
)
from content_machine.models import (
    ImageJob,
    MotionBeat,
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


# --- text-to-video shot documents -------------------------------------------
#
# With no start frame the prompt owns the whole shot. Most of the document is
# derivable rather than authored — medium and style from style.yaml, appearance
# from the character sheets, the locks fixed, the timing computed from the clip's
# own frame count — so the LLM only decides blocking, action and audio. A model
# asked for four hundred words of prose returns four hundred unvalidatable
# words; asked for six fields it returns something that can be rejected before
# it costs half an hour of sampling.

_FORMAT_LOCK = (
    "Single continuous take, one camera position, no cuts and no shot changes."
)
_FIRST_FRAME_LOCK = (
    "The first visible frame already contains every figure below in its position. "
    "The spatial relationship is readable immediately in frame one."
)
_PHYSICS_LOCK = (
    "Real weight and momentum: bodies settle, cloth and feathers lag behind the "
    "movement that drives them, contact with the ground holds."
)
_EYES_SAFETY = (
    "Eyes stay engaged in what the figure is doing, with a natural blink now and then."
)


def style_medium(style: dict[str, Any]) -> str:
    """What the picture physically is — required by the text-to-video flow.

    A video model renders 3D CGI unless told otherwise, and naming the genre
    ("cel-shaded anime art") does not tell it. Measured: supplying this is what
    recovered the drawn look.
    """
    medium = " ".join(str(style.get("medium") or "").split()).strip()
    if not medium:
        raise RuntimeError(
            "style.yaml has no `medium`. Text-to-video needs to be told what the "
            "picture physically is (e.g. '2D hand-drawn cel animation') or it "
            "renders 3D CGI. Re-run: content-machine plan-style <project> --force"
        )
    return medium


def _style_block(style: dict[str, Any]) -> str:
    """Medium leads. Measured: with the style declared last it was ignored, and a
    short caption with the style in the middle was ignored too.

    This survives into reference-to-video unchanged. A plate fixes the cast, not
    the world — backgrounds, props and any figure without a plate still come back
    as 3D CGI unless the medium is named.
    """
    medium = style_medium(style)
    style_prompt = " ".join(str(style.get("style_prompt") or "").split()).strip()
    line = ". ".join(x.rstrip(". ") for x in (medium, style_prompt) if x)
    return f"STYLE\n{line}."


def _shot_blocks(beat: "MotionBeat", *, audio_lock: str = "") -> list[str]:
    """The blocks that do not care where identity came from.

    Shared by both documents so a change to the locks, the camera clause or the
    audio rule cannot apply to one flow and silently miss the other.

    ``audio_lock`` is appended to the audio block for engines that need more
    than "no music" — see :data:`_NO_SPEECH_LOCK`.
    """
    blocks = [f"FORMAT\n{_FORMAT_LOCK}"]

    framing = framing_clause()
    camera = ". ".join(x.rstrip(". ") for x in (beat.shot, beat.camera) if x)
    camera = f"{camera}." if camera else ""
    if camera or framing:
        blocks.append("CAMERA\n" + " ".join(x for x in (camera, framing) if x))

    action = " ".join(x for x in (beat.subject_motion, beat.hold) if x).strip()
    blocks.append(f"ACTION 0:00–{beat.seconds:.2f}\n{action} {_PHYSICS_LOCK} {_EYES_SAFETY}")

    if beat.lighting:
        blocks.append(f"LIGHTING\n{beat.lighting}")

    audio = ", ".join(x for x in (beat.ambience, beat.effects) if x)
    line = f"{audio}, no music." if audio else "No music."
    blocks.append(f"AUDIO\n{line} {audio_lock}".rstrip())
    return blocks


def build_shot_prompt(
    beat: "MotionBeat",
    *,
    style: dict[str, Any],
    characters: dict[str, str],
    fps: int = 24,
) -> str:
    """Assemble one text-to-video shot document from a planned beat.

    Built at render time rather than stored, so a change to the locks applies to
    plans already on disk — the same property ``MotionBeat.prompt`` has.
    """
    blocks: list[str] = [_style_block(style)]

    if beat.blocking:
        # Only the characters actually staged in this shot, at full descriptive
        # weight — there is no reference image to carry appearance, which
        # inverts the usual advice to keep prose off a referenced character.
        who: list[str] = []
        for fig in beat.blocking:
            sheet = sanitize_visual_text(str(characters.get(fig.character, "")).strip())
            label = fig.character or "the figure"
            who.append(f"{fig.handle} — {label}: {sheet}" if sheet else f"{fig.handle} — {label}")
        blocks.append("CHARACTERS\n" + "\n".join(who))

        blocks.append(f"FIRST FRAME\n{_FIRST_FRAME_LOCK}")
        blocks.append("BLOCKING\n" + "\n".join(f.line() for f in beat.blocking))

    blocks.extend(_shot_blocks(beat))

    del fps  # timing is expressed in seconds; frame count lives in the workflow
    return "\n\n".join(blocks)


# --- reference-to-video shot documents ---------------------------------------
#
# Same document, one substitution: identity stops being prose and becomes a
# picture. That substitution is the whole pipeline — a sheet describes a
# character well enough to draw a plausible one each time, while a plate is the
# character, and stays it for every clip in the video.

# MiniMax H3 generates speech, and generates it unprompted — it is an
# audio-video model trained on people talking. Every clip's audio is extracted
# and laid under the finished video by music_mixer.build_sfx_bed, so an invented
# voice does not stay in the clip: it arrives under the narration as a second
# person talking over it. LTX does not need this; its audio is foley in practice.
_NO_SPEECH_LOCK = (
    "Ambient sound and foley only: no speech, no voices, no singing, no crowd "
    "chatter. Narration is recorded separately and mixed over this."
)

_REF_LOCK = (
    "Each figure below is the character in the numbered reference image. Keep "
    "every figure's build, markings, colouring and wardrobe exactly as its "
    "reference shows them, in every frame of this shot."
)


class RefShot(NamedTuple):
    """A reference-to-video document and the references its tokens point at.

    Returned together on purpose. The numbering in the prompt and the order of
    the ``ref_images.ref_image_N`` inputs are one fact expressed twice, and if
    they drift the model binds the action to the wrong character with no error
    raised anywhere — the exact failure this pipeline exists to remove. The same
    holds for ``<Audio 1>`` and ``ref_audios.ref_audio_0``.
    """

    prompt: str
    plates: list[Path]
    audios: list[Path] = []


def build_ref_prompt(
    beat: "MotionBeat",
    *,
    style: dict[str, Any],
    characters: dict[str, str],
    plates: dict[str, Path],
    voice: "list[Any] | None" = None,
    fps: int = 24,
) -> RefShot:
    """Assemble one reference-to-video document and its ordered plate list.

    Figures with a plate are named by picture and carry no prose: a description
    competes with the reference it sits beside and degrades it. Figures without
    one fall back to the sheet, which is the text-to-video behaviour and the
    reason a partly-plated cast still renders.
    """
    blocks: list[str] = [_style_block(style)]
    ordered: list[Path] = []

    if beat.blocking:
        picture_of: dict[str, int] = {}
        cast: list[str] = []
        for fig in beat.blocking:
            label = fig.character or "the figure"
            plate = plates.get(fig.character) if fig.character else None
            if plate is not None:
                # A character staged twice in one shot is one picture, not two.
                if fig.character not in picture_of:
                    ordered.append(Path(plate))
                    picture_of[fig.character] = len(ordered)
                cast.append(f"{fig.handle} — {label}: <Picture {picture_of[fig.character]}>")
            else:
                sheet = sanitize_visual_text(str(characters.get(fig.character, "")).strip())
                cast.append(f"{fig.handle} — {label}: {sheet}" if sheet else f"{fig.handle} — {label}")

        header = "CAST\n" + (f"{_REF_LOCK}\n" if ordered else "")
        blocks.append(header + "\n".join(cast))

        blocks.append(f"FIRST FRAME\n{_FIRST_FRAME_LOCK}")
        blocks.append("BLOCKING\n" + "\n".join(f.line() for f in beat.blocking))

    audios: list[Path] = []
    lock = _NO_SPEECH_LOCK
    if voice:
        # One track per speaker, so two figures sharing a shot get one reference
        # each. Only handles staged in THIS shot reach here, so the model is
        # never told about a voice it cannot see a body for.
        audios = [Path(cue.track) for cue in voice]
        lock = _lip_sync_lock([cue.handle for cue in voice])

    blocks.extend(_shot_blocks(beat, audio_lock=lock))

    del fps  # timing is expressed in seconds; frame count lives in the workflow
    return RefShot(prompt="\n\n".join(blocks), plates=ordered, audios=audios)


def _lip_sync_lock(handles: list[str]) -> str:
    """Permit exactly the recorded lines, each bound to the figure who says it.

    The permissive half has to be as tight as the forbidding half. Told only
    that someone speaks, the model adds its own voices around them; told which
    audio belongs to which figure and that there is no other speech, it matches
    the mouths and leaves the rest of the track to foley.

    Each figure gets its own numbered audio for the same reason each gets its
    own picture: one shared reference for two speakers gives the model no way to
    tell who is talking, and it syncs both mouths to all of it.
    """
    lines = [
        f"{handle} speaks the line in <Audio {i}>, and {handle}'s mouth matches "
        "that audio exactly, starting and stopping where it does."
        for i, handle in enumerate(handles, start=1)
    ]
    return " ".join(lines) + (
        " Those recordings are the only speech in the shot: no other voices, no "
        "singing, no crowd chatter. Everything else is ambient sound and foley."
    )


def shot_negative(beat: "MotionBeat", base: str) -> str:
    """Per-shot negative: the base plus a duplicate guard for each figure staged.

    Measured as no lever on style — a swapped negative changed nothing — so this
    exists to stop a second copy of a character appearing, not to steer the look.
    """
    names = [f.character for f in beat.blocking if f.character]
    guards = [f"second {n.lower().removeprefix('the ').strip()}" for n in names]
    parts = [base.strip(), *guards, "duplicate character", "split screen"]
    return ", ".join(p for p in parts if p)
