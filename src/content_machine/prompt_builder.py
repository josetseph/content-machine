from __future__ import annotations

import re
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

from content_machine import paths
from content_machine.characters import (
    character_token,
    character_token_lookup,
    load_character_prompt_map,
)
from content_machine.timing import slugify
from content_machine.config import load_config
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
    """Return the scene's planned six-part positive (token-expand if still needed)."""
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


_BAKED_ASPECT = re.compile(
    r"\s*,?\s*\b(?:in\s+)?\d{1,2}\s*:\s*\d{1,2}\b(?:\s+(?:aspect|frame|ratio|format))?",
    re.IGNORECASE,
)


def strip_baked_aspect(prompt: str) -> str:
    """Remove an aspect ratio a scene prompt states for itself.

    The profile appends the shape it is rendering, so a ratio in the scene text
    is a second answer to the same question — and on a plan written for the
    other profile it is the wrong one. Plans predating this carry "Medium wide
    16:9 shot"; stripping it lets one scene plan render at either shape, which
    is what framing_clause was always for.
    """
    return " ".join(_BAKED_ASPECT.sub("", prompt).split())


def _with_framing(prompt: str) -> str:
    prompt = strip_baked_aspect(prompt)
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
    out = paths.image_manifest(project_dir, motion_mode)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(manifest.model_dump_json(indent=2))
    return manifest


def load_image_manifest(project_dir: Path, motion_mode: str) -> ImageManifest | None:
    path = paths.image_manifest(project_dir, motion_mode)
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
    out = paths.image_manifest(project_dir, motion_mode)
    out.write_text(manifest.model_dump_json(indent=2))


# --- shot documents -------------------------------------------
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
# Every H3 guide closes on negatives — "no text, no logos, no extra people" —
# on the reasoning that the constraints protect the frame as much as the
# direction fills it. These are the artefacts that survive into a finished
# video rather than merely looking wrong in a frame: captions are burned in
# later at a known size and position, so any lettering the model invents is
# competing with them; and a watermark cannot be graded out.
#
# Distinct from the negation ban in `subject_motion`. That forbids the model
# describing an action as something not happening, because naming it makes it
# likelier. This is our own closing constraint, in the place the guides put it.
_ARTEFACT_BAN = (
    "No on-screen text, subtitles, captions, watermark, logo or signature. "
    "No split screen, inset or picture-in-picture."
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
# person talking over it.
# This forbade speech in the AUDIO and said nothing about the picture, so the
# model dutifully produced a silent clip of a bird visibly talking. The shot ran
# under "The Stork begged the Farmer to let him go" — narrator text, no line —
# and the beak opened three seconds before any voice was heard.
_NO_SPEECH_LOCK = (
    "Ambient sound and foley only: no speech, no voices, no singing, no crowd "
    "chatter. Narration is recorded separately and mixed over this. Nobody here "
    "is speaking either: every mouth and beak stays closed and still, with no "
    "lip movement and no mid-word expressions, whatever the narration describes."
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


# Lens character, chosen from the shot type rather than asked for. The guidance
# is explicit that a model "responds better to observable lens results than to
# camera metadata" — millimetres and f-stops are weak control, while a diagonal
# field of view, a camera distance and the visible outcome are strong. Derived
# here rather than planned, because it is a lookup and an LLM asked for it would
# sometimes answer "85mm".
_OPTICS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("close", "closeup", "close-up", "tight"),
        "18\u00b0 diagonal field of view, classic telephoto character, camera 6 to 8 m "
        "away. Close framing achieved through lens reach, not physical proximity. "
        "Strong background compression, razor focus on the eyes, background melting "
        "into soft bokeh.",
    ),
    (
        ("medium close", "mid", "medium", "portrait", "over-the-shoulder"),
        "29\u00b0 diagonal field of view, short telephoto portrait character, camera 4 "
        "to 6 m away. Subject razor-sharp and popping from the environment, "
        "background compressed and softly dissolved behind them.",
    ),
    (
        ("wide", "two-shot", "establishing", "full"),
        "47\u00b0 diagonal field of view, standard normal lens character, camera 3 to "
        "5 m away, natural human-eye perspective. No obvious distortion, natural "
        "proportions, background readable but not exaggerated.",
    ),
    (
        ("very wide", "extreme wide", "landscape", "vista", "environmental"),
        "84\u00b0 diagonal field of view, classic wide-angle character, camera 1 to "
        "1.5 m from the nearest subject. Foreground presence larger and closer, "
        "environment visible to the frame edges, deep readable space, straight lines "
        "rectilinear with no fisheye curve.",
    ),
)


# Drawn media have no lens. Describing one — bokeh, razor focus, background
# "softly dissolved" — is the failure H3's anime guidance names outright:
# cinematic language pulls the render toward a 3D hybrid with photographic
# depth of field. Anime backgrounds are painted with less detail, not blurred.
_DRAWN_OPTICS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("close", "closeup", "close-up", "tight"),
        "Close framing on the face, filling much of the frame. The background "
        "is painted with less detail than the figure but stays in focus — no "
        "lens blur, no bokeh, no photographic depth of field.",
    ),
    (
        ("medium close", "mid", "medium", "portrait", "over-the-shoulder"),
        "Medium framing from about the waist up. Figures are drawn with "
        "cleaner, heavier linework than the painted background, which stays "
        "in focus — no lens blur and no photographic depth of field.",
    ),
    (
        ("wide", "two-shot", "establishing", "full"),
        "Wide framing with the full figures and the ground they stand on. "
        "Natural proportions, the painted background readable across the "
        "frame and in focus throughout — no lens blur.",
    ),
    (
        ("very wide", "extreme wide", "landscape", "vista", "environmental"),
        "Very wide framing with the figures small in a painted landscape. "
        "Everything in focus, depth carried by layered background detail "
        "rather than by any lens effect.",
    ),
)


def _is_drawn(style: "dict[str, Any] | None" = None) -> bool:
    """True for media that are drawn rather than photographed."""
    fam = str((style or {}).get("family") or "").strip().lower()
    if fam:
        return fam in {"illustrative", "graphic", "stylised", "stylized"}
    medium = str((style or {}).get("medium") or "").lower()
    return any(
        w in medium
        for w in ("animation", "cel", "illustration", "drawn", "comic", "ink",
                  "vector", "painted", "cartoon")
    )


def optics_for(shot: str, style: "dict[str, Any] | None" = None) -> str:
    """The lens description for a shot type, as an observable outcome.

    Falls back to the standard normal: a shot that names no framing is almost
    always a plain one, and 47\u00b0 is the least opinionated answer.
    """
    table = _DRAWN_OPTICS if _is_drawn(style) else _OPTICS
    text = " ".join(str(shot or "").lower().split())
    best: tuple[int, str] | None = None
    for keys, block in table:
        for key in keys:
            if key in text and (best is None or len(key) > best[0]):
                best = (len(key), block)
    return best[1] if best else table[2][1]


def identity_anchor(sheet: str, limit: int = 200) -> str:
    """A few named details, not a description.

    MiniMax asks for identity to be reinforced by repeating "a few recognizable
    details" per shot, which is not the same as pasting the character sheet:
    long prose beside a reference image competes with it. The sheets are written
    with a pinned marking in them, so the opening clause plus that marking carry
    the identity in a phrase rather than a paragraph.
    """
    text = " ".join(str(sheet or "").split())
    if not text:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    picked = [sentences[0]] if sentences else []
    for sentence in sentences[1:]:
        if "anchor" in sentence.lower() or "marking" in sentence.lower():
            picked.append(sentence)
            break
    out = " ".join(picked).strip()
    return out if len(out) <= limit else out[: limit - 1].rsplit(" ", 1)[0] + "."


def dialogue_onset_clause(onset: float, ends: float = 0.0, who: str = "") -> str:
    """How to tell the model when this line starts, and when it is over.

    When the line starts is a fact about this clip, not a constant. Every cue
    used to assert "begins within the first 0.3 seconds"; on a finished run that
    was false for two of six speaking beats, one starting 1.58s in and another
    2.16s. The model got that sentence alongside a reference track silent for
    the whole of that opening — instruction and audio disagreeing about when the
    mouth should move.

    The end matters for a second reason. Clip length is rounded UP onto
    MiniMax's frame grid, so a 3.88s beat is rendered as 4.46s and the timeline
    shows the first 87% of it. That leftover is invisible for ordinary motion,
    which is why it is trimmed at the cut — but a model that paces a line to
    fill the clip it was given puts the mouth behind the sound for the whole
    shot, and the part that is cut is the part where it would have caught up.
    Naming the moment the line ends is what stops it stretching.
    """
    # Every timing statement names whose mouth it governs. Unowned — "the lips
    # stay closed for the first 3.5 seconds" — reads fine in a one-speaker shot
    # and is ambiguous in a two-speaker one, where the model is handed A's
    # timing and then B's, both about "the lips". A mouth started moving before
    # its own audio.
    lips = f"{who}'s lips" if who else "The lips"
    subject = who if who else "the line"
    if onset < 0.3:
        opening = f"{subject} begins the line within the first 0.3 seconds of the shot"
    else:
        opening = (
            f"{lips} stay closed and still for the first {onset:.1f} seconds, "
            f"then {subject} begins the line {onset:.1f} seconds into the shot"
        )
    if ends > onset:
        opening += (
            f", is finished speaking by {ends:.1f} seconds, and {lips} are "
            f"closed and still from then to the end of the shot"
        )
    return opening


def canonical_character(name: str, known: "dict[str, Any] | set[str]") -> str:
    """Match a blocking name to a known character, tolerating the spelling.

    The blocking rules ask for the canonical name; across one 13-beat plan the
    model returned "The Stork", "the stork", "the_stork" and "the Stork" for the
    same bird. Both the plate lookup and the character-sheet lookup were exact
    dict gets, so every non-canonical spelling lost the plate AND the prose —
    the model was told nothing whatsoever about that figure and drew whoever it
    liked. One 13-beat run reported eight unplated variants of three characters,
    and the Farmer changed age, build and costume between shots.

    Matching on the slug rather than the string is what the rest of the codebase
    already does to turn a name into a filename, so the two agree by
    construction.
    """
    if not name:
        return ""
    if name in known:
        return name
    want = slugify(name)
    for candidate in known:
        if slugify(candidate) == want:
            return candidate
    return name



def _sentence_case(text: str) -> str:
    """Capitalise and terminate a fragment the model wrote as a clause."""
    text = " ".join(str(text or "").split()).strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?" else text + "."


def _fills_the_frame() -> str:
    """State the shape, and that the picture occupies all of it.

    A model given no aspect will sometimes compose for a different one and pad
    the difference with black. Naming the ratio is not enough on its own: the
    bars ARE a composition it can choose, so they have to be ruled out by name.
    """
    from content_machine.profiles import active_profile

    shape = str(getattr(active_profile(), "aspect", "") or "").strip()
    named = f"a {shape} frame" if shape else "the frame"
    return (
        f"The picture fills {named} completely, edge to edge. No black bars, "
        "no letterboxing or pillarboxing, no border, and no frame-within-the-"
        "frame."
    )

def build_ref_prompt(
    beat: "MotionBeat",
    *,
    style: dict[str, Any],
    characters: dict[str, str],
    plates: dict[str, Path],
    voice: "list[Any] | None" = None,
    fps: int = 24,
    locations: "dict[str, Path] | None" = None,
) -> RefShot:
    """Assemble one reference-to-video document and its ordered reference list.

    Follows the structure MiniMax documents rather than one of our own: every
    reference is given an explicit role, the action is written in playback
    order, dialogue is written out verbatim against a speaker id, and ambient
    sound is separated from score. The previous version did none of that — it
    named pictures without saying what they defined, described the action as one
    block, and passed dialogue as audio alone, which is the documented way to
    get a mouth that moves at the wrong time.
    """
    ordered: list[Path] = []
    audios: list[Path] = []
    blocks: list[str] = []

    # The place goes in FIRST, so <Picture 1> is the world and the cast follow
    # into it. A background carried only in prose is re-invented every shot —
    # one run cut between a forest and a street inside a single scene.
    place_name = canonical_character(beat.location or "", locations or {})
    place_plate = (locations or {}).get(place_name) if place_name else None
    if place_plate is not None:
        ordered.append(Path(place_plate))

    # Read before the cast block, which mentions it when there is one.
    world = " ".join(str(getattr(beat, "world", "") or "").split()).strip()
    describe_plated = bool(
        ((load_config().get("video") or {}).get("motion") or {})
        .get("describe_plated_characters", False)
    )

    # --- who is who, and what each reference is for -------------------------
    picture_of: dict[str, int] = {}
    speaker_of: dict[str, str] = {}
    subjects: list[str] = []
    for fig in beat.blocking:
        # Resolve the model's spelling to the name the plates and sheets are
        # keyed by, before anything is looked up with it.
        who = canonical_character(fig.character or "", characters)
        label = who or "the figure"
        speaker_of[fig.handle] = f"S{len(speaker_of) + 1}"
        anchor = identity_anchor(sanitize_visual_text(str(characters.get(who, ""))))
        plate = plates.get(who) if who else None
        if plate is None and who:
            plate = plates.get(canonical_character(who, plates))
        if plate is not None:
            if who not in picture_of:
                ordered.append(Path(plate))
                picture_of[who] = len(ordered)  # 1-based; the place may be #1
            n = picture_of[who]
            held = " ".join(str(getattr(fig, "anchor", "") or "").split())
            state = f" {held[:1].upper()}{held[1:]}." if held else ""
            role = (
                f"<Picture {n}> is {label} ({speaker_of[fig.handle]}) — the only "
                "source for their face, body, proportions, markings, clothing "
                "and stance. Match it exactly."
            )
            # The sheet prose is redundant beside the plate, and every guide for
            # this class of model says so in the same terms: MiniMax's own —
            # "avoid re-describing the source image, which already establishes
            # appearance, clothing, and environment; spend those words on
            # movement instead" — and Alter's, which lists describing a
            # referenced character among its five beginner mistakes, because
            # "describing it on top creates conflicts that distort the result".
            # Kept behind a flag because it is a claim about H3 we have not
            # measured ourselves, and reverting has to be one line.
            if describe_plated and anchor:
                role = (
                    f"<Picture {n}> defines {label} ({speaker_of[fig.handle]}): "
                    f"{anchor} 100% matches the reference — it is the source of "
                    "truth for face, body, proportions, markings, what it wears "
                    "(including wearing nothing) and whether it stands on two "
                    "legs or four."
                )
            subjects.append(role + state)
        elif anchor:
            subjects.append(f"{label} ({speaker_of[fig.handle]}): {anchor}")
    if subjects:
        # The cast list has to be exclusive, not just enumerated. Saying where
        # two figures stand does not say that two figures are all there is, and
        # a run put a third, half-cropped man behind the kneeling traveller.
        # The scene planner had written "ONLY these two characters, no extras" —
        # in the Constraints block, which _staging drops before the motion
        # planner ever sees it. So the exclusion is rebuilt here from the
        # blocking itself, where it cannot be lost or contradicted.
        count = len(picture_of) or len(beat.blocking)
        closing = (
            "This is the only figure in the shot."
            if count == 1
            else f"These {count} figures are the entire cast of this shot."
        ) + (
            " No other person appears — no bystander, no passer-by, no partial "
            "body at the edge of frame."
        )
        if world:
            closing += (
                " The only other thing in shot is what ALSO IN FRAME describes."
            )
        blocks.append("SUBJECTS\n" + "\n".join(subjects) + "\n" + closing)

    if place_plate is not None:
        blocks.append(
            "SETTING\n"
            f"<Picture 1> is the place this shot happens: {place_name}. It is "
            "the same place in every shot set there, so match its ground, "
            "vegetation, structures, materials and time of day exactly. It is "
            "shown empty; the figures above are placed into it."
        )

    # What is in the shot that is neither cast nor permanent scenery. The plate
    # holds the place and `blocking` holds the lettered figures, so without
    # this there is nowhere to say "and a mob is coming up the road" — and a
    # shot staged around an approaching crowd rendered an empty road.
    if world:
        blocks.append(
            "ALSO IN FRAME\n"
            f"{_sentence_case(world)} This is part of the picture, not "
            "background information: draw it where it is described."
        )

    # --- the shot, in the order it plays ------------------------------------
    def _sentence(text: str) -> str:
        text = " ".join(str(text or "").split()).strip()
        return text if not text or text[-1] in ".!?" else text + "."

    # Every other part of this document is a labelled block with one job.
    # DESCRIPTION was the exception: style, continuity, staging, optics, camera,
    # lighting, action, hold, dialogue, physics and take discipline, run
    # together with full stops into one paragraph. Splitting it costs nothing
    # and lets each instruction be found.
    blocks.append("STYLE\n" + _style_block(style).split("\n", 1)[1])

    if beat.continuity:
        blocks.append(
            "ALREADY TRUE AS THIS SHOT OPENS\n"
            + _sentence(beat.continuity)
        )

    if beat.blocking:
        blocks.append(
            "STAGING\nThe first frame already contains every figure, in "
            "position: "
            + " ".join(_sentence(f.line()) for f in beat.blocking)
        )

    # The beat names the shape it was planned for; the profile appends the one
    # being rendered. Six of thirteen beats said "9:16" here.
    camera = ". ".join(
        strip_baked_aspect(x).rstrip(". ")
        for x in (beat.shot, beat.camera)
        if x
    )
    framing = framing_clause()
    lens: list[str] = [optics_for(beat.shot, style)]
    if camera or framing:
        lens.append(" ".join(x for x in (f"{camera}." if camera else "", framing) if x))
    # Nothing used to state the output shape. The landscape profile's framing
    # clause was an empty string, so a 16:9 render was given no shape at all —
    # and one clip came back as a square picture with 268px of hard black down
    # each side, which reads as a 4:3 shot dropped into a widescreen video.
    lens.append(_fills_the_frame())
    blocks.append("CAMERA\n" + " ".join(x for x in lens if x))

    if beat.lighting:
        blocks.append("LIGHTING\n" + _sentence(beat.lighting))

    action = beat.subject_motion.strip()
    for handle, sid in speaker_of.items():
        action = re.sub(rf"\b{re.escape(handle)}\b", f"{handle} ({sid})", action, count=1)
    played = [_sentence(f"Over {beat.seconds:.2f} seconds: {action}")]
    if beat.hold:
        played.append(_sentence(f"Unchanged throughout: {beat.hold}"))
    blocks.append("ACTION\n" + " ".join(played))

    if voice:
        spoken_lines: list[str] = []
        # Playback order, not blocking order. One shot listed A before B while
        # B spoke first, 3.4s before A opened his mouth.
        voice = sorted(voice, key=lambda c: float(getattr(c, "start", 0.0) or 0.0))
        solo = len(voice) == 1
        for i, cue in enumerate(voice, start=1):
            audios.append(Path(cue.track))
            sid = speaker_of.get(cue.handle, f"S{i}")
            line = " ".join(str(getattr(cue, "line", "") or "").split()).strip(' "')
            spoken = f" <d>[English] {line}</d>" if line else ""
            when = dialogue_onset_clause(
                float(getattr(cue, "start", 0.0) or 0.0),
                float(getattr(cue, "ends", 0.0) or 0.0),
                who=cue.handle,
            )
            # "It is the only thing said in this shot" was emitted once per
            # cue, so a two-speaker shot asserted it of both lines and then
            # added that everyone else listens in silence. The model was told
            # B was silent while B was handed a line, and the wrong mouth moved.
            owns = (
                "It is the only thing said in this shot:"
                if solo
                else "That is their only line here, and no one else speaks it:"
            )
            spoken_lines.append(
                f"{cue.handle} ({sid}) speaks with natural lip movement, matching "
                f"<Audio {i}> in timbre and pace. {when}. {owns}{spoken}"
            )
        # Lips still when not speaking, and no invented voices. Both are in the
        # guidance verbatim, and both are failures we have seen: a mouth moving
        # through a whole clip for one short line, and speech from figures who
        # were never given any.
        spoken_lines.append(
            "Every other figure listens in silence with still lips, and no "
            "offscreen or additional voice is heard."
            if solo
            else "Those are the only lines in this shot and they are spoken in "
            "that order. Each figure's lips move only for their own line and "
            "stay closed and still while the other speaks. No one else speaks, "
            "and no offscreen or additional voice is heard."
        )
        blocks.append("DIALOGUE\n" + " ".join(spoken_lines))
    else:
        blocks.append("DIALOGUE\n" + _NO_SPEECH_LOCK)

    blocks.append(
        "CONSTRAINTS\n"
        + " ".join((_PHYSICS_LOCK, _EYES_SAFETY, _FORMAT_LOCK, _ARTEFACT_BAN))
    )


    ambient = ", ".join(x for x in (beat.ambience, beat.effects) if x)
    blocks.append(f"SOUNDSCAPE\n{ambient}." if ambient else "SOUNDSCAPE\nRoom tone only.")
    # Scored separately and mixed under the finished video; asking for music here
    # produces a second, unrelated piece fighting it.
    blocks.append("MUSIC\nN/A")

    del fps  # timing is expressed in seconds; frame count lives in the workflow
    return RefShot(prompt="\n\n".join(blocks), plates=ordered, audios=audios)
