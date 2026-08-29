from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from content_machine import paths
from content_machine.characters import character_token, load_character_prompt_map
from content_machine.config import load_config
from content_machine.llm_client import LLMClient
from content_machine.profiles import active_profile
from content_machine.llm_instructions import (
    DEFINITIVE_VISUAL_RULES,
    THUMBNAIL_PLANNING_RULES,
    for_profile,
)
from content_machine.models import ThumbnailPlan
from content_machine.project_style import load_project_style
from content_machine.prompt_builder import expand_character_tokens
from content_machine.sanitize import sanitize_visual_text
from content_machine.title_planner import load_title_plan, read_script, title_path

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

THUMBNAIL_PLAN_PATH = "thumbnail_plan.json"

# Hard limit baked into planning + validation — long words are almost always misspelled by T2I.
_MAX_OVERLAY_WORD_LEN = 7

# Thumbnails under 4 words measure ~30% higher CTR; the prompt asks for 1–3 and
# validation rejects anything past 4. See docs/thumbnail-research.md.
_MAX_OVERLAY_WORDS = 4

# Per-video treatment vocabularies. Keep in sync with THUMBNAIL_TREATMENT_RULES.
_SHOT_TYPES: dict[str, str] = {
    "extreme_closeup": (
        "extreme close-up, the focal character's face filling the frame, background "
        "reduced to a soft colour field"
    ),
    "closeup_reaction": (
        "tight head-and-shoulders close-up reacting to something just off-frame"
    ),
    "two_shot_confrontation": (
        "wide two-shot, both characters on the same ground plane facing off at eye level"
    ),
    "wide_dramatic": (
        "wide establishing shot with the focal character small against a dominating "
        "environment"
    ),
    "over_shoulder_reveal": (
        "over-the-shoulder shot from behind the focal character looking at the discovery"
    ),
}

# color -> (ink description, outline description). Outline is what keeps the caption
# legible in both YouTube light and dark mode.
_TEXT_COLORS: dict[str, tuple[str, str]] = {
    "yellow": ("bright golden yellow", "thick black outline"),
    "white": ("pure white", "thick black outline"),
    "crimson": ("deep crimson red", "thick white outline"),
    "cyan": ("electric cyan", "thick black outline"),
    "navy": ("deep navy blue", "thick white outline"),
    "black": ("solid black", "thick white outline"),
}

# lower_right is deliberately absent — YouTube stamps the duration there.
_TEXT_ANCHORS: dict[str, str] = {
    "upper_left": "the clear empty upper-left region",
    "upper_center": "the clear empty upper-center band",
    "upper_right": "the clear empty upper-right region",
    "left_middle": "the clear empty left-middle band",
    "lower_left": "the clear empty lower-left region, held above the bottom edge",
}

_DEFAULT_TEXT_COLOR = "yellow"
_DEFAULT_TEXT_ANCHOR = "upper_left"

# LLMs default "thumbnail text" to the upper-left corner every single time, which
# is exactly the monotony being fixed. Rotating a starting suggestion per project
# guarantees consecutive videos differ; the planner may still override it when the
# composition genuinely demands something else.
_PLACEMENT_ROTATION: tuple[str, ...] = (
    "lower-left third, sitting on the darker foreground",
    "banded across the top, close to full frame width",
    "lower-centre, large, overlapping the subject's chest or body (never the face)",
    "right-hand third, stacked vertically down the side",
    "upper-right corner, angled",
    "split across the subject — one word left of them, the next word right",
    "diagonally across the lower half, following a line in the art",
    "upper-left, but oversized so it dominates the top half",
    "hugging the left edge, rotated near-vertical",
    "lower-left and lower-centre on two offset lines, staggered",
)


def placement_suggestion(project_dir: Path) -> str:
    """Rotate placement per project so the channel never looks templated."""
    digest = hashlib.sha256(str(Path(project_dir).name).encode()).hexdigest()
    return _PLACEMENT_ROTATION[int(digest[:8], 16) % len(_PLACEMENT_ROTATION)]

# Non-negotiable layout lock: YouTube crops/overlays the edges of every thumbnail.
_SAFE_ZONE_LOCK = (
    "keep every important element inside the central 1100x620 safe area, "
    "bottom-right corner left empty for the duration stamp, "
    "nothing important in the bottom 15% band"
)


def _normalize_choice(value: object) -> str:
    """Fold LLM spelling variants ('Extreme Close-Up') onto vocabulary keys."""
    text = re.sub(r"[\s\-]+", "_", str(value or "").strip().lower())
    return re.sub(r"[^a-z0-9_]", "", text)


def renders_text_in_image() -> bool:
    """True when the diffusion pass draws the caption itself.

    Default is ``composite``: the model reserves a clean plate and
    ``thumbnail_text`` draws the caption in a real font, which is the only way to
    guarantee correct spelling. Set ``thumbnail.text_mode: baked`` to go back to
    asking the image model for lettering.
    """
    cfg = load_config().get("thumbnail") or {}
    return str(cfg.get("text_mode", "composite")).strip().lower() == "baked"


def thumbnail_plan_path(project_dir: Path) -> Path:
    return paths.thumbnail_plan(project_dir)


def load_thumbnail_plan(project_dir: Path) -> ThumbnailPlan:
    path = thumbnail_plan_path(project_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: content-machine plan-thumbnail {project_dir}"
        )
    return ThumbnailPlan.model_validate_json(path.read_text())


def plan_thumbnail(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> ThumbnailPlan:
    """LLM pass: thumbnail overlay text + image prompt from script."""
    out = thumbnail_plan_path(project_dir)
    # Cache hit never touches the LLM — return before the unload in `finally`.
    if out.exists() and not force:
        print(f"Skipping plan-thumbnail (exists): {out}", flush=True)
        return load_thumbnail_plan(project_dir)
    try:
        if not title_path(project_dir).exists():
            raise FileNotFoundError(
                f"Missing {title_path(project_dir)}. Run plan-title first so overlay text "
                "can differ from the video title."
            )

        script = read_script(project_dir)
        title_plan = load_title_plan(project_dir)
        style = load_project_style(project_dir)
        characters = load_character_prompt_map(project_dir)
        render_text = renders_text_in_image()
        print(
            "Planning thumbnail (LLM, "
            f"{'baked' if render_text else 'composited'} caption)...",
            flush=True,
        )
        LLMClient().require_configured_model()

        system = (
            f"{for_profile(THUMBNAIL_PLANNING_RULES)} "
            f"{DEFINITIVE_VISUAL_RULES} {_JSON_ONLY}"
        )
        style_prompt = " ".join(str(style.get("style_prompt", "")).split()).strip()
        user_payload: dict = {
            "script": script,
            "video_title": title_plan.title,
            "style_prompt": style_prompt,
            "director_defaults": style.get("director_defaults", ""),
            "overlay_word_max_letters": _MAX_OVERLAY_WORD_LEN,
            "overlay_word_max_count": _MAX_OVERLAY_WORDS,
            "allowed_shot_types": sorted(_SHOT_TYPES),
            "note": (
                "overlay_text MUST fit THIS script's unique stakes/moral/twist — "
                "not a reusable stock hook from another fable. "
                "Include hook_reason citing a concrete beat. "
                "Prefer a punchy ALL-CAPS hook (1–3 words) with short common words. "
                "Choose shot_type / emotion / typography to fit THIS story's peak beat — "
                "these are what make each thumbnail different, so do not reach for the same "
                "combination every video. Subject must use Character A/B + [tokens]. "
                "Pipeline will inject typography, safe-zone locks and character sheets."
            ),
            "placement_suggestion": placement_suggestion(project_dir),
            "placement_note": (
                "Start from placement_suggestion for the lettering. It rotates per video "
                "specifically to stop every thumbnail putting text in the upper left. "
                "Override it only when the composition you wrote genuinely cannot take it, "
                "and if you do, put the text somewhere OTHER than the upper left."
            ),
            "caption_rendering": (
                "The image model renders the caption; the pipeline injects a "
                "letter-perfect spelling lock."
                if render_text
                else "The caption is drawn AFTER rendering in a real font, so the image "
                "itself must contain NO text at all. Compose so the chosen text_anchor "
                "region is simple, low-detail background with nothing important in it — "
                "that is where the caption will be placed."
            ),
        }
        if characters:
            user_payload["characters_available"] = [
                {
                    "name": name,
                    "token": character_token(name),
                    "note": "Use [token] in Subject only; do not rewrite appearance.",
                }
                for name in sorted(characters)
            ]
            user_payload["character_tokens"] = {
                name: character_token(name) for name in characters
            }

        client = LLMClient()
        plan: ThumbnailPlan | None = None
        last_error: Exception | None = None
        base_temp = client.temperature
        for attempt in range(1, 4):
            payload = dict(user_payload)
            if last_error is not None:
                payload["previous_attempt_rejected"] = True
                payload["fix"] = (
                    f"{last_error} "
                    "Return a NEW plan that fixes this. Do not repeat the rejected overlay_text."
                )
                # Nudge sampling so retries aren't identical.
                client.temperature = min(0.85, base_temp + 0.2 * attempt)
            user = json.dumps(payload, indent=2)
            try:
                data = client.complete_json(system, user)
                plan = _assemble_thumbnail(
                    data,
                    script,
                    title_plan.title,
                    characters,
                    style_prompt=style_prompt,
                    render_text=render_text,
                )
                _validate_thumbnail(
                    plan, title_plan.title, characters, render_text=render_text
                )
                break
            except (RuntimeError, ValueError, TypeError) as exc:
                last_error = exc
                plan = None
                print(
                    f"Thumbnail plan rejected (attempt {attempt}/3): {exc}",
                    flush=True,
                )
                if attempt < 3:
                    print("Retrying with validation feedback…", flush=True)
        client.temperature = base_temp
        if plan is None:
            assert last_error is not None
            raise last_error

        out.write_text(plan.model_dump_json(indent=2))
        print(f"Wrote thumbnail plan → {out}", flush=True)
        print(f"Overlay: {plan.overlay_text!r}", flush=True)
        print(f"Treatment: {plan.shot_type} / {plan.emotion}", flush=True)
        if plan.typography:
            print(f"Typography: {plan.typography}", flush=True)
        if plan.hook_reason:
            print(f"Hook reason: {plan.hook_reason}", flush=True)
        if plan.curiosity_gap:
            print(f"Withholds: {plan.curiosity_gap}", flush=True)
        return plan
    finally:
        if unload_after:
            LLMClient().unload_models()

def _assemble_thumbnail(
    raw: dict,
    script: str,
    title: str,
    characters: dict[str, str] | None = None,
    *,
    style_prompt: str = "",
    render_text: bool = True,
) -> ThumbnailPlan:
    overlay = " ".join(str(raw.get("overlay_text", "")).split()).strip()
    hook_reason = " ".join(str(raw.get("hook_reason", "")).split()).strip()
    image_prompt = " ".join(str(raw.get("image_prompt", "")).split()).strip()
    emotion = " ".join(str(raw.get("emotion", "")).split()).strip()
    typography = " ".join(str(raw.get("typography", "")).split()).strip()
    curiosity_gap = " ".join(str(raw.get("curiosity_gap", "")).split()).strip()
    shot_type = _normalize_choice(raw.get("shot_type"))
    text_color = _normalize_choice(raw.get("text_color"))
    text_anchor = _normalize_choice(raw.get("text_anchor"))
    characters = characters or {}

    if characters:
        def _describe(name: str) -> str:
            return sanitize_visual_text(characters.get(name, "").strip())

        image_prompt, _ = expand_character_tokens(
            image_prompt, characters, inline=True, describe=_describe
        )

    image_prompt = harden_thumbnail_positive(
        image_prompt,
        overlay_text=overlay,
        style_prompt=style_prompt,
        cast_count=_cast_count(raw, characters),
        text_color=text_color,
        text_anchor=text_anchor,
        shot_type=shot_type,
        render_text=render_text,
        typography=typography,
    )
    try:
        seed = int(raw.get("seed", 0))
    except (TypeError, ValueError):
        seed = 0  # non-numeric LLM seed (e.g. "auto") → deterministic fallback
    seed = seed or _stable_seed(script, title, overlay)
    return ThumbnailPlan(
        overlay_text=overlay,
        image_prompt=image_prompt,
        seed=seed,
        hook_reason=hook_reason,
        shot_type=shot_type,
        emotion=emotion,
        curiosity_gap=curiosity_gap,
        typography=typography,
        # Left as None in baked mode: nothing reads them there, and writing them
        # made the plan look like it was still pinning one colour and corner.
        text_color=(text_color or _DEFAULT_TEXT_COLOR) if not render_text else None,
        text_anchor=(text_anchor or _DEFAULT_TEXT_ANCHOR) if not render_text else None,
    )


def harden_thumbnail_positive(
    image_prompt: str,
    *,
    overlay_text: str,
    style_prompt: str = "",
    cast_count: int | None = None,
    text_color: str = "",
    text_anchor: str = "",
    shot_type: str = "",
    render_text: bool = True,
    typography: str = "",
) -> str:
    """Add cast/style/spelling locks while PRESERVING the planner's typography.

    The lettering is art direction, so a deterministic override would make every
    thumbnail identical — which is the whole failure mode being fixed. The LLM's
    own ``Typography:`` block is kept and only a spelling lock is appended.

    ``render_text=False`` is the optional compositing path: the diffusion pass is
    asked for a clean plate and ``thumbnail_text`` draws the caption in a real
    font afterwards, trading design freedom for guaranteed spelling.
    """
    prompt = " ".join(image_prompt.split()).strip()
    llm_typography = ""
    match = re.search(r"(?i)(?:6\.\s*)?Typography:\s*(.*)$", prompt)
    if match:
        llm_typography = match.group(1).strip()
        prompt = prompt[: match.start()].strip().rstrip(".")
    # The validated `typography` field is the source of truth; the inline
    # Typography: block in the image prompt is a fallback for when it is absent.
    explicit = " ".join(str(typography).split()).strip()
    if explicit:
        llm_typography = explicit

    if style_prompt and style_prompt.lower() not in prompt.lower():
        if re.search(r"(?i)5\.\s*Style:", prompt):
            prompt = re.sub(
                r"(?i)(5\.\s*Style:\s*)(.*?)(?=\s*6\.|\s*$)",
                lambda m: f"{m.group(1)}{style_prompt}. ",
                prompt,
                count=1,
            )
        else:
            prompt = f"{prompt} 5. Style: {style_prompt}."

    shot_clause = _SHOT_TYPES.get(_normalize_choice(shot_type), "")
    if shot_clause and shot_clause.lower() not in prompt.lower():
        if re.search(r"(?i)3\.\s*Composition:", prompt):
            prompt = re.sub(
                r"(?i)(3\.\s*Composition:\s*)",
                rf"\1{shot_clause}, ",
                prompt,
                count=1,
            )
        else:
            prompt = f"{prompt} 3. Composition: {shot_clause}, {active_profile().aspect}."

    constraints = [_SAFE_ZONE_LOCK]
    if cast_count is not None and cast_count > 0:
        constraints.insert(
            0,
            f"ONLY these {cast_count} characters on screen, no extra characters, "
            "accurate anatomy, no extra limbs",
        )
    for clause in constraints:
        if clause.lower() in prompt.lower():
            continue
        if re.search(r"(?i)6\.\s*Constraints:", prompt):
            prompt = re.sub(
                r"(?i)(6\.\s*Constraints:\s*)",
                rf"\1{clause}. ",
                prompt,
                count=1,
            )
        else:
            prompt = f"{prompt} 6. Constraints: {clause}."

    if render_text:
        design = llm_typography or (
            "huge bold high-contrast display lettering placed in clear negative space, "
            "thick outline and hard drop shadow"
        )
        design = design.rstrip(".")
        typography = (
            f"Typography: {design}. "
            f"The lettering reads EXACTLY \"{overlay_text}\" — letter-perfect spelling, "
            f"once only, no misspellings, no extra or missing letters, no alternate wording, "
            f"no second copy of the words, and no lettering across the face."
        )
    else:
        region = _TEXT_ANCHORS.get(
            _normalize_choice(text_anchor), _TEXT_ANCHORS[_DEFAULT_TEXT_ANCHOR]
        )
        # Compositing mode: the caption is drawn afterwards in a real font, so the
        # model's only job is to leave a clean, uncluttered plate for it to land on.
        typography = (
            f"Typography: leave {region} as a clean uncluttered plate of simple "
            f"low-detail background — open sky, plain wall, soft mist or flat shadow — "
            f"with no faces, no busy detail and no lettering anywhere in the frame. "
            f"The image contains no words, no letters and no signage."
        )
    prompt = f"{prompt.rstrip('.')} {typography}"
    return " ".join(prompt.split()).strip()


def _cast_count(raw: dict, characters: dict[str, str]) -> int | None:
    listed = raw.get("characters") or []
    names: list[str] = []
    if isinstance(listed, list):
        for item in listed:
            name = str(item).strip()
            if not name:
                continue
            # Prefer canonical match
            match = next((c for c in characters if c.lower() == name.lower()), name)
            if match not in names:
                names.append(match)
    return len(names) if names else None


def _cast_names(image_prompt: str) -> list[str]:
    """Character A/B/C labels actually staged in the Subject block."""
    return re.findall(r"(?i)\bCharacter\s+([A-Z])\s*:", image_prompt)


def _stable_seed(script: str, title: str, overlay: str) -> int:
    digest = hashlib.sha256(f"{script}|{title}|{overlay}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def _validate_thumbnail(
    plan: ThumbnailPlan,
    video_title: str,
    characters: dict[str, str] | None = None,
    *,
    render_text: bool = True,
) -> None:
    if not plan.image_prompt:
        raise RuntimeError("LLM thumbnail planning returned empty image_prompt.")

    words = plan.overlay_text.split()
    if len(words) < 1 or len(words) > _MAX_OVERLAY_WORDS:
        raise RuntimeError(
            f"overlay_text must be 1–3 words (4 only if all are tiny), got "
            f"{len(words)}: {plan.overlay_text!r}"
        )
    if not plan.overlay_text.strip():
        raise RuntimeError("overlay_text is empty.")

    reason = " ".join(str(plan.hook_reason or "").split()).strip()
    if len(reason.split()) < 4:
        raise RuntimeError(
            "hook_reason must explain (in a short sentence) how overlay_text maps to "
            f"THIS script's stakes/moral/twist. Got: {plan.hook_reason!r}"
        )

    for w in words:
        letters = re.sub(r"[^A-Za-z]", "", w)
        if len(letters) > _MAX_OVERLAY_WORD_LEN:
            raise RuntimeError(
                f"overlay_text word {w!r} has {len(letters)} letters "
                f"(max {_MAX_OVERLAY_WORD_LEN}). Use shorter, easier-to-spell words."
            )

    overlay_norm = _normalize_hook(plan.overlay_text)
    title_norm = _normalize_hook(video_title)
    # Block shortened title copies, not short hooks that echo 1–2 title words
    # (e.g. overlay "TOO LATE!" vs title "...Learned Too Late" is fine).
    if overlay_norm == title_norm or (
        title_norm and overlay_norm and title_norm in overlay_norm
    ):
        raise RuntimeError(
            "overlay_text must use different wording from the video title. "
            f"title={video_title!r} overlay={plan.overlay_text!r}"
        )
    if len(words) >= 3 and overlay_norm and overlay_norm in title_norm:
        raise RuntimeError(
            "overlay_text looks like a title fragment — pick a shorter punchy hook "
            f"instead. title={video_title!r} overlay={plan.overlay_text!r}"
        )

    if render_text:
        if plan.overlay_text.lower() not in plan.image_prompt.lower():
            raise RuntimeError(
                "image_prompt must quote overlay_text exactly for on-image typography."
            )
        if "letter-perfect spelling" not in plan.image_prompt.lower():
            raise RuntimeError(
                "image_prompt must include the pipeline typography lock (letter-perfect)."
            )
    elif "clean uncluttered plate" not in plan.image_prompt.lower():
        # Compositing mode: the render must reserve space rather than spell the hook.
        raise RuntimeError(
            "image_prompt must include the pipeline clean-plate lock when the caption "
            "is composited after rendering."
        )

    if characters:
        prompt_l = plan.image_prompt.lower()
        if "character a:" not in prompt_l:
            raise RuntimeError(
                "Thumbnail image_prompt must use Character A/B subject grouping "
                "when project characters exist."
            )

    _validate_treatment(plan, bool(characters), render_text)


def _validate_treatment(
    plan: ThumbnailPlan, has_characters: bool, render_text: bool = True
) -> None:
    """Per-video treatment must be a real choice, not a default."""
    if plan.shot_type not in _SHOT_TYPES:
        raise RuntimeError(
            f"shot_type must be one of {sorted(_SHOT_TYPES)}, got {plan.shot_type!r}"
        )
    if render_text:
        # Typography is the art direction; a thin one means every thumbnail
        # collapses back to the same generic lettering.
        words = plan.typography.split()
        if len(words) < 12:
            raise RuntimeError(
                "typography must actually art-direct the lettering — placement, scale, "
                "colour(s), letterform and finish. "
                f"Got {len(words)} words: {plan.typography!r}"
            )
    else:
        if plan.text_color not in _TEXT_COLORS:
            raise RuntimeError(
                f"text_color must be one of {sorted(_TEXT_COLORS)}, got {plan.text_color!r}"
            )
        if plan.text_anchor not in _TEXT_ANCHORS:
            raise RuntimeError(
                f"text_anchor must be one of {sorted(_TEXT_ANCHORS)} "
                f"(lower_right is reserved for the duration stamp), got {plan.text_anchor!r}"
            )
    if len(plan.emotion.split()) < 2:
        raise RuntimeError(
            "emotion must name ONE concrete dominant expression in a short phrase "
            f"(e.g. 'open-mouthed horror'). Got: {plan.emotion!r}"
        )
    if len(plan.curiosity_gap.split()) < 4:
        raise RuntimeError(
            "curiosity_gap must state in a short sentence what the frame withholds. "
            f"Got: {plan.curiosity_gap!r}"
        )
    # A face-filling frame with two staged characters is not the shot that was chosen.
    if (
        has_characters
        and plan.shot_type in ("extreme_closeup", "closeup_reaction")
        and len(_cast_names(plan.image_prompt)) > 1
    ):
        raise RuntimeError(
            f"shot_type {plan.shot_type!r} is a single-character frame, but the "
            "image_prompt stages more than one Character block."
        )


def _normalize_hook(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())
