from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from content_machine.characters import character_token, load_character_prompt_map
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import (
    DEFAULT_NEGATIVE_PROMPT,
    DEFINITIVE_VISUAL_RULES,
    THUMBNAIL_PLANNING_RULES,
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

_THUMBNAIL_NEGATIVE_EXTRA = (
    "misspelled text, garbled letters, wrong spelling, extra letters in text, "
    "missing letters in text, illegible text, blurry text, watermark, logo, "
    "photorealistic, 3d render, fused bodies, hybrid animal, extra limbs, "
    "trait bleed, mismatched limbs"
)


def thumbnail_plan_path(project_dir: Path) -> Path:
    return project_dir / THUMBNAIL_PLAN_PATH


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
    try:
        if out.exists() and not force:
            print(f"Skipping plan-thumbnail (exists): {out}", flush=True)
            return load_thumbnail_plan(project_dir)

        if not title_path(project_dir).exists():
            raise FileNotFoundError(
                f"Missing {title_path(project_dir)}. Run plan-title first so overlay text "
                "can differ from the video title."
            )

        script = read_script(project_dir)
        title_plan = load_title_plan(project_dir)
        style = load_project_style(project_dir)
        characters = load_character_prompt_map(project_dir)
        print("Planning thumbnail (LLM)...", flush=True)
        LLMClient().require_configured_model()

        system = (
            f"{THUMBNAIL_PLANNING_RULES} "
            f"{DEFINITIVE_VISUAL_RULES} {_JSON_ONLY}"
        )
        style_prompt = " ".join(str(style.get("style_prompt", "")).split()).strip()
        user_payload: dict = {
            "script": script,
            "video_title": title_plan.title,
            "style_prompt": style_prompt,
            "director_defaults": style.get("director_defaults", ""),
            "overlay_word_max_letters": _MAX_OVERLAY_WORD_LEN,
            "note": (
                "overlay_text MUST fit THIS script's unique stakes/moral/twist — "
                "not a reusable stock hook from another fable. "
                "Include hook_reason citing a concrete beat. "
                "Prefer a 2–3 word ALL-CAPS hook with short common words. "
                "Subject must use Character A/B + [tokens]. "
                "Pipeline will inject letter-perfect typography and character sheets."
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
        user = json.dumps(user_payload, indent=2)
        data = LLMClient().complete_json(system, user)
        plan = _assemble_thumbnail(
            data,
            script,
            title_plan.title,
            characters,
            style_prompt=style_prompt,
            style_negative=str(style.get("negative_prompt", "")).strip(),
        )
        _validate_thumbnail(plan, title_plan.title, characters)
        out.write_text(plan.model_dump_json(indent=2))
        print(f"Wrote thumbnail plan → {out}", flush=True)
        print(f"Overlay: {plan.overlay_text!r}", flush=True)
        if plan.hook_reason:
            print(f"Hook reason: {plan.hook_reason}", flush=True)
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
    style_negative: str = "",
) -> ThumbnailPlan:
    overlay = " ".join(str(raw.get("overlay_text", "")).split()).strip()
    hook_reason = " ".join(str(raw.get("hook_reason", "")).split()).strip()
    image_prompt = " ".join(str(raw.get("image_prompt", "")).split()).strip()
    negative = " ".join(str(raw.get("negative_prompt", "")).split()).strip()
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
    )
    negative = _merge_negatives(
        DEFAULT_NEGATIVE_PROMPT,
        style_negative,
        _THUMBNAIL_NEGATIVE_EXTRA,
        negative,
        _overlay_misspell_bans(overlay),
    )
    seed = int(raw.get("seed", 0)) or _stable_seed(script, title, overlay)
    return ThumbnailPlan(
        overlay_text=overlay,
        image_prompt=image_prompt,
        negative_prompt=negative,
        seed=seed,
        hook_reason=hook_reason,
    )


def harden_thumbnail_positive(
    image_prompt: str,
    *,
    overlay_text: str,
    style_prompt: str = "",
    cast_count: int | None = None,
) -> str:
    """Bake reliable typography + cast locks into every thumbnail positive."""
    prompt = " ".join(image_prompt.split()).strip()
    # Drop any LLM typography clause — we replace with a deterministic lock.
    prompt = re.sub(
        r"(?i)(?:6\.\s*)?Typography:\s*.*$",
        "",
        prompt,
    ).strip().rstrip(".")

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

    if cast_count is not None and cast_count > 0:
        cast_lock = (
            f"ONLY these {cast_count} characters on screen, no extra characters, "
            "accurate anatomy, no extra limbs"
        )
        if cast_lock.lower() not in prompt.lower():
            if re.search(r"(?i)6\.\s*Constraints:", prompt):
                prompt = re.sub(
                    r"(?i)(6\.\s*Constraints:\s*)",
                    rf"\1{cast_lock}. ",
                    prompt,
                    count=1,
                )
            else:
                prompt = f"{prompt} 6. Constraints: {cast_lock}."

    typography = (
        f"Typography: render the EXACT uppercase text \"{overlay_text}\" "
        f"letter-perfect as bold high-contrast yellow sans-serif with thick black outline "
        f"in the clear upper-left sky area. "
        f"No misspellings, no extra letters, no missing letters, no alternate wording."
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
    if names:
        return len(names)
    if characters:
        # Fallback: count Character A/B/C labels already in the prompt later; unknown → 2 max hint
        return None
    return None


def _overlay_misspell_bans(overlay: str) -> str:
    """Ban a few common near-miss spellings of overlay words (best-effort)."""
    bans: list[str] = []
    for word in re.findall(r"[A-Za-z]+", overlay):
        w = word.upper()
        if len(w) < 4:
            continue
        if len(w) >= 5:
            bans.append(w[:3] + w[4:])  # skip index 3
        if re.search(r"(.)\1", w):
            bans.append(re.sub(r"(.)\1+", r"\1", w))
    seen: set[str] = set()
    out: list[str] = []
    for b in bans:
        key = b.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(b)
    return ", ".join(out)


def _merge_negatives(*parts: str) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for part in parts:
        for term in str(part).split(","):
            t = term.strip()
            key = t.lower()
            if t and key not in seen:
                seen.add(key)
                out.append(t)
    return ", ".join(out)


def _stable_seed(script: str, title: str, overlay: str) -> int:
    digest = hashlib.sha256(f"{script}|{title}|{overlay}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def _validate_thumbnail(
    plan: ThumbnailPlan,
    video_title: str,
    characters: dict[str, str] | None = None,
) -> None:
    if not plan.image_prompt:
        raise RuntimeError("LLM thumbnail planning returned empty image_prompt.")
    if not plan.negative_prompt:
        raise RuntimeError("LLM thumbnail planning returned empty negative_prompt.")

    words = plan.overlay_text.split()
    if len(words) < 2 or len(words) > 5:
        raise RuntimeError(
            f"overlay_text must be 2–5 words, got {len(words)}: {plan.overlay_text!r}"
        )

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

    if plan.overlay_text.lower() not in plan.image_prompt.lower():
        raise RuntimeError(
            "image_prompt must quote overlay_text exactly for on-image typography."
        )
    if "letter-perfect" not in plan.image_prompt.lower():
        raise RuntimeError(
            "image_prompt must include the pipeline typography lock (letter-perfect)."
        )

    if characters:
        prompt_l = plan.image_prompt.lower()
        if "character a:" not in prompt_l:
            raise RuntimeError(
                "Thumbnail image_prompt must use Character A/B subject grouping "
                "when project characters exist."
            )


def _normalize_hook(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())
