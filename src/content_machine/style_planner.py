from __future__ import annotations

import json
import re
import secrets
from pathlib import Path
from typing import Any

from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import DEFINITIVE_VISUAL_RULES, POSITIVE_ONLY_RULES
from content_machine.negative_validation import validate_negative_extends_baseline
from content_machine.sanitize import sanitize_visual_text
from content_machine.project_style import (
    load_project_style,
    project_style_path,
    save_project_style,
    style_brief_path,
)

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

# Merged into every style.yaml negative at plan time (LLM only supplies style-specific extras).
_STYLE_NEGATIVE_BASELINE = "lowres, worst quality, watermark, text, logo"


def read_style_brief(project_dir: Path) -> str:
    path = style_brief_path(project_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Write a short style direction, e.g. "
            "'The general style should be like Family Guy — flat cartoon, bold outlines.'"
        )
    text = path.read_text().strip()
    if not text:
        raise RuntimeError(f"{path} is empty. Add your desired visual style direction.")
    return text


def plan_style_from_brief(
    project_dir: Path,
    brief: str | None = None,
    force: bool = False,
    unload_after: bool = True,
) -> dict[str, Any]:
    """Expand a short style brief into a full project style.yaml via LLM."""
    out = project_style_path(project_dir)
    if out.exists() and not force:
        print(f"Skipping plan-style (exists): {out}", flush=True)
        return load_project_style(project_dir)

    try:
        brief_text = (brief or read_style_brief(project_dir)).strip()
        print("Planning project style from brief (LLM)...", flush=True)
        LLMClient().require_configured_model()

        system = (
            "You are an art director expanding a SHORT style brief into a reusable project "
            "style sheet for an automated YouTube illustration pipeline. "
            "style_prompt is a compact Style-block north star pasted into every Z-Image 6-part "
            "prompt — keep it general (art direction + color grade + texture), not a novel. "
            "Return JSON only with this shape:\n"
            "{\n"
            '  "name": "short_slug",\n'
            '  "style_prompt": "compact Style north star: one art direction + '
            'color grade + texture target",\n'
            '  "director_defaults": "optional short lighting/composition preferences",\n'
            '  "negative_prompt": "comma-separated avoid-list for this style",\n'
            '  "character_planning": {\n'
            '    "guide": "how to write DETAILED ORIGINAL lockable character sheets in THIS art style '
            '(silhouette, face anchors, unique markings; coherent prose; no stock costume recipes)",\n'
            '    "example": "one DETAILED original sample character for THIS style only"\n'
            "  }\n"
            "}\n"
            "style_prompt rules:\n"
            "- Compact: one main art direction, one color-grade phrase, one texture target.\n"
            "- Do NOT dump lighting setups, camera plans, or long essays — those belong in "
            "each scene's Lighting/Composition blocks.\n"
            "- If the brief references a show/film, translate into concrete visual traits "
            "(line weight, palette, texture) — do NOT use character names, logos, or "
            "franchise costume kits in style_prompt / director_defaults / character_planning "
            "guide or example.\n"
            "negative_prompt rules:\n"
            "- Provide ONLY style-specific avoid terms (franchise bans + art-style drift). "
            "A quality baseline (lowres/watermark/…) is merged in code — do not repeat it.\n"
            "- Keep it SHORT: e.g. photorealistic, 3d render, Bugs Bunny, Looney Tunes. "
            "Do NOT dump a giant generic quality list — anatomy/bleed terms come from a lean "
            "pipeline baseline at generate time.\n"
            "character_planning.guide/example rules:\n"
            "- Teach DETAILED identity-lock sheets for THIS style's creature/body presentation.\n"
            "- Require originality: invent traits from first principles for this project; "
            "do not recycle stock recognisable cartoon/costume tropes or known-character kits.\n"
            "- Cover silhouette, base color, head/face anchors, one pinned marking, extremities, "
            "and clothing only when the style needs it — and then invent ORIGINAL outfits per "
            "character, never a shared default accessory recipe.\n"
            "- Do NOT seed the guide or example with specific accessory recipes.\n"
            "- The example is ONE original sample for structure/density only; other characters "
            "must get different invented traits.\n"
            "- Write coherent prose as long as needed — no sentence-count quota.\n"
            "The style_prompt, director_defaults, and character_planning.example are POSITIVE "
            "prompt text and MUST follow the positive-only language rules below. Only the "
            "negative_prompt may name franchises/characters or use avoid-language.\n"
            f"{POSITIVE_ONLY_RULES}\n"
            f"{DEFINITIVE_VISUAL_RULES} {_JSON_ONLY}"
        )
        user = json.dumps(
            {
                "style_brief": brief_text,
                "note": (
                    "negative_prompt should be style-specific only; "
                    f"baseline '{_STYLE_NEGATIVE_BASELINE}' is auto-merged."
                ),
            },
            indent=2,
        )
        data = LLMClient().complete_json(system, user)
        style = _assemble_style(data, brief_text)
        _validate_style(style)
        save_project_style(project_dir, style)
        print(f"Wrote style → {out}", flush=True)
        return style
    finally:
        if unload_after:
            LLMClient().unload_models()


def _assemble_style(raw: dict, brief: str) -> dict[str, Any]:
    name = _slugify(str(raw.get("name", "custom")))

    cp = raw.get("character_planning") or {}
    # style_prompt / director_defaults / example are positive prompt text — strip any
    # negations or franchise names the LLM slipped in. negative_prompt is left untouched
    # by sanitize (franchise bans belong there), then merged with the quality baseline.
    llm_neg = " ".join(str(raw.get("negative_prompt", "")).split()).strip()
    style: dict[str, Any] = {
        "name": name,
        "style_prompt": sanitize_visual_text(" ".join(str(raw.get("style_prompt", "")).split()).strip()),
        "director_defaults": sanitize_visual_text(str(raw.get("director_defaults", "")).strip()),
        "negative_prompt": _merge_negative(_STYLE_NEGATIVE_BASELINE, llm_neg),
        "character_planning": {
            "guide": str(cp.get("guide", "")).strip(),
            "example": sanitize_visual_text(str(cp.get("example", "")).strip()),
        },
        "style_brief": brief,
        "expanded_from_brief": True,
        # Pinned per-project base seed: makes image runs reproducible while each scene
        # still samples different noise (see prompt_builder._scene_seed). Set to
        # "random" (or remove) to let ComfyUI pick a fresh seed every generation.
        "seed": secrets.randbelow(2**31 - 1) + 1,
    }
    return style


def _merge_negative(*parts: str) -> str:
    """Comma-join negative terms, dropping case-insensitive duplicates."""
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


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:48] or "custom"


def _validate_style(style: dict[str, Any]) -> None:
    if not style.get("style_prompt"):
        raise RuntimeError("LLM style planning returned empty style_prompt.")
    if not style.get("negative_prompt"):
        raise RuntimeError("LLM style planning returned empty negative_prompt.")
    cp = style.get("character_planning") or {}
    if not cp.get("guide"):
        raise RuntimeError("LLM style planning returned empty character_planning.guide.")
    validate_negative_extends_baseline(
        style["negative_prompt"],
        _STYLE_NEGATIVE_BASELINE,
        min_extra_terms=2,
        label="style negative_prompt",
    )


def ensure_project_style(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> Path:
    """Expand style_brief.txt into style.yaml, or validate an existing style.yaml."""
    style_path = project_style_path(project_dir)
    if style_path.exists() and not force:
        load_project_style(project_dir)
        return style_path
    plan_style_from_brief(project_dir, force=force, unload_after=unload_after)
    return style_path
