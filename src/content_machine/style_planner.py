from __future__ import annotations

import json
import re
import secrets
from pathlib import Path
from typing import Any

from content_machine.config import load_config
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import DEFINITIVE_VISUAL_RULES, POSITIVE_ONLY_RULES
from content_machine.sanitize import sanitize_visual_text
from content_machine.style_templates import load_template
from content_machine.project_style import (
    load_project_style,
    project_style_path,
    save_project_style,
    style_brief_path,
)

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."


def read_style_brief(project_dir: Path, template: str | None = None) -> str:
    """Resolve the brief to expand: template slug, else config, else style_brief.txt.

    Templates in ``styles/`` are pre-written briefs, so picking one is
    interchangeable with hand-writing ``style_brief.txt`` — both land in the same
    LLM expansion below.
    """
    return _resolve_brief(project_dir, template)[0]


def _resolve_brief(
    project_dir: Path, template: str | None = None
) -> tuple[str, str, str]:
    """(brief, medium, family). Empty strings when no template was used."""
    slug = (template or "").strip()
    if not slug:
        slug = str((load_config().get("style") or {}).get("template") or "").strip()
    if slug:
        tpl = load_template(slug)
        source = "--style" if (template or "").strip() else "config style.template"
        print(
            f"Style template: {tpl.slug} ({tpl.label}, motion:{tpl.motion}) "
            f"[{source}]",
            flush=True,
        )
        # A template beats the project's own brief, which is right — it is the
        # more specific instruction. But it must say so. A config left on
        # neo-noir rendered a barnyard fable as live-action on wet asphalt for a
        # project whose brief asked for anime, and the only clue was a slug.
        own = style_brief_path(project_dir)
        if own.exists() and own.read_text().strip():
            print(
                f"  ignoring {own.name}: {own.read_text().strip()[:80]}",
                flush=True,
            )
        return tpl.brief, tpl.medium, tpl.family

    path = style_brief_path(project_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Either write a short style direction there, e.g. "
            "'The general style should be like Family Guy — flat cartoon, bold outlines.', "
            "or pick a ready-made one: set style.template in config/default.yaml "
            "(see: content-machine list-styles)."
        )
    text = path.read_text().strip()
    if not text:
        raise RuntimeError(f"{path} is empty. Add your desired visual style direction.")
    # A hand-written brief carries no medium; the LLM infers one below.
    return text, "", ""


def plan_style_from_brief(
    project_dir: Path,
    brief: str | None = None,
    force: bool = False,
    unload_after: bool = True,
    template: str | None = None,
) -> dict[str, Any]:
    """Expand a short style brief into a full project style.yaml via LLM."""
    out = project_style_path(project_dir)
    if out.exists() and not force:
        print(f"Skipping plan-style (exists): {out}", flush=True)
        return load_project_style(project_dir)

    try:
        brief_text, medium, family = _resolve_brief(project_dir, template)
        if brief:
            brief_text, medium = brief, ""
        brief_text = brief_text.strip()
        print("Planning project style from brief (LLM)...", flush=True)
        LLMClient().require_configured_model()

        system = (
            "You are an art director expanding a SHORT style brief into a reusable project "
            "style sheet for an automated YouTube illustration pipeline. "
            "style_prompt is a compact Style-block north star pasted into every six-part "
            "prompt — keep it general (art direction + color grade + texture), not a novel. "
            "Return JSON only with this shape:\n"
            "{\n"
            '  "name": "short_slug",\n'
            '  "medium": "the physical thing the picture IS — material and how it '
            'was made, not its genre",\n'
            '  "style_prompt": "compact Style north star: one art direction + '
            'color grade + texture target",\n'
            '  "director_defaults": "optional short lighting/composition preferences",\n'
            '  "character_planning": {\n'
            '    "guide": "how to write DETAILED ORIGINAL lockable character sheets in THIS art style '
            '(silhouette, face anchors, unique markings; coherent prose; no stock costume recipes)",\n'
            '    "example": "one DETAILED original sample character for THIS style only"\n'
            "  }\n"
            "}\n"
            "medium rules:\n"
            "- Name the physical thing the picture IS — the material and how it was made "
            "— not its genre or mood. A video model renders 3D CGI unless told otherwise, "
            "and a genre name does not tell it.\n"
            "- One short phrase. Examples of the right shape: '2D hand-drawn cel animation, "
            "painted by hand and photographed on film'; 'live-action 35mm motion picture "
            "negative with real photochemical grain'; 'stop-motion plasticine puppets shot "
            "frame by frame'.\n"
            "style_prompt rules:\n"
            "- Compact: one main art direction, one color-grade phrase, one texture target.\n"
            "- Do NOT dump lighting setups, camera plans, or long essays — those belong in "
            "each scene's Lighting/Composition blocks.\n"
            "- If the brief references a show/film, translate into concrete visual traits "
            "(line weight, palette, texture) — do NOT use character names, logos, or "
            "franchise costume kits in style_prompt / director_defaults / character_planning "
            "guide or example.\n"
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
            "prompt text and MUST follow the positive-only language rules below.\n"
            f"{POSITIVE_ONLY_RULES}\n"
            f"{DEFINITIVE_VISUAL_RULES} {_JSON_ONLY}"
        )
        user = json.dumps({"style_brief": brief_text}, indent=2)
        data = LLMClient().complete_json(system, user)
        style = _assemble_style(data, brief_text)
        # A template's medium is authoritative — it was written for that look.
        if medium:
            style["medium"] = medium
        if family:
            style["family"] = family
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
    # negations or franchise names the LLM slipped in.
    style: dict[str, Any] = {
        "name": name,
        "style_prompt": sanitize_visual_text(" ".join(str(raw.get("style_prompt", "")).split()).strip()),
        # What the picture physically is. Read by the text-to-video flow, which
        # otherwise renders 3D CGI whatever the style says.
        "medium": sanitize_visual_text(" ".join(str(raw.get("medium", "")).split()).strip()),
        "director_defaults": sanitize_visual_text(str(raw.get("director_defaults", "")).strip()),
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


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:48] or "custom"


def _validate_style(style: dict[str, Any]) -> None:
    if not style.get("style_prompt"):
        raise RuntimeError("LLM style planning returned empty style_prompt.")
    if not style.get("medium"):
        # Checked here rather than where it is read. Every clip prompt needs it,
        # so an empty medium is fatal — but only at render time, which on a
        # motion run is most of an hour of planning later. This is the cheap
        # place to find it.
        raise RuntimeError(
            "LLM style planning returned an empty `medium`. It names the physical "
            "thing the picture is (e.g. '2D hand-drawn cel animation'), and "
            "without it every clip renders as 3D CGI whatever the style says. "
            "Re-run plan-style, or pick a template with --style (they all "
            "carry one)."
        )
    cp = style.get("character_planning") or {}
    if not cp.get("guide"):
        raise RuntimeError("LLM style planning returned empty character_planning.guide.")


def ensure_project_style(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
    template: str | None = None,
) -> Path:
    """Expand the resolved style brief into style.yaml, or validate an existing one."""
    style_path = project_style_path(project_dir)
    if style_path.exists() and not force:
        load_project_style(project_dir)
        return style_path
    plan_style_from_brief(
        project_dir, force=force, unload_after=unload_after, template=template
    )
    return style_path
