from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from content_machine import paths
from content_machine.config import load_config
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import (
    CHARACTER_CONSISTENCY_RULES,
    CHARACTER_PLANNING_RULES,
    CHARACTER_RENDERABILITY_RULES,
    DEFINITIVE_VISUAL_RULES,
    POSITIVE_ONLY_RULES,
)
from content_machine.project_style import character_planning, load_project_style
from content_machine.sanitize import sanitize_visual_text
from content_machine.timing import slugify

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "with",
        "in",
        "on",
        "at",
        "of",
        "to",
        "for",
        "is",
        "are",
        "his",
        "her",
        "their",
        "this",
        "that",
        "who",
        "has",
        "have",
        "wearing",
        "named",
    }
)


def characters_dir(project_dir: Path) -> Path:
    return paths.characters_dir(project_dir)


def character_path(project_dir: Path, name: str) -> Path:
    return characters_dir(project_dir) / f"{slugify(name)}.yaml"


def load_character_file(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    if "name" not in data:
        data["name"] = path.stem.replace("_", " ").title()
    return data


def save_character_file(project_dir: Path, data: dict[str, Any]) -> Path:
    # Lock-in guard: strip negations / known-character mentions from the description
    # before it is persisted, regardless of whether it came from the LLM or a manual edit.
    data = dict(data)
    if data.get("description"):
        cleaned = sanitize_visual_text(str(data["description"]))
        if cleaned:
            data["description"] = cleaned
    name = data["name"]
    path = character_path(project_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path


def load_project_characters(project_dir: Path) -> dict[str, dict[str, Any]]:
    chars: dict[str, dict[str, Any]] = {}
    cdir = characters_dir(project_dir)
    if not cdir.exists():
        return chars
    for path in sorted(cdir.glob("*.yaml")):
        data = load_character_file(path)
        chars[data["name"]] = data
    return chars


def load_character_prompt_map(project_dir: Path) -> dict[str, str]:
    """Name → visual description for image prompts (reads live from characters/*.yaml)."""
    return {
        name: character_description(data)
        for name, data in load_project_characters(project_dir).items()
    }


def character_token(name: str) -> str:
    """Bracket token for LLM action text, e.g. Hare → [hare]."""
    return f"[{slugify(name)}]"


def character_token_lookup(characters: dict[str, str]) -> dict[str, str]:
    """Map slugified name → canonical name for token resolution."""
    return {slugify(name): name for name in characters}


def character_description(data: dict[str, Any]) -> str:
    """Visual description only — style is applied separately in prompt_builder."""
    if data.get("description"):
        return str(data["description"]).strip()
    parts: list[str] = []
    for key in ("appearance", "notes"):
        if data.get(key):
            parts.append(str(data[key]).strip())
    return ". ".join(parts)


def _description_tokens(desc: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", desc.lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def description_overlap(a: str, b: str) -> float:
    ta = _description_tokens(a)
    tb = _description_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def validate_character_distinction(chars: dict[str, dict[str, Any]]) -> None:
    """Raise if two character descriptions are too similar or too thin to lock identity."""
    cfg = load_config().get("character_planning", {})
    threshold = float(cfg.get("similarity_threshold", 0.72))
    min_chars = int(cfg.get("min_description_chars", 280))
    names = sorted(chars.keys())
    for i, name_a in enumerate(names):
        desc_a = character_description(chars[name_a])
        if not desc_a:
            raise RuntimeError(f"Character {name_a!r} has an empty description.")
        if len(desc_a) < min_chars:
            raise RuntimeError(
                f"Character {name_a!r} description is too short ({len(desc_a)} < {min_chars} chars). "
                "Detailed lockable sheets need silhouette, face anchors, a pinned marking, "
                "and signature wardrobe or permanent body covering. Edit characters/*.yaml or "
                "regenerate with --force."
            )
        for name_b in names[i + 1 :]:
            desc_b = character_description(chars[name_b])
            overlap = description_overlap(desc_a, desc_b)
            if overlap >= threshold:
                raise RuntimeError(
                    f"Characters {name_a!r} and {name_b!r} have overly similar descriptions "
                    f"(overlap {overlap:.2f} >= {threshold}). They need DIFFERENT silhouettes, "
                    "face anchors, and pinned markings — not a palette swap of the same template. "
                    "Rewrite BOTH sheets with unique identity locks."
                )


def plan_characters_from_script(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> dict[str, dict[str, Any]]:
    """LLM reads script.txt and writes one YAML file per character (editable)."""
    script_path = paths.script(project_dir)
    if not script_path.exists():
        raise FileNotFoundError(f"Missing {script_path}")

    cdir = characters_dir(project_dir)
    existing = list(cdir.glob("*.yaml")) if cdir.exists() else []
    if existing and not force:
        chars = load_project_characters(project_dir)
        validate_character_distinction(chars)
        print(f"Skipping plan-characters ({len(chars)} already on disk)", flush=True)
        return chars

    try:
        print("Planning characters from script (LLM)...", flush=True)
        script = script_path.read_text()
        style = load_project_style(project_dir)
        chars = _plan_characters_llm_with_retries(script, style)
        for data in chars.values():
            save_character_file(project_dir, data)
        print(f"Wrote {len(chars)} character sheets → {cdir}", flush=True)
        return chars
    finally:
        if unload_after:
            LLMClient().unload_models()


def _plan_characters_llm_with_retries(
    script: str,
    style: dict[str, Any],
    *,
    max_attempts: int = 3,
) -> dict[str, dict[str, Any]]:
    client = LLMClient()
    base_temp = client.temperature
    last_error: Exception | None = None
    chars: dict[str, dict[str, Any]] | None = None
    try:
        for attempt in range(1, max_attempts + 1):
            feedback = str(last_error) if last_error is not None else None
            if last_error is not None:
                client.temperature = min(0.85, base_temp + 0.2 * attempt)
            try:
                chars = _plan_characters_llm(
                    script, style, client=client, feedback=feedback
                )
                validate_character_distinction(chars)
                return chars
            except (RuntimeError, ValueError, TypeError) as exc:
                last_error = exc
                chars = None
                print(
                    f"Character plan rejected (attempt {attempt}/{max_attempts}): {exc}",
                    flush=True,
                )
                if attempt < max_attempts:
                    print("Retrying with validation feedback…", flush=True)
        assert last_error is not None
        raise last_error
    finally:
        client.temperature = base_temp


def _plan_characters_llm(
    script: str,
    style: dict[str, Any],
    *,
    client: LLMClient | None = None,
    feedback: str | None = None,
) -> dict[str, dict[str, Any]]:
    cp = character_planning(style)
    style_name = style.get("name", "custom")
    style_prompt = " ".join(str(style.get("style_prompt", "")).split()).strip()
    style_brief = " ".join(str(style.get("style_brief", "")).split()).strip()

    system_parts = [
        "Extract all characters from the narration script and write one DETAILED reusable "
        "character design sheet per character. Sheets must lock identity across every scene "
        "(signature wardrobe/markings, face anchors, silhouette) — not sparse body stubs.",
        CHARACTER_PLANNING_RULES,
        CHARACTER_CONSISTENCY_RULES,
        CHARACTER_RENDERABILITY_RULES,
        POSITIVE_ONLY_RULES,
        DEFINITIVE_VISUAL_RULES,
    ]
    guide = cp.get("guide", "").strip()
    if guide:
        system_parts.append(f"Style-specific character guide:\n{guide}")
    system = "\n\n".join(system_parts)

    user_payload: dict[str, Any] = {
        "script": script,
        "style_name": style_name,
        "style_prompt": style_prompt,
    }
    if style_brief:
        user_payload["style_brief"] = style_brief
    example = cp.get("example", "").strip()
    if example:
        user_payload["example_description"] = example
    if feedback:
        user_payload["previous_attempt_rejected"] = True
        user_payload["fix"] = (
            f"{feedback} "
            "Return a NEW full characters list that fixes this. "
            "Same-species characters must not share a template — change silhouette, "
            "face anchors, and pinned marking location/shape for each."
        )

    llm = client or LLMClient()
    data = llm.complete_json(system, json.dumps(user_payload, indent=2))
    raw_chars = data.get("characters") if isinstance(data, dict) else None
    if not isinstance(raw_chars, list):
        raise RuntimeError(
            "LLM character planning must return {\"characters\": [...]} (list)."
        )
    result: dict[str, dict[str, Any]] = {}
    for raw in raw_chars:
        if not isinstance(raw, dict):
            raise RuntimeError(
                "LLM character entries must be objects with name/description."
            )
        name = raw.get("name", "").strip()
        if not name:
            continue
        desc = raw.get("description", "").strip()
        if not desc and raw.get("appearance"):
            desc = str(raw["appearance"]).strip()
        if not desc:
            raise RuntimeError(f"LLM returned character {name!r} without a description.")
        desc = sanitize_visual_text(desc) or desc
        result[name] = {"name": name, "description": desc}
    if not result:
        raise RuntimeError("LLM character planning produced zero characters.")
    return result


# Leading tokens too generic to identify a character on their own
# ("The Maid" must not match every "the" in narration).
_GENERIC_NAME_TOKENS = frozenset({"the", "a", "an", "old", "young", "little", "mr", "mrs", "ms"})


def _word_match(needle: str, haystack_lower: str) -> bool:
    return bool(
        re.search(
            rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])",
            haystack_lower,
        )
    )


def characters_in_text(text: str, known: dict[str, dict[str, Any]]) -> list[str]:
    found: list[str] = []
    lower = text.lower()
    for name in known:
        if _word_match(name.lower(), lower):
            found.append(name)
            continue
        tokens = [
            t for t in re.findall(r"[a-z0-9']+", name.lower())
            if t not in _GENERIC_NAME_TOKENS
        ]
        if tokens and _word_match(tokens[0], lower):
            found.append(name)
    return found
