from __future__ import annotations

from typing import Any

from content_machine.models import Scene


def build_edit_instruction(
    scene: Scene,
    style: dict[str, Any],
    characters: dict[str, str],
    primary_character: str | None = None,
) -> str:
    """Flux Klein edit instruction — preserves reference identity, changes scene."""
    present = [c for c in scene.characters if c in characters]
    primary = primary_character or (present[0] if present else None)

    parts: list[str] = []
    if primary:
        parts.append(
            f"Using the exact same character as the reference image, preserve their "
            f"face, body, clothing, and proportions."
        )

    action = (scene.action or scene.narration[:400]).strip().rstrip(".")
    if action:
        lower = action.lower()
        if lower.startswith(("show ", "depict ", "place ", "put ", "draw ", "render ")):
            parts.append(action[0].upper() + action[1:] + ("" if action.endswith(".") else "."))
        else:
            parts.append(f"Depict them {action[0].lower()}{action[1:]}.")

    if scene.location:
        loc = scene.location.strip().rstrip(".")
        parts.append(f"Setting: {loc}")

    if scene.camera:
        cam = scene.camera.strip().rstrip(".")
        parts.append(cam)

    style_hint = _style_edit_hint(style)
    if style_hint:
        parts.append(style_hint)

    return " ".join(parts)


def _style_edit_hint(style: dict[str, Any]) -> str:
    name = style.get("name", "")
    hints = {
        "anime": (
            "Render as high-quality anime illustration with clean cel-shading, expressive "
            "eyes, detailed hair and clothing, and cinematic lighting."
        ),
        "realistic": (
            "Render as photorealistic illustration with natural lighting and detailed textures."
        ),
        "test_minimal": (
            "Render as simple flat illustration with clean lines and limited colors."
        ),
        "tech_minimal": (
            "Render as clean minimal tech illustration with limited colors and simple shapes."
        ),
    }
    if name in hints:
        return hints[name]
    raw = style.get("style_prompt", "")
    if raw:
        flat = " ".join(str(raw).split())[:200]
        return f"Render in this style: {flat}"
    return ""


def primary_character_for_scene(scene: Scene) -> str | None:
    if scene.characters:
        return scene.characters[0]
    return None
