"""Deterministic caption compositing for thumbnails.

Image models spell probabilistically — a "letter-perfect" prompt lock reduces
misspellings but never eliminates them. So the diffusion pass renders art with a
deliberately clean plate, and the caption is drawn here in a real font: correct
spelling by construction, plus exact control over colour, size and safe zones.

Layout follows docs/thumbnail-research.md: everything inside the central
1100x620 safe area, nothing in the bottom 15% band or the bottom-right corner
where YouTube stamps the duration.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from content_machine.models import ThumbnailPlan

# Heavy sans-serif faces, best first. Impact and Arial Black are the two the CTR
# research names; the DejaVu fallback keeps this working off macOS.
_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Black.ttf",
)

# ink RGB + outline RGB. Outline is what keeps the caption legible against the
# art in both YouTube light and dark mode.
_INK: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "yellow": ((255, 214, 10), (0, 0, 0)),
    "white": ((255, 255, 255), (0, 0, 0)),
    "crimson": ((198, 28, 38), (255, 255, 255)),
    "cyan": ((34, 226, 245), (0, 0, 0)),
    "navy": ((16, 34, 92), (255, 255, 255)),
    "black": ((10, 10, 10), (255, 255, 255)),
}

# Caption boxes as canvas fractions (x0, y0, x1, y1). All sit inside the central
# 1100x620 safe area; none reaches the bottom 15% band (y >= 0.85) and none
# touches the bottom-right duration stamp. `lower_right` is deliberately absent.
_BOXES: dict[str, tuple[float, float, float, float]] = {
    "upper_left": (0.07, 0.07, 0.62, 0.40),
    "upper_center": (0.12, 0.07, 0.88, 0.36),
    "upper_right": (0.38, 0.07, 0.93, 0.40),
    "left_middle": (0.07, 0.30, 0.60, 0.68),
    "lower_left": (0.07, 0.50, 0.62, 0.84),
}

_DEFAULT_COLOR = "yellow"
_DEFAULT_ANCHOR = "upper_left"

# Headline should land ~150-200px tall on a 1280x720 canvas; the floor stops a
# long hook shrinking into unreadability rather than wrapping.
_MAX_FONT_FRACTION = 0.30
_MIN_FONT_FRACTION = 0.085
_STROKE_RATIO = 0.11
_LINE_SPACING = 0.92


def resolve_font_path(explicit: str | None = None) -> str:
    """First readable heavy sans face, or an explicit override."""
    if explicit:
        if not Path(explicit).is_file():
            raise FileNotFoundError(f"Thumbnail font not found: {explicit}")
        return explicit
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "No heavy sans-serif font found for thumbnail captions. Set "
        "thumbnail.font_path in config to a .ttf file."
    )


def _line_splits(text: str) -> list[list[str]]:
    """Candidate line arrangements: one line, then the most balanced 2-line split."""
    words = text.split()
    splits = [[" ".join(words)]]
    if len(words) > 1:
        # Balance by character count so neither line dominates.
        best = min(
            range(1, len(words)),
            key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))),
        )
        splits.append([" ".join(words[:best]), " ".join(words[best:])])
    return splits


def _measure(
    lines: list[str], font: ImageFont.FreeTypeFont, stroke: int
) -> tuple[int, int, int]:
    """(block width, block height, per-line advance) for a stacked text block."""
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    width = 0
    line_h = 0
    for line in lines:
        box = probe.textbbox((0, 0), line, font=font, stroke_width=stroke)
        width = max(width, box[2] - box[0])
        line_h = max(line_h, box[3] - box[1])
    if not lines:
        return 0, 0, 0
    advance = int(line_h / _LINE_SPACING)
    total = line_h + advance * (len(lines) - 1)
    return width, total, advance


def _fit(
    text: str, font_path: str, box_w: int, box_h: int, canvas_h: int
) -> tuple[list[str], ImageFont.FreeTypeFont, int]:
    """Largest font size whose arrangement fits the box. Prefers fewer lines."""
    hi = int(canvas_h * _MAX_FONT_FRACTION)
    lo = max(8, int(canvas_h * _MIN_FONT_FRACTION))
    best: tuple[list[str], ImageFont.FreeTypeFont, int] | None = None
    best_size = -1

    for lines in _line_splits(text):
        low, high, chosen = lo, hi, None
        while low <= high:
            mid = (low + high) // 2
            font = ImageFont.truetype(font_path, mid)
            stroke = max(1, int(mid * _STROKE_RATIO))
            w, h, _ = _measure(lines, font, stroke)
            if w <= box_w and h <= box_h:
                chosen = (mid, font, stroke)
                low = mid + 1
            else:
                high = mid - 1
        # Strictly greater keeps the earlier (fewer-line) arrangement on a tie.
        if chosen and chosen[0] > best_size:
            best_size = chosen[0]
            best = (lines, chosen[1], chosen[2])

    if best is None:
        # Nothing fit even at the floor — use the floor and let it sit tight.
        lines = _line_splits(text)[-1]
        font = ImageFont.truetype(font_path, lo)
        best = (lines, font, max(1, int(lo * _STROKE_RATIO)))
    return best


def save_within_budget(img: Image.Image, dest: Path, max_bytes: int | None) -> Path:
    """Write a PNG, shrinking the palette if YouTube's 2 MB cap would be missed.

    The upload sets mimetype image/png, so the format is fixed; palette
    quantisation is the only lever that keeps a detailed illustration under the
    cap without changing the artifact contract.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, optimize=True)
    if not max_bytes or dest.stat().st_size <= max_bytes:
        return dest

    for colors in (256, 128, 64):
        img.convert("RGB").quantize(colors=colors, method=Image.Quantize.MEDIANCUT).save(
            dest, optimize=True
        )
        if dest.stat().st_size <= max_bytes:
            print(
                f"Thumbnail quantised to {colors} colours to fit "
                f"{max_bytes / 2**20:.1f} MB ({dest.stat().st_size / 2**20:.2f} MB)",
                flush=True,
            )
            return dest

    print(
        f"Warning: {dest.name} is {dest.stat().st_size / 2**20:.2f} MB, over the "
        f"{max_bytes / 2**20:.1f} MB YouTube thumbnail limit — the upload may reject it.",
        flush=True,
    )
    return dest


def region_busyness(img: Image.Image, frac: tuple[float, float, float, float]) -> float:
    """How much detail sits in one candidate caption box. Lower is emptier.

    Combines tonal spread with edge energy, so both a busy texture and a hard
    silhouette (a face, a horizon) score high.
    """
    import numpy as np

    w, h = img.size
    x0, y0, x1, y1 = (
        int(frac[0] * w), int(frac[1] * h), int(frac[2] * w), int(frac[3] * h)
    )
    crop = img.convert("L").crop((x0, y0, x1, y1))
    a = np.asarray(crop, dtype=float)
    if a.size == 0:
        return float("inf")
    gx = np.abs(np.diff(a, axis=1)).mean() if a.shape[1] > 1 else 0.0
    gy = np.abs(np.diff(a, axis=0)).mean() if a.shape[0] > 1 else 0.0
    return float(a.std() + 4.0 * (gx + gy))


def pick_anchor(img: Image.Image, preferred: str | None = None) -> str:
    """Choose the emptiest safe region for the caption.

    The planner's ``text_anchor`` is only a hint. Asking the image model to
    reserve a region tends to backfire — it satisfies "no face under the letters"
    by removing the face from frame entirely, losing the strongest CTR element
    there is. Choosing the anchor from the *rendered* image instead lets the
    prompt demand a big visible face and still guarantees the text lands on
    empty space.

    The hint wins ties within 10%, so a deliberate choice is respected when the
    image genuinely has room for it.
    """
    scores = {name: region_busyness(img, frac) for name, frac in _BOXES.items()}
    best = min(scores, key=lambda k: scores[k])
    if preferred in scores and scores[preferred] <= scores[best] * 1.10:
        return preferred
    return best


def composite_overlay_text(
    image_path: Path,
    plan: ThumbnailPlan,
    dest: Path | None = None,
    *,
    font_path: str | None = None,
    resize_to: tuple[int, int] | None = None,
    max_bytes: int | None = None,
    auto_anchor: bool = True,
) -> Path:
    """Draw plan.overlay_text onto the rendered art and save.

    Colour comes from the plan's per-video treatment. Placement is measured from
    the rendered image by default (see pick_anchor) with the plan's anchor as a
    hint, so the caption never lands on the subject.

    The caption is drawn at the render's native size and only then downscaled to
    ``resize_to`` — text stays crisper than compositing at the smaller size.
    """
    text = " ".join(plan.overlay_text.split()).strip().upper()
    if not text:
        raise ValueError("Cannot composite an empty overlay_text.")

    dest = dest or image_path
    resolved_font = resolve_font_path(font_path)
    ink, outline = _INK.get(plan.text_color, _INK[_DEFAULT_COLOR])

    with Image.open(image_path) as probe:
        anchor = (
            pick_anchor(probe.convert("RGB"), plan.text_anchor)
            if auto_anchor
            else plan.text_anchor
        )
    if anchor != plan.text_anchor:
        print(
            f"Caption anchor: {anchor} (planned {plan.text_anchor}; "
            f"moved to the emptiest safe region)",
            flush=True,
        )
    frac = _BOXES.get(anchor, _BOXES[_DEFAULT_ANCHOR])

    with Image.open(image_path) as src:
        img = src.convert("RGB")
    w, h = img.size
    x0, y0, x1, y1 = (
        int(frac[0] * w),
        int(frac[1] * h),
        int(frac[2] * w),
        int(frac[3] * h),
    )
    box_w, box_h = x1 - x0, y1 - y0

    lines, font, stroke = _fit(text, resolved_font, box_w, box_h, h)
    draw = ImageDraw.Draw(img)
    text_w, text_h, advance = _measure(lines, font, stroke)

    # Centre the block inside its box; left-edge anchors stay flush left so the
    # caption reads as deliberately placed rather than floating.
    if anchor == "upper_center":
        start_x = x0 + (box_w - text_w) // 2
    elif anchor == "upper_right":
        start_x = x1 - text_w
    else:
        start_x = x0
    start_y = y0 + (box_h - text_h) // 2

    for i, line in enumerate(lines):
        draw.text(
            (start_x, start_y + i * advance),
            line,
            font=font,
            fill=ink,
            stroke_width=stroke,
            stroke_fill=outline,
        )

    if resize_to and tuple(img.size) != tuple(resize_to):
        img = img.resize(resize_to, Image.LANCZOS)
    return save_within_budget(img, dest, max_bytes)
