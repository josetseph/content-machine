from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from content_machine.models import ThumbnailPlan
from content_machine.thumbnail_text import (
    _BOXES,
    _fit,
    _line_splits,
    composite_overlay_text,
    resolve_font_path,
    save_within_budget,
)


def _plan(**overrides) -> ThumbnailPlan:
    base = dict(
        overlay_text="HE SLEPT",
        image_prompt="whatever",
        seed=1,
        shot_type="closeup_reaction",
        emotion="slack-jawed disbelief",
        curiosity_gap="The result stays off frame.",
        text_color="yellow",
        text_anchor="upper_left",
    )
    base.update(overrides)
    return ThumbnailPlan(**base)


def _canvas(tmp_path: Path, color=(40, 90, 140)) -> Path:
    path = tmp_path / "thumbnail_raw.png"
    Image.new("RGB", (1280, 720), color).save(path)
    return path


def test_line_splits_balances_two_lines():
    assert _line_splits("HE SLEPT") == [["HE SLEPT"], ["HE", "SLEPT"]]
    assert _line_splits("GONE") == [["GONE"]]


def test_fit_prefers_one_line_and_respects_box():
    font_path = resolve_font_path()
    lines, font, stroke = _fit("HE SLEPT", font_path, 700, 230, 720)
    assert len(lines) == 1
    assert stroke >= 1
    assert font.size <= int(720 * 0.30)


def test_fit_wraps_when_the_box_is_narrow():
    font_path = resolve_font_path()
    wide, _, _ = _fit("HE SLEPT", font_path, 900, 400, 720)
    narrow, _, _ = _fit("HE SLEPT", font_path, 240, 400, 720)
    assert len(wide) == 1
    assert len(narrow) == 2


def test_composite_writes_to_dest_and_leaves_render_untouched(tmp_path: Path):
    render = _canvas(tmp_path)
    before = render.read_bytes()
    dest = tmp_path / "thumbnail.png"

    out = composite_overlay_text(render, _plan(), dest)

    assert out == dest
    assert dest.exists()
    assert render.read_bytes() == before, "source render must not be mutated"


def test_composite_is_idempotent(tmp_path: Path):
    """Re-running must not double-draw — the caption always comes off the raw render."""
    render = _canvas(tmp_path)
    dest = tmp_path / "thumbnail.png"

    composite_overlay_text(render, _plan(), dest)
    first = dest.read_bytes()
    composite_overlay_text(render, _plan(), dest)

    assert dest.read_bytes() == first


def test_composite_actually_draws_the_ink_color(tmp_path: Path):
    render = _canvas(tmp_path, color=(20, 20, 20))
    dest = tmp_path / "thumbnail.png"
    composite_overlay_text(render, _plan(text_color="crimson"), dest)

    with Image.open(dest) as img:
        colors = {c for _, c in img.getcolors(maxcolors=1_000_000)}
    assert (198, 28, 38) in colors, "crimson ink must be present"
    assert (255, 255, 255) in colors, "white outline must be present"


def test_composite_respects_the_anchor(tmp_path: Path):
    """Different anchors put ink in different halves of the canvas."""
    dest_a = tmp_path / "a.png"
    dest_b = tmp_path / "b.png"
    composite_overlay_text(_canvas(tmp_path), _plan(text_anchor="upper_left"), dest_a)
    composite_overlay_text(_canvas(tmp_path), _plan(text_anchor="lower_left"), dest_b)

    def ink_rows(path: Path) -> set[int]:
        with Image.open(path) as img:
            px = img.load()
            return {
                y
                for y in range(0, 720, 4)
                for x in range(0, 1280, 4)
                if px[x, y] == (255, 214, 10)
            }

    top, bottom = ink_rows(dest_a), ink_rows(dest_b)
    assert top and bottom
    assert max(top) < min(bottom)


def test_every_anchor_box_clears_the_youtube_overlays():
    """Nothing may reach the bottom 15% band or the bottom-right timestamp."""
    for name, (x0, y0, x1, y1) in _BOXES.items():
        assert y1 <= 0.85, f"{name} reaches into the mobile title band"
        assert not (y1 > 0.70 and x1 > 0.75), f"{name} collides with the duration stamp"
        assert 0.06 <= x0 and x1 <= 0.94, f"{name} leaves the horizontal safe area"
        assert y0 >= 0.06, f"{name} leaves the vertical safe area"


def test_composite_rejects_empty_overlay(tmp_path: Path):
    with pytest.raises(ValueError, match="empty overlay_text"):
        composite_overlay_text(_canvas(tmp_path), _plan(overlay_text="   "))


def test_composite_downscales_to_upload_size(tmp_path: Path):
    """Render at video resolution, upload at 720p — one render, both uses."""
    render = tmp_path / "thumbnail_raw.png"
    Image.new("RGB", (1920, 1080), (40, 90, 140)).save(render)
    dest = tmp_path / "thumbnail.png"

    composite_overlay_text(render, _plan(), dest, resize_to=(1280, 720))

    with Image.open(dest) as img:
        assert img.size == (1280, 720)
    with Image.open(render) as img:
        assert img.size == (1920, 1080), "render must stay at full size for the intro"


def test_caption_scales_with_canvas(tmp_path: Path):
    """Anchor boxes are canvas fractions, so 1080p places the caption the same."""
    small = tmp_path / "small.png"
    big = tmp_path / "big.png"
    Image.new("RGB", (1280, 720), (20, 20, 20)).save(small)
    Image.new("RGB", (1920, 1080), (20, 20, 20)).save(big)
    out_s, out_b = tmp_path / "s_out.png", tmp_path / "b_out.png"
    composite_overlay_text(small, _plan(), out_s)
    composite_overlay_text(big, _plan(), out_b)

    def ink_extent(path: Path) -> tuple[float, float]:
        with Image.open(path) as img:
            w, h = img.size
            px = img.load()
            pts = [
                (x / w, y / h)
                for y in range(0, h, 4)
                for x in range(0, w, 4)
                if px[x, y] == (255, 214, 10)
            ]
        return min(p[0] for p in pts), min(p[1] for p in pts)

    sx, sy = ink_extent(out_s)
    bx, by = ink_extent(out_b)
    assert abs(sx - bx) < 0.03 and abs(sy - by) < 0.03


def _illustration(w: int = 1280, h: int = 720) -> Image.Image:
    """Smooth gradients + shapes — representative of the stills this pipeline makes."""
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = (30 + x * 200 // w, 60 + y * 150 // h, 120 + (x + y) * 80 // (w + h))
    d = ImageDraw.Draw(img)
    d.ellipse([w * 0.5, h * 0.3, w * 0.9, h * 0.95], fill=(210, 170, 120))
    d.ellipse([w * 0.1, h * 0.1, w * 0.3, h * 0.4], fill=(250, 240, 200))
    return img


def test_realistic_thumbnail_fits_the_youtube_cap_untouched(tmp_path: Path):
    """The real requirement: a 720p still lands under 2 MB without degrading."""
    dest = tmp_path / "thumbnail.png"
    save_within_budget(_illustration(), dest, 2_097_152)
    assert dest.stat().st_size <= 2_097_152
    with Image.open(dest) as out:
        assert out.mode == "RGB", "no needless quantisation"


def test_save_within_budget_quantises_when_over_cap(tmp_path: Path):
    img = _illustration()
    baseline = tmp_path / "baseline.png"
    img.save(baseline, optimize=True)

    dest = tmp_path / "capped.png"
    cap = int(baseline.stat().st_size * 0.6)
    save_within_budget(img, dest, cap)

    assert dest.stat().st_size < baseline.stat().st_size, "quantisation must shrink it"
    with Image.open(dest) as out:
        assert out.mode == "P", "over-cap images fall back to a palette"


def test_save_within_budget_warns_rather_than_failing_when_impossible(tmp_path: Path, capsys):
    """An incompressible image must still produce a file — upload treats a bad
    thumbnail as a warning, so never raise here."""
    import random

    random.seed(0)
    img = Image.new("RGB", (400, 400))
    img.putdata([
        (random.randrange(256), random.randrange(256), random.randrange(256))
        for _ in range(400 * 400)
    ])
    dest = tmp_path / "noise.png"
    save_within_budget(img, dest, 1_000)

    assert dest.exists()
    assert "over the" in capsys.readouterr().out


def _split_canvas(tmp_path: Path, busy_side: str) -> Path:
    """Flat sky on one side, heavy detail on the other — like a real thumbnail."""
    img = Image.new("RGB", (1280, 720), (150, 180, 215))
    d = ImageDraw.Draw(img)
    x0 = 640 if busy_side == "right" else 0
    for i in range(0, 640, 7):          # high-frequency detail = a subject
        d.line([(x0 + i, 60), (x0 + i + 4, 660)], fill=(40, 30, 20), width=3)
    path = tmp_path / f"busy_{busy_side}.png"
    img.save(path)
    return path


def test_pick_anchor_avoids_the_busy_side(tmp_path: Path):
    from content_machine.thumbnail_text import pick_anchor

    with Image.open(_split_canvas(tmp_path, "right")) as img:
        assert pick_anchor(img.convert("RGB")) in {"upper_left", "left_middle", "lower_left"}
    with Image.open(_split_canvas(tmp_path, "left")) as img:
        assert pick_anchor(img.convert("RGB")) in {"upper_right", "upper_center"}


def test_pick_anchor_moves_off_a_planned_anchor_that_covers_the_subject(tmp_path: Path):
    """The exact failure seen in production: text planned upper_left, subject on
    the left, caption landing on the face."""
    from content_machine.thumbnail_text import pick_anchor

    with Image.open(_split_canvas(tmp_path, "left")) as img:
        assert pick_anchor(img.convert("RGB"), "upper_left") != "upper_left"


def test_pick_anchor_respects_the_hint_on_a_flat_image(tmp_path: Path):
    from content_machine.thumbnail_text import pick_anchor

    flat = tmp_path / "flat.png"
    Image.new("RGB", (1280, 720), (120, 140, 170)).save(flat)
    with Image.open(flat) as img:
        assert pick_anchor(img.convert("RGB"), "lower_left") == "lower_left"


def test_composite_moves_the_caption_off_the_subject(tmp_path: Path):
    """End to end: planned upper_left, subject on the left → ink lands right."""
    render = _split_canvas(tmp_path, "left")
    dest = tmp_path / "out.png"
    composite_overlay_text(render, _plan(text_anchor="upper_left"), dest)

    with Image.open(dest) as img:
        px = img.load()
        xs = [x for y in range(0, 720, 4) for x in range(0, 1280, 4)
              if px[x, y] == (255, 214, 10)]
    assert xs, "caption must be drawn"
    xs.sort()
    median_x = xs[len(xs) // 2]
    assert median_x > 640, (
        f"caption mass should sit right of centre, away from the left-hand "
        f"subject (median x={median_x})"
    )


def test_auto_anchor_can_be_disabled(tmp_path: Path):
    render = _split_canvas(tmp_path, "left")
    dest = tmp_path / "out.png"
    composite_overlay_text(
        render, _plan(text_anchor="upper_left"), dest, auto_anchor=False
    )
    with Image.open(dest) as img:
        px = img.load()
        xs = [x for y in range(0, 720, 4) for x in range(0, 1280, 4)
              if px[x, y] == (255, 214, 10)]
    assert min(xs) < 300, "with auto-anchor off the plan's anchor is honoured"
