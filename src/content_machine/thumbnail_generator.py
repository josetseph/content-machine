from __future__ import annotations

from pathlib import Path

from PIL import Image

from content_machine import paths
from content_machine.config import load_config
from content_machine.image_client import get_image_client, resolve_image_backend
from content_machine.models import ImageJob, ThumbnailPlan
from content_machine.thumbnail_planner import (
    load_thumbnail_plan,
    renders_text_in_image,
    thumbnail_plan_path,
)
from content_machine.thumbnail_text import composite_overlay_text, save_within_budget


def thumbnails_dir(project_dir: Path) -> Path:
    """Per-profile thumbnail directory (a 16:9 plate is not a 9:16 plate)."""
    return paths.profile_render_dir(project_dir)


def thumbnail_image_path(project_dir: Path) -> Path:
    """Final upload artifact — captioned."""
    return paths.thumbnail(project_dir)


def thumbnail_render_path(project_dir: Path) -> Path:
    """Where ComfyUI writes the art — full video resolution, no caption.

    Kept separate from the captioned upload artifact for two reasons: re-running
    never draws the caption twice, and this plate doubles as the opening frame of
    the video intro (it is the exact image the viewer clicked, minus the text).
    """
    return paths.thumbnail_raw(project_dir)


def _upload_size() -> tuple[tuple[int, int] | None, int | None]:
    cfg = load_config().get("thumbnail") or {}
    w, h = cfg.get("upload_width"), cfg.get("upload_height")
    max_bytes = cfg.get("max_upload_bytes")
    size = (int(w), int(h)) if w and h else None
    return size, int(max_bytes) if max_bytes else None


def apply_overlay_text(project_dir: Path, plan: ThumbnailPlan, render: Path) -> Path:
    """Produce the upload artifact from the full-resolution render.

    Composite mode draws the caption in a real font; baked mode just downscales
    the model's own lettering. Either way the result is `thumbnail.png` at upload
    size, and `render` is left untouched for the video intro.
    """
    dest = thumbnail_image_path(project_dir)
    resize_to, max_bytes = _upload_size()
    cfg = load_config().get("thumbnail") or {}

    if renders_text_in_image():
        with Image.open(render) as src:
            img = src.convert("RGB")
        if resize_to and tuple(img.size) != tuple(resize_to):
            img = img.resize(resize_to, Image.LANCZOS)
        out = save_within_budget(img, dest, max_bytes)
        print(f"Thumbnail (baked caption) → {out}", flush=True)
        return out

    out = composite_overlay_text(
        render,
        plan,
        dest,
        font_path=cfg.get("font_path") or None,
        resize_to=resize_to,
        max_bytes=max_bytes,
    )
    print(
        f"Composited caption {plan.overlay_text!r} "
        f"({plan.text_color} @ {plan.text_anchor}) → {out}",
        flush=True,
    )
    return out


def build_thumbnail_job(
    project_dir: Path,
    plan: ThumbnailPlan | None = None,
) -> ImageJob:
    plan = plan or load_thumbnail_plan(project_dir)
    cfg = load_config().get("thumbnail", {})
    width = int(cfg.get("width", 1280))
    height = int(cfg.get("height", 720))

    return ImageJob(
        scene_id=0,
        prompt=plan.image_prompt.strip(),
        seed=plan.seed,
        filename="thumbnail",
        width=width,
        height=height,
    )


def finish_thumbnail(project_dir: Path) -> Path:
    """Apply the planned lettering to an already-rendered thumbnail plate.

    Split out so the plate can be produced in someone else's batch — on a motion
    run it rides along with the character plates, which is one model load rather
    than two — while the overlay still happens here.
    """
    plan = load_thumbnail_plan(project_dir)
    render = thumbnail_render_path(project_dir)
    if not render.exists():
        raise FileNotFoundError(
            f"No rendered thumbnail plate at {render}. It should have come from "
            "the image batch."
        )
    return apply_overlay_text(project_dir, plan, render)


def generate_thumbnail(
    project_dir: Path,
    force: bool = False,
    seed: int | None = None,
) -> Path:
    """Render thumbnail.png via ComfyUI from thumbnail_plan.json."""
    if not thumbnail_plan_path(project_dir).exists():
        raise FileNotFoundError(
            f"Missing {thumbnail_plan_path(project_dir)}. Run plan-thumbnail first."
        )

    dest = thumbnail_image_path(project_dir)
    if dest.exists() and not force and seed is None:
        return dest

    plan = load_thumbnail_plan(project_dir)
    if seed is not None:
        plan = plan.model_copy(update={"seed": int(seed)})
        # Persist so a later --force without --seed can reproduce this render.
        thumbnail_plan_path(project_dir).write_text(plan.model_dump_json(indent=2))

    backend_name = resolve_image_backend()
    job = build_thumbnail_job(project_dir, plan)
    client = get_image_client()
    if not client.health_check():
        raise RuntimeError("ComfyUI is not reachable. Start ComfyUI before generate-thumbnail.")

    print(f"Generating thumbnail ({backend_name}, seed={job.seed})...", flush=True)
    # Only clear ComfyUI scratch on an explicit fresh render; a plain retry
    # after a crash resumes from completed phases instead of restarting.
    fresh = force or seed is not None
    render = thumbnail_render_path(project_dir)
    path, _ = client.generate_image(job, render, force=fresh, project_dir=project_dir)
    return apply_overlay_text(project_dir, plan, path)
