from __future__ import annotations

from pathlib import Path

from content_machine.config import load_config
from content_machine.image_client import get_image_client, resolve_image_backend
from content_machine.models import ImageJob, ThumbnailPlan
from content_machine.thumbnail_planner import load_thumbnail_plan, thumbnail_plan_path


def thumbnail_image_path(project_dir: Path) -> Path:
    return project_dir / "thumbnail.png"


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
    path, _ = client.generate_image(job, dest, force=fresh, project_dir=project_dir)
    return path
