from __future__ import annotations

import json
from pathlib import Path

from content_machine.llm_client import LLMClient
from content_machine.models import KenBurnsSpec, MotionSpec, SceneManifest


def plan_motion(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> list[MotionSpec]:
    specs_dir = project_dir / "motion_specs"
    specs_dir.mkdir(parents=True, exist_ok=True)

    manifest = SceneManifest.model_validate_json(
        (project_dir / "scene_manifest.json").read_text()
    )

    try:
        LLMClient().require_configured_model()
        specs: list[MotionSpec] = []
        for scene in manifest.scenes:
            path = specs_dir / f"scene_{scene.id:03d}_motion.json"
            if path.exists() and not force:
                specs.append(MotionSpec.model_validate_json(path.read_text()))
                continue
            spec = _plan_scene(scene)
            path.write_text(spec.model_dump_json(indent=2))
            specs.append(spec)
        return specs
    finally:
        if unload_after:
            LLMClient().unload_models()


def _plan_scene(scene) -> MotionSpec:
    llm = LLMClient()
    system = (
        "Return JSON for Ken Burns camera motion: "
        "{\"ken_burns\": {\"zoom\": 1.08, \"pan_x\": \"left_to_right|right_to_left|none\", "
        "\"pan_y\": \"top_to_bottom|bottom_to_top|none\", \"speed\": \"slow|medium|fast\"}}"
    )
    user = json.dumps({"scene": scene.model_dump()}, indent=2)
    data = llm.complete_json(system, user)
    kb = KenBurnsSpec(**data.get("ken_burns", {}))
    return MotionSpec(scene_id=scene.id, duration=scene.end - scene.start, ken_burns=kb)
