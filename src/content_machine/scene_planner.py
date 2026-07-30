from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from content_machine.characters import (
    character_description,
    character_token,
    characters_in_text,
    load_project_characters,
    plan_characters_from_script,
)
from content_machine.config import load_config
from content_machine.cue_timing import (
    build_display_windows,
    resolve_cues,
    script_slice_between,
    split_long_holds,
    timeline_duration,
)
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import (
    DEFINITIVE_VISUAL_RULES,
    SCENE_CONTINUITY_RULES,
    SCENE_IMAGE_FIELD_GUIDE,
    STILL_IMAGE_CONTEXT,
    Z_IMAGE_PROMPT_RULES,
)
from content_machine.models import AlignedTiming, Scene, SceneManifest, SentenceTiming
from content_machine.project_style import load_project_style
from content_machine.prompt_builder import collapse_inline_sheets_to_tokens

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

_SCENE_DETAIL_SYSTEM = (
    "Plan ONE still-image scene for a YouTube video. "
    f"{STILL_IMAGE_CONTEXT} "
    f"{Z_IMAGE_PROMPT_RULES} "
    f"{SCENE_IMAGE_FIELD_GUIDE} "
    f"{SCENE_CONTINUITY_RULES} "
    "You are given the FULL script and the complete scene map (all scenes in order) "
    "for global context, but you must plan ONLY current_scene_index. "
    'Return JSON only: {"scene": {...}}. '
    "The scene object fields: characters, positive_prompt, negative_prompt. "
    "Do NOT include id, start, end, cue_text, narration, or sentence_ids — those are set. "
    "positive_prompt = the FULL labeled 6-part Z-Image prompt "
    "(1. Subject … 6. Constraints) with Character A/B lines. "
    "In Subject, use character_tokens with Character A/B labels "
    "(one character fully done before the next). Never invent appearance — only "
    "pose/expression/placement. "
    "Use style_prompt verbatim as the Style block north star. "
    "Use only character names from characters_available. "
    "Resolve pronouns to the matching [character_token] in Subject. "
    "Do NOT describe motion, animation, or video — describe one still frame only. "
    f"{DEFINITIVE_VISUAL_RULES} {_JSON_ONLY}"
)


def plan_scenes(
    project_dir: Path,
    max_scenes: int | None = None,
    force: bool = False,
    unload_after: bool = True,
) -> SceneManifest:
    """Plan scene cues + labeled still prompts for ComfyUI (zimage / krea2)."""
    out = project_dir / "scene_manifest.json"
    try:
        if out.exists() and not force:
            print(f"Skipping plan-scenes (exists): {out}", flush=True)
            return SceneManifest.model_validate_json(out.read_text())

        print("Planning scenes (cues + still prompts)...", flush=True)
        aligned = AlignedTiming.model_validate_json(
            (project_dir / "aligned_timing.json").read_text()
        )
        if not aligned.words:
            raise RuntimeError(
                "aligned_timing.json has no word timings. Re-run align "
                "(cue-based planning needs word-level timestamps)."
            )
        cfg = load_config()["scene_planner"]
        limit = max_scenes  # None → LLM decides within density/hold caps

        project_chars = load_project_characters(project_dir)
        if not project_chars:
            project_chars = plan_characters_from_script(
                project_dir, force=False, unload_after=False
            )

        char_map = {
            name: character_description(data) for name, data in project_chars.items()
        }
        style_data = load_project_style(project_dir)
        style_name = style_data.get("name", "custom")

        LLMClient().require_configured_model()
        manifest = _plan_cue_based(
            aligned,
            style_name,
            style_data,
            char_map,
            project_chars,
            cfg,
            max_scenes=limit,
        )

        out.write_text(manifest.model_dump_json(indent=2))
        print(f"Planned {len(manifest.scenes)} scenes → {out}", flush=True)
        return manifest
    finally:
        if unload_after:
            LLMClient().unload_models()


def regenerate_scene_prompt(
    project_dir: Path,
    scene_query: str,
    note: str | None = None,
    unload_after: bool = True,
) -> Scene:
    """Re-run image-prompt LLM for ONE scene; keep timings/cue/narration."""
    out = project_dir / "scene_manifest.json"
    if not out.exists():
        raise FileNotFoundError(f"Missing {out}. Run plan-scenes first.")

    try:
        manifest = SceneManifest.model_validate_json(out.read_text())
        scene = _resolve_scene(manifest, scene_query)
        style_data = load_project_style(project_dir)
        project_chars = load_project_characters(project_dir)
        char_map = {
            name: character_description(data) for name, data in project_chars.items()
        }

        print(
            f"Re-planning still prompt for scene {scene.id} "
            f"(cue={scene.cue_text!r}, {scene.start:.2f}–{scene.end:.2f}s)...",
            flush=True,
        )
        if note and note.strip():
            print(f"Revision note: {note.strip()}", flush=True)

        if not project_chars:
            raise RuntimeError(
                f"No characters in {project_dir / 'characters'}. Run plan-characters first."
            )

        aligned = AlignedTiming.model_validate_json(
            (project_dir / "aligned_timing.json").read_text()
        )

        LLMClient().require_configured_model()
        full_script = _full_script_text(aligned.sentences)
        scene_map = [
            {
                "index": s.id,
                "cue_text": s.cue_text,
                "narration": s.narration,
                "start": s.start,
                "end": s.end,
            }
            for s in manifest.scenes
        ]
        updated = _detail_one_scene(
            style_data=style_data,
            characters=char_map,
            project_chars=project_chars,
            full_script=full_script,
            scene_map=scene_map,
            index=scene.id,
            total=len(manifest.scenes),
            cue_text=scene.cue_text,
            narration=scene.narration,
            start=scene.start,
            end=scene.end,
            sentence_ids=list(scene.sentence_ids),
            previous_positive_prompt=scene.positive_prompt,
            previous_negative_prompt=scene.negative_prompt,
            revision_note=note,
        )
        updated.id = scene.id
        updated.start = scene.start
        updated.end = scene.end
        updated.narration = scene.narration
        updated.cue_text = scene.cue_text
        updated.sentence_ids = list(scene.sentence_ids)

        for i, s in enumerate(manifest.scenes):
            if s.id == scene.id:
                manifest.scenes[i] = updated
                break
        else:
            raise RuntimeError(f"Scene id {scene.id} not found while saving.")

        out.write_text(manifest.model_dump_json(indent=2))
        print(f"Updated scene {updated.id} prompt → {out}", flush=True)
        return updated
    finally:
        if unload_after:
            LLMClient().unload_models()


def _resolve_scene(manifest: SceneManifest, query: str) -> Scene:
    """Resolve #N / N / scene_00N to a Scene."""
    q = query.strip()
    if not manifest.scenes:
        raise ValueError("scene_manifest.json has no scenes")

    if q.lower().endswith(".png"):
        q = q[:-4]
    if q.lower().startswith("scene_"):
        rest = q[6:]
        if rest.isdigit():
            sid = int(rest)
            for scene in manifest.scenes:
                if scene.id == sid:
                    return scene
            raise ValueError(f"No scene with id {sid}")
        raise ValueError(f"Cannot parse scene filename {query!r}")

    idx_str = q[1:] if q.startswith("#") else q
    if idx_str.isdigit():
        idx = int(idx_str)
        # 1-based list index
        if 1 <= idx <= len(manifest.scenes):
            return manifest.scenes[idx - 1]
        # bare scene id
        for scene in manifest.scenes:
            if scene.id == idx:
                return scene
        raise ValueError(
            f"Scene index/id {idx} not found (1..{len(manifest.scenes)} or scene id)."
        )

    raise ValueError(
        f"Cannot resolve scene {query!r}. Try '#9', '9', or 'scene_008'."
    )


def _plan_cue_based(
    aligned: AlignedTiming,
    style: str,
    style_data: dict[str, Any],
    characters: dict[str, str],
    project_chars: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    max_scenes: int | None,
) -> SceneManifest:
    sentences = aligned.sentences
    full_script = _full_script_text(sentences)
    audio_duration = timeline_duration(aligned)
    max_per_minute = int(cfg.get("max_scenes_per_minute", 12))
    max_hold_sec = float(cfg.get("max_hold_sec", 7.0))

    cue_texts = _plan_cues(
        sentences=sentences,
        full_script=full_script,
        characters=characters,
        style=style,
        audio_duration=audio_duration,
        max_per_minute=max_per_minute,
        max_hold_sec=max_hold_sec,
        max_scenes=max_scenes,
    )
    print(f"LLM proposed {len(cue_texts)} display cues; resolving against words...", flush=True)

    # Ensure we can resolve; may insert mid-cues for long holds.
    cue_texts = split_long_holds(
        cue_texts,
        aligned.words,
        audio_duration=audio_duration,
        max_hold_sec=max_hold_sec,
    )
    resolved = resolve_cues(cue_texts, aligned.words)
    windows = build_display_windows(
        resolved, audio_duration=audio_duration, lead_with_first=True
    )

    beat_specs: list[dict[str, Any]] = []
    for i, (cue, window) in enumerate(zip(resolved, windows)):
        next_word = (
            resolved[i + 1].word_index if i + 1 < len(resolved) else None
        )
        narration, sentence_ids = script_slice_between(
            aligned.words, sentences, cue.word_index, next_word
        )
        beat_specs.append(
            {
                "index": i,
                "cue_text": cue.cue_text,
                "narration": narration,
                "sentence_ids": sentence_ids,
                "start": window[0],
                "end": window[1],
                "word_index": cue.word_index,
            }
        )

    scenes = _detail_scenes(
        beat_specs, style_data, characters, project_chars, full_script
    )
    _validate_scenes(scenes)
    return SceneManifest(scenes=scenes, characters=characters, style=style)


def _full_script_text(sentences: list[SentenceTiming]) -> str:
    return " ".join(s.text.strip() for s in sentences if s.text.strip())


def _plan_cues(
    *,
    sentences: list[SentenceTiming],
    full_script: str,
    characters: dict[str, str],
    style: str,
    audio_duration: float,
    max_per_minute: int,
    max_hold_sec: float,
    max_scenes: int | None,
) -> list[str]:
    """LLM picks ordered display cues (exact script phrases) — not sentence groups."""
    target_max = max(1, int(audio_duration / 60.0 * max_per_minute)) if audio_duration else 12
    if max_scenes is not None:
        target_max = min(target_max, max_scenes)

    print(
        f"Planning display cues from script "
        f"(~{audio_duration:.0f}s audio, max {target_max} stills, "
        f"prefer ≤{max_hold_sec:.0f}s per still)...",
        flush=True,
    )
    system = (
        "Plan still-image CUT POINTS for a YouTube narration video. "
        "You decide WHEN each picture appears by quoting an exact contiguous phrase "
        "from the script (cue_text). The picture for a cue stays on screen until the "
        "next cue. "
        "Rules:\n"
        "- cue_text MUST be an exact contiguous phrase copied from the script "
        "(2–8 words preferred). Do not paraphrase.\n"
        "- Cues must appear in script order; no overlapping / out-of-order cues.\n"
        "- Cut when the subject, location, or story beat changes — especially when a "
        "new character is INTRODUCED (cut on that character's name, not earlier).\n"
        f"- Prefer a new still about every {max_hold_sec:.0f}s of speech; never leave "
        "a long descriptive stretch without a cut if you can find a natural phrase.\n"
        f"- Aim for at most {target_max} cues total.\n"
        "- First cue should be near the opening of the script.\n"
        'Return JSON only: {"cues": [{"cue_text": "...", "reason": "..."}]}. '
        f"{_JSON_ONLY}"
    )
    user = json.dumps(
        {
            "full_script": full_script,
            "sentences": [
                {"id": s.id, "start": s.start, "end": s.end, "text": s.text}
                for s in sentences
            ],
            "characters": list(characters.keys()),
            "audio_duration_sec": round(audio_duration, 2),
            "max_scenes": target_max,
            "max_hold_sec": max_hold_sec,
            "style": style,
            "note": (
                "Sentence start/end times are HINTS for pacing only. "
                "Do not group by sentence ids — pick cue phrases."
            ),
        },
        indent=2,
    )
    data = LLMClient().complete_json(system, user)
    cues = _parse_cues(data)
    if max_scenes is not None and len(cues) > max_scenes:
        cues = cues[:max_scenes]
    return cues


def _parse_cues(data: Any) -> list[str]:
    raw = data.get("cues", []) if isinstance(data, dict) else []
    cues: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            cues.append(" ".join(item.split()))
            continue
        if not isinstance(item, dict):
            continue
        text = str(item.get("cue_text") or item.get("cue") or "").strip()
        if text:
            cues.append(" ".join(text.split()))
    if not cues:
        raise RuntimeError("LLM cue planning returned no cues")
    return cues


def _detail_scenes(
    beat_specs: list[dict[str, Any]],
    style_data: dict[str, Any],
    characters: dict[str, str],
    project_chars: dict[str, dict[str, Any]],
    full_script: str,
) -> list[Scene]:
    scene_map = [
        {
            "index": b["index"],
            "cue_text": b["cue_text"],
            "narration": b["narration"],
            "start": b["start"],
            "end": b["end"],
        }
        for b in beat_specs
    ]
    scenes: list[Scene] = []
    total = len(beat_specs)
    for i, beat in enumerate(beat_specs):
        print(
            f"Detailing scene {i + 1}/{total} "
            f"(cue={beat['cue_text']!r}, {beat['start']:.1f}–{beat['end']:.1f}s)...",
            flush=True,
        )
        scenes.append(
            _detail_one_scene(
                style_data=style_data,
                characters=characters,
                project_chars=project_chars,
                full_script=full_script,
                scene_map=scene_map,
                index=i,
                total=total,
                cue_text=beat["cue_text"],
                narration=beat["narration"],
                start=float(beat["start"]),
                end=float(beat["end"]),
                sentence_ids=list(beat["sentence_ids"]),
            )
        )
    return scenes


def _detail_one_scene(
    *,
    style_data: dict[str, Any],
    characters: dict[str, str],
    project_chars: dict[str, dict[str, Any]],
    full_script: str,
    scene_map: list[dict[str, Any]],
    index: int,
    total: int,
    cue_text: str,
    narration: str,
    start: float,
    end: float,
    sentence_ids: list[int],
    previous_positive_prompt: str | None = None,
    previous_negative_prompt: str | None = None,
    revision_note: str | None = None,
) -> Scene:
    token_map = {name: character_token(name) for name in characters}
    style_prompt = " ".join(str(style_data.get("style_prompt", "")).split()).strip()
    payload: dict[str, Any] = {
        "full_script": full_script,
        "scene_map": scene_map,
        "current_scene_index": index,
        "current_scene": {
            "cue_text": cue_text,
            "narration": narration,
            "start": start,
            "end": end,
            "duration_sec": round(end - start, 2),
            "sentence_ids": sentence_ids,
        },
        "characters_available": list(characters.keys()),
        "character_tokens": token_map,
        "character_sheets": {
            name: {
                "token": character_token(name),
                "description": desc,
            }
            for name, desc in characters.items()
        },
        "style_prompt": style_prompt,
        "director_defaults": style_data.get("director_defaults", ""),
        "continuity_note": _scene_continuity_note(index, total),
    }
    note = (revision_note or "").strip()
    if note or previous_positive_prompt:
        revision: dict[str, Any] = {
            "instruction": (
                "Revise this scene's positive_prompt and negative_prompt. "
                "Honor revision_note strictly (fix the described failure modes). "
                "Keep Character A/B labels and the 1..6 block structure. "
                "Do not invent new appearance traits; keep character sheets via [tokens]."
            ),
        }
        if previous_positive_prompt:
            revision["previous_positive_prompt"] = previous_positive_prompt
        if previous_negative_prompt:
            revision["previous_negative_prompt"] = previous_negative_prompt
        if note:
            revision["revision_note"] = note
        payload["revision"] = revision

    user = json.dumps(payload, indent=2)
    data = LLMClient().complete_json(_SCENE_DETAIL_SYSTEM, user)
    detail = _extract_scene_detail(data)
    return _assemble_scene(
        detail,
        project_chars,
        characters,
        index=index,
        cue_text=cue_text,
        narration=narration,
        start=start,
        end=end,
        sentence_ids=sentence_ids,
    )


def _extract_scene_detail(data: Any) -> dict[str, Any]:
    """Accept {"scene": {...}} or a flat scene object from the LLM."""
    if not isinstance(data, dict):
        return {}
    nested = data.get("scene")
    if isinstance(nested, dict) and (
        nested.get("positive_prompt") or nested.get("action") or nested.get("characters")
    ):
        return nested
    # Flat response (common with local LLMs that drop the wrapper).
    if data.get("positive_prompt") or data.get("action") or data.get("characters"):
        return data
    return nested if isinstance(nested, dict) else {}


def _scene_continuity_note(index: int, total: int) -> str:
    notes: list[str] = []
    if index > 0:
        notes.append(
            "Open this scene with a visual echo of the previous scene's framing, color, "
            "or subject placement for a match-cut handoff."
        )
    if index + 1 < total:
        notes.append(
            "Close this scene so the next scene can rhyme visually — shared shape, color "
            "block, or compositional through-line."
        )
    return " ".join(notes)


def _assemble_scene(
    detail: dict[str, Any],
    project_chars: dict[str, dict[str, Any]],
    characters: dict[str, str],
    *,
    index: int,
    cue_text: str,
    narration: str,
    start: float,
    end: float,
    sentence_ids: list[int],
) -> Scene:
    llm_chars = detail.get("characters") or []
    if not llm_chars:
        llm_chars = characters_in_text(narration, project_chars)

    positive = " ".join(str(detail.get("positive_prompt", "")).split()).strip()
    if not positive:
        positive = " ".join(str(detail.get("action", "")).split()).strip()
    if not positive:
        raise RuntimeError(
            f"LLM scene planning returned empty positive_prompt for scene index {index}."
        )

    # Keep [character_token] placeholders in the saved manifest; YAML sheets are
    # expanded into Comfy prompts at generate-images time (build_scene_prompt).
    positive = collapse_inline_sheets_to_tokens(positive, characters)
    negative = " ".join(str(detail.get("negative_prompt", "")).split()).strip()

    return Scene(
        id=index,
        start=start,
        end=end,
        narration=narration,
        cue_text=cue_text,
        sentence_ids=list(sentence_ids),
        characters=llm_chars,
        location=str(detail.get("location", "")),
        action="",
        camera=str(detail.get("camera", "")),
        objects=[],
        emotion=str(detail.get("emotion", "")),
        positive_prompt=positive,
        negative_prompt=negative,
    )


def _validate_scene_timing(scenes: list[Scene]) -> None:
    """Timing/cue checks only (Ideogram path has no Z-Image positive_prompt)."""
    if not scenes:
        raise RuntimeError("LLM scene planning produced zero scenes")
    prev_end = -1.0
    for scene in scenes:
        if not scene.cue_text.strip():
            raise RuntimeError(f"Scene {scene.id} has empty cue_text")
        if scene.end <= scene.start:
            raise RuntimeError(
                f"Scene {scene.id} has invalid window {scene.start}–{scene.end}"
            )
        if prev_end >= 0 and scene.start < prev_end - 0.05:
            raise RuntimeError(
                f"Scene {scene.id} overlaps previous (starts {scene.start}, "
                f"previous ended {prev_end})"
            )
        prev_end = scene.end


def _validate_scenes(scenes: list[Scene]) -> None:
    _validate_scene_timing(scenes)

    for scene in scenes:
        if not scene.positive_prompt.strip():
            raise RuntimeError(f"Scene {scene.id} has empty positive_prompt")

    copied = 0
    for scene in scenes:
        prompt = scene.positive_prompt.strip()
        narration = scene.narration.strip()
        if prompt and narration and prompt == narration:
            copied += 1
        elif prompt and narration and narration.startswith(prompt):
            copied += 1

    if copied >= max(1, len(scenes) // 2):
        raise RuntimeError(
            "LLM scene planning copied narration into positive_prompt fields instead of "
            "writing visual prompts. Retry or check the model."
        )

# Kept for tests / callers that still import the old helpers.
def _validate_groups(groups: list[list[int]], expected_ids: list[int]) -> None:
    expected = set(expected_ids)
    seen: set[int] = set()
    for group in groups:
        for sid in group:
            if sid in seen:
                raise RuntimeError(f"Grouping assigned sentence id {sid} more than once")
            if sid not in expected:
                raise RuntimeError(
                    f"Grouping used sentence id {sid} outside input set {sorted(expected)}"
                )
            seen.add(sid)
    missing = expected - seen
    if missing:
        raise RuntimeError(f"Grouping missed sentence ids: {sorted(missing)}")


def _repair_sentence_coverage(
    scenes: list[Scene],
    sentences: list[SentenceTiming],
    project_chars: dict[str, dict[str, Any]],
) -> list[Scene]:
    """Legacy helper — cue planning does not require full sentence coverage."""
    del project_chars
    expected = {s.id for s in sentences}
    seen: set[int] = set()
    repaired: list[Scene] = []

    for scene in scenes:
        unique_ids = [sid for sid in scene.sentence_ids if sid not in seen]
        for sid in unique_ids:
            seen.add(sid)
        if not unique_ids:
            continue
        sents = [s for s in sentences if s.id in unique_ids]
        sents.sort(key=lambda s: s.id)
        scene.sentence_ids = [s.id for s in sents]
        scene.start = sents[0].start
        scene.end = sents[-1].end
        scene.narration = " ".join(s.text for s in sents)
        repaired.append(scene)

    missing = sorted(expected - seen)
    if missing:
        raise RuntimeError(
            f"LLM scene planning missed sentence ids after repair: {missing}"
        )

    for i, scene in enumerate(repaired):
        scene.id = i
    return repaired
