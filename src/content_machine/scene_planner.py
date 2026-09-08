from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from content_machine import paths
from content_machine.characters import (
    character_description,
    character_token,
    characters_in_text,
    load_project_characters,
    plan_characters_from_script,
)
from content_machine.config import load_config
from content_machine.cue_timing import (
    merge_short_holds,
    build_display_windows,
    resolve_cues,
    script_slice_between,
    split_long_holds,
    timeline_duration,
)
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import (
    for_profile,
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

_SCENE_DETAIL_SYSTEM_TEMPLATE = (
    "Plan ONE still-image scene for a YouTube video. "
    f"{STILL_IMAGE_CONTEXT} "
    f"{Z_IMAGE_PROMPT_RULES} "
    f"{SCENE_IMAGE_FIELD_GUIDE} "
    f"{SCENE_CONTINUITY_RULES} "
    "You are given story_bible (global continuity), the current scene, and a small "
    "nearby scene_map_window — plan ONLY current_scene_index. "
    "Honor story_bible motifs, locations, and emotional beat for continuity; "
    "do not invent plot beyond the current narration. "
    'Return JSON only: {"scene": {...}}. '
    "The scene object fields: characters, location, positive_prompt. "
    "location = the exact `name` of one entry in story_bible.locations, so every "
    "shot in the same place is bound to the same place. Copy the name verbatim; "
    "do not invent a new one, and do not leave it empty — a shot with no "
    "location is a shot whose background is reinvented from scratch, which is "
    "how one run cut between a forest and a street inside one scene. "
    "UNNAMED THINGS THE NARRATION SHOWS: `characters` lists only the named "
    "cast, because only they have reference plates. Anything else the "
    "narration puts on screen — a crowd, a mob, a pursuing dog, a storm, a "
    "cart — still has to be IN the picture, so put it in the Scene and "
    "Composition blocks of positive_prompt instead. One run narrated 'a mob "
    "of people armed with clubs coming down the road' and rendered two men "
    "reacting to an empty road, because a mob is not a cast member and "
    "nothing else was asked to draw it. If the narration says it arrives, "
    "show it arriving.\n"
    "Do NOT include id, start, end, cue_text, narration, sentence_ids, or negative_prompt — "
    "those are set or unused. "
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


def _scene_detail_system() -> str:
    """The scene-detail system prompt, bound to the active profile's aspect.

    Built per call rather than at import: a module constant would freeze
    whichever profile happened to be active when this module was first
    imported, which is not necessarily the one being rendered.
    """
    return for_profile(_SCENE_DETAIL_SYSTEM_TEMPLATE)

_STORY_BIBLE_SYSTEM = (
    "Compress a narration script into a SHORT visual story bible for still-image "
    "YouTube scene planning. Be compact — short bullet fields only, no essay prose. "
    "Return JSON only with keys: acts, character_entrances, locations, emotional_arc, "
    "visual_motifs, cut_guidance. "
    'acts: [{"name","summary","approx_start_sec","approx_end_sec"}] '
    "(approx_* may be null). "
    'character_entrances: [{"name","around","note"}] — use only known character names. '
    'locations: [{"name","visual"}] — every distinct place the story visits. '
    "A location's `visual` must be built only from what the script's world "
    "contains: surfaces, weather, vegetation, light. One run described the tree "
    "in a barnyard fable as having 'wet asphalt reflections, neon-tinted "
    "sunset', and the finished video cut between a forest and a street, because "
    "the bible had put a street there. Name the period and materials the story "
    "implies, nothing the art style merely suggests. "
    "Keep the list short: places the story returns to, not every camera angle. "

    "emotional_arc / visual_motifs / cut_guidance: short string arrays. "
    f"{_JSON_ONLY}"
)

_STORY_BIBLE_MERGE_SYSTEM = (
    "Merge partial story bible JSON segments into ONE compact story bible. "
    "Deduplicate entrances, locations, and motifs. Keep chronological act order. "
    "Same schema as a single bible: acts, character_entrances, locations, "
    "emotional_arc, visual_motifs, cut_guidance. Be compact. "
    f"{_JSON_ONLY}"
)

_STORY_BIBLE_KEYS = (
    "acts",
    "character_entrances",
    "locations",
    "emotional_arc",
    "visual_motifs",
    "cut_guidance",
)

# Cue-planning payloads must fit llm.n_ctx with room for thinking+JSON.
# ~6k chars ≈ 1.5–2k tokens of timed lines (≈6–7 min of speech), sized so the
# per-chunk cue cap can cover chunk_duration / max_hold_sec — otherwise most
# cuts on long chapters degrade to mechanical midpoint splits.
_CUE_CHUNK_CHARS = 6000
# Keep per-chunk cue JSON small enough that thinking+completion is not truncated.
_MAX_CUES_PER_CHUNK = 60
_SCENE_MAP_RADIUS = 2
# Plain-script chunks for Pass A when the full chapter does not fit n_ctx.
_BIBLE_SCRIPT_CHUNK_CHARS = 18000
_BIBLE_COMPLETION_RESERVE = 2048
_STORY_BIBLE_FILENAME = "story_bible.json"
_CUE_PLAN_FILENAME = "cue_plan.json"
_SCENE_PARTIAL_FILENAME = "scene_manifest.partial.json"


def plan_scenes(
    project_dir: Path,
    max_scenes: int | None = None,
    force: bool = False,
    unload_after: bool = True,
) -> SceneManifest:
    """Plan scene cues + labeled still prompts for the ComfyUI stills backend."""
    out = paths.scenes(project_dir)
    # Cache hit never touches the LLM — return before the unload in `finally`.
    if out.exists() and not force:
        print(f"Skipping plan-scenes (exists): {out}", flush=True)
        return SceneManifest.model_validate_json(out.read_text())
    try:
        print("Planning scenes (cues + still prompts)...", flush=True)
        aligned = AlignedTiming.model_validate_json(
            (paths.aligned(project_dir)).read_text()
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
            project_dir=project_dir,
            force=force,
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
    out = paths.scenes(project_dir)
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
                f"No characters in {paths.characters_dir(project_dir)}. Run plan-characters first."
            )

        LLMClient().require_configured_model()
        story_bible = load_story_bible(project_dir) or {}
        # Scene map window + bible; avoid re-sending the whole chapter script.
        scene_map = [
            {
                "index": i,
                "cue_text": s.cue_text,
                "narration": s.narration,
                "start": s.start,
                "end": s.end,
            }
            for i, s in enumerate(manifest.scenes)
        ]
        scene_pos = next(
            i for i, s in enumerate(manifest.scenes) if s.id == scene.id
        )
        updated = _detail_one_scene(
            style_data=style_data,
            characters=char_map,
            project_chars=project_chars,
            scene_map=scene_map,
            story_bible=story_bible,
            index=scene_pos,
            total=len(manifest.scenes),
            cue_text=scene.cue_text,
            narration=scene.narration,
            start=scene.start,
            end=scene.end,
            sentence_ids=list(scene.sentence_ids),
            previous_positive_prompt=scene.positive_prompt,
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
    *,
    project_dir: Path,
    force: bool = False,
) -> SceneManifest:
    sentences = aligned.sentences
    audio_duration = timeline_duration(aligned)
    max_per_minute = int(cfg.get("max_scenes_per_minute", 12))
    # null disables splitting entirely: beats follow the natural length of the
    # scene. split_long_holds treats <= 0 as "off".
    raw_hold = cfg.get("max_hold_sec", 7.0)
    min_hold_sec = float(cfg.get("min_hold_sec") or 0.0)
    max_hold_sec = 0.0 if raw_hold is None else float(raw_hold)

    story_bible = plan_story_bible(
        project_dir,
        sentences=sentences,
        characters=characters,
        style=style,
        force=force,
    )

    fingerprint = _cue_plan_fingerprint(project_dir, max_scenes)
    beat_specs = (
        _load_cue_plan(project_dir, fingerprint=fingerprint) if not force else None
    )
    if beat_specs is not None:
        print(
            f"Skipping cue planning (cached {len(beat_specs)} beats): "
            f"{_cue_plan_path(project_dir)}",
            flush=True,
        )
    else:
        cue_texts = _plan_cues(
            sentences=sentences,
            characters=characters,
            style=style,
            audio_duration=audio_duration,
            max_per_minute=max_per_minute,
            max_hold_sec=max_hold_sec,
            max_scenes=max_scenes,
            story_bible=story_bible,
        )
        print(
            f"LLM proposed {len(cue_texts)} display cues; resolving against words...",
            flush=True,
        )
        cue_texts = _drop_unresolvable_cues(cue_texts, aligned.words)

        cue_texts = split_long_holds(
            cue_texts,
            aligned.words,
            audio_duration=audio_duration,
            max_hold_sec=max_hold_sec,
        )
        # Splitting has a ceiling and no floor, so it can leave a shot on screen
        # for under a second — too short for the video model to complete a
        # movement, which is what produced clips of a fox running without
        # travelling. The floor merges those into the shot before them.
        cue_texts = merge_short_holds(
            cue_texts,
            aligned.words,
            audio_duration=audio_duration,
            min_hold_sec=min_hold_sec,
        )
        # Merging two short shots can push the result past the ceiling, so the
        # ceiling is applied last. One run came out with a 15.9s shot this way.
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

        beat_specs = []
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
        _save_cue_plan(project_dir, beat_specs, fingerprint=fingerprint)

    scenes = _detail_scenes(
        beat_specs,
        style_data,
        characters,
        project_chars,
        story_bible=story_bible,
        project_dir=project_dir,
        force=force,
    )
    try:
        _validate_scenes(scenes)
    finally:
        # Drop the checkpoint on success AND on validation failure — resuming
        # a fully-detailed-but-invalid partial would re-fail identically with
        # zero LLM calls, forever.
        partial = _scene_partial_path(project_dir)
        if partial.exists():
            partial.unlink()
    return SceneManifest(scenes=scenes, characters=characters, style=style)


def _cue_plan_path(project_dir: Path) -> Path:
    return paths.cues(project_dir)


def _scene_partial_path(project_dir: Path) -> Path:
    return paths.plan_dir(project_dir) / "scenes.partial.json"


def _cue_plan_fingerprint(project_dir: Path, max_scenes: int | None) -> str:
    """Cache key: cue plans are only valid for the exact alignment + max_scenes
    they were built from — re-aligned audio or a different cap must replan."""
    aligned_path = paths.aligned(project_dir)
    digest = (
        hashlib.sha256(aligned_path.read_bytes()).hexdigest()[:16]
        if aligned_path.exists()
        else "no-alignment"
    )
    return f"{digest}:{max_scenes if max_scenes is not None else 'auto'}"


def _save_cue_plan(
    project_dir: Path,
    beat_specs: list[dict[str, Any]],
    *,
    fingerprint: str,
) -> None:
    path = _cue_plan_path(project_dir)
    path.write_text(
        json.dumps({"fingerprint": fingerprint, "beats": beat_specs}, indent=2) + "\n"
    )
    print(f"Wrote cue plan ({len(beat_specs)} beats) → {path}", flush=True)


def _load_cue_plan(
    project_dir: Path,
    *,
    fingerprint: str | None = None,
) -> list[dict[str, Any]] | None:
    path = _cue_plan_path(project_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if fingerprint is not None and data.get("fingerprint") != fingerprint:
        print(
            f"Cached cue plan is stale (alignment/max_scenes changed); replanning: {path}",
            flush=True,
        )
        return None
    beats = data.get("beats")
    if not isinstance(beats, list) or not beats:
        return None
    required = {"index", "cue_text", "narration", "sentence_ids", "start", "end"}
    for beat in beats:
        if not isinstance(beat, dict) or not required.issubset(beat):
            return None
    return beats


def _drop_unresolvable_cues(
    cues: list[str],
    words: list,
) -> list[str]:
    """Keep only cues that resolve in order; a bad cue from one chunk must not
    discard every other chunk's paid-for work."""
    from content_machine.cue_timing import find_cue_word_index

    kept: list[str] = []
    dropped: list[str] = []
    cursor = 0
    for cue in cues:
        try:
            idx = find_cue_word_index(words, cue, min_index=cursor)
        except ValueError:
            dropped.append(cue)
            continue
        kept.append(cue)
        cursor = idx + 1
    if dropped:
        preview = "; ".join(repr(c) for c in dropped[:3])
        print(
            f"WARNING: dropped {len(dropped)} unresolvable/out-of-order cue(s) "
            f"({preview}{'; …' if len(dropped) > 3 else ''})",
            flush=True,
        )
    if not kept:
        raise RuntimeError(
            "No LLM cue resolved against the script words. "
            "Re-run plan-scenes --force (cues must be exact script phrases)."
        )
    return kept


def _load_partial_scenes(project_dir: Path) -> list[Scene]:
    path = _scene_partial_path(project_dir)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    raw = data.get("scenes") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        return []
    scenes: list[Scene] = []
    for item in raw:
        try:
            scenes.append(Scene.model_validate(item))
        except Exception:
            break
    return scenes


def _save_partial_scenes(project_dir: Path, scenes: list[Scene]) -> None:
    path = _scene_partial_path(project_dir)
    payload = {"scenes": [s.model_dump() for s in scenes]}
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _full_script_text(sentences: list[SentenceTiming]) -> str:
    return " ".join(s.text.strip() for s in sentences if s.text.strip())


def story_bible_path(project_dir: Path) -> Path:
    return paths.story_bible(project_dir)


def load_story_bible(project_dir: Path) -> dict[str, Any] | None:
    """Load cached story bible if present and well-formed."""
    path = story_bible_path(project_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return _normalize_story_bible(data)


def plan_story_bible(
    project_dir: Path,
    *,
    sentences: list[SentenceTiming],
    characters: dict[str, str],
    style: str,
    force: bool = False,
    n_ctx: int | None = None,
    script_chunk_chars: int = _BIBLE_SCRIPT_CHUNK_CHARS,
) -> dict[str, Any]:
    """Pass A — compress the chapter into a short visual story bible."""
    out = story_bible_path(project_dir)
    if out.exists() and not force:
        cached = load_story_bible(project_dir)
        if cached is not None:
            print(f"Skipping story bible (exists): {out}", flush=True)
            return cached
        print(f"Rebuilding invalid story bible: {out}", flush=True)

    print("Planning story bible (global continuity)...", flush=True)
    script = _full_script_text(sentences)
    if not script.strip():
        raise RuntimeError("Cannot plan story bible: empty script")

    ctx = n_ctx
    if ctx is None:
        ctx = int(load_config().get("llm", {}).get("n_ctx", 16384) or 16384)

    bible = _generate_story_bible(
        script=script,
        characters=characters,
        style=style,
        n_ctx=ctx,
        script_chunk_chars=script_chunk_chars,
    )
    out.write_text(json.dumps(bible, indent=2) + "\n")
    print(f"Wrote story bible → {out}", flush=True)
    return bible


def _estimate_prompt_tokens(*parts: str) -> int:
    chars = sum(len(p) for p in parts)
    return max(1, (chars + 2) // 3) + 256


def _prompt_fits_context(
    system: str,
    user: str,
    *,
    n_ctx: int,
    completion_reserve: int = _BIBLE_COMPLETION_RESERVE,
) -> bool:
    return _estimate_prompt_tokens(system, user) + completion_reserve + 64 <= n_ctx


def _chunk_script_text(script: str, max_chars: int) -> list[str]:
    """Split plain script on sentence-ish boundaries under max_chars."""
    text = " ".join(script.split()).strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    parts = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    buf = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if not buf:
            if len(part) > max_chars:
                for i in range(0, len(part), max_chars):
                    chunks.append(part[i : i + max_chars])
                continue
            buf = part
            continue
        candidate = f"{buf} {part}"
        if len(candidate) <= max_chars:
            buf = candidate
            continue
        chunks.append(buf)
        if len(part) > max_chars:
            for i in range(0, len(part), max_chars):
                chunks.append(part[i : i + max_chars])
            buf = ""
        else:
            buf = part
    if buf:
        chunks.append(buf)
    return chunks


def _normalize_story_bible(data: dict[str, Any]) -> dict[str, Any]:
    """Ensure required keys exist; coerce missing to empty lists."""
    out: dict[str, Any] = {}
    for key in _STORY_BIBLE_KEYS:
        val = data.get(key)
        if isinstance(val, list):
            out[key] = val
        elif val is None:
            out[key] = []
        else:
            out[key] = [val]
    return out


def _validate_story_bible(data: Any) -> dict[str, Any]:
    """Normalize a generated bible exactly like the cached-load path does —
    missing keys become empty lists rather than a hard failure. Only a bible
    with NO usable content at all is rejected."""
    if not isinstance(data, dict):
        raise RuntimeError("Story bible LLM response was not a JSON object")
    normalized = _normalize_story_bible(data)
    if not any(normalized[k] for k in _STORY_BIBLE_KEYS):
        raise RuntimeError("Story bible LLM response had no usable content.")
    return normalized


def _bible_user_payload(
    *,
    script: str,
    characters: dict[str, str],
    style: str,
    segment_index: int | None = None,
    segment_count: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "script": script,
        "characters": list(characters.keys()),
        "style": style,
        "note": "Keep the bible short (target ~1–2k tokens). Bullet fields only.",
    }
    if segment_index is not None and segment_count is not None:
        payload["segment_index"] = segment_index
        payload["segment_count"] = segment_count
    return payload


def _generate_story_bible(
    *,
    script: str,
    characters: dict[str, str],
    style: str,
    n_ctx: int,
    script_chunk_chars: int = _BIBLE_SCRIPT_CHUNK_CHARS,
) -> dict[str, Any]:
    user_obj = _bible_user_payload(script=script, characters=characters, style=style)
    user = json.dumps(user_obj, separators=(",", ":"))
    if _prompt_fits_context(_STORY_BIBLE_SYSTEM, user, n_ctx=n_ctx):
        data = LLMClient().complete_json(
            _STORY_BIBLE_SYSTEM, user, max_tokens=_BIBLE_COMPLETION_RESERVE
        )
        return _validate_story_bible(data)

    chunks = _chunk_script_text(script, script_chunk_chars)
    # If a single oversized chunk still won't fit, shrink until it does.
    while len(chunks) == 1 and len(chunks[0]) > 500:
        script_chunk_chars = max(500, script_chunk_chars // 2)
        chunks = _chunk_script_text(script, script_chunk_chars)
        probe = json.dumps(
            _bible_user_payload(
                script=chunks[0], characters=characters, style=style, segment_index=0, segment_count=2
            ),
            separators=(",", ":"),
        )
        if _prompt_fits_context(_STORY_BIBLE_SYSTEM, probe, n_ctx=n_ctx):
            break
        if script_chunk_chars <= 500:
            break

    print(
        f"Story bible in {len(chunks)} script chunks to fit LLM context...",
        flush=True,
    )
    partials: list[dict[str, Any]] = []
    for i, chunk in enumerate(chunks):
        part_user = json.dumps(
            _bible_user_payload(
                script=chunk,
                characters=characters,
                style=style,
                segment_index=i,
                segment_count=len(chunks),
            ),
            separators=(",", ":"),
        )
        if not _prompt_fits_context(_STORY_BIBLE_SYSTEM, part_user, n_ctx=n_ctx):
            # Last resort: truncate chunk text.
            budget_chars = max(400, (n_ctx - _BIBLE_COMPLETION_RESERVE - 400) * 2)
            print(
                f"WARNING: bible chunk {i + 1}/{len(chunks)} truncated "
                f"{len(chunk)} → {budget_chars} chars to fit n_ctx={n_ctx}; "
                "raise llm.n_ctx to keep full coverage.",
                flush=True,
            )
            truncated = chunk[:budget_chars]
            part_user = json.dumps(
                _bible_user_payload(
                    script=truncated,
                    characters=characters,
                    style=style,
                    segment_index=i,
                    segment_count=len(chunks),
                ),
                separators=(",", ":"),
            )
        data = LLMClient().complete_json(
            _STORY_BIBLE_SYSTEM, part_user, max_tokens=_BIBLE_COMPLETION_RESERVE
        )
        partials.append(_validate_story_bible(data))
        print(f"  bible chunk {i + 1}/{len(chunks)}", flush=True)

    if len(partials) == 1:
        return partials[0]

    merge_user = json.dumps(
        {"partial_bibles": partials, "characters": list(characters.keys())},
        separators=(",", ":"),
    )
    merged = LLMClient().complete_json(
        _STORY_BIBLE_MERGE_SYSTEM, merge_user, max_tokens=_BIBLE_COMPLETION_RESERVE
    )
    return _validate_story_bible(merged)


def _plan_cues(
    *,
    sentences: list[SentenceTiming],
    characters: dict[str, str],
    style: str,
    audio_duration: float,
    max_per_minute: int,
    max_hold_sec: float,
    max_scenes: int | None,
    story_bible: dict[str, Any],
) -> list[str]:
    """LLM picks ordered display cues (exact script phrases) — not sentence groups.

    Long chapters are planned in sentence chunks so prompt+completion fits n_ctx.
    Every chunk receives the full story_bible for global continuity.
    """
    target_max = max(1, int(audio_duration / 60.0 * max_per_minute)) if audio_duration else 12
    if max_scenes is not None:
        target_max = min(target_max, max_scenes)

    print(
        f"Planning display cues from script "
        f"(~{audio_duration:.0f}s audio, max {target_max} stills, "
        f"prefer ≤{max_hold_sec:.0f}s per still)...",
        flush=True,
    )

    chunks = _chunk_sentences_for_cues(sentences, max_chars=_CUE_CHUNK_CHARS)
    if len(chunks) > 1:
        print(
            f"Cue planning in {len(chunks)} chunks to fit LLM context...",
            flush=True,
        )

    all_cues: list[str] = []
    for chunk_i, chunk in enumerate(chunks):
        chunk_start = float(chunk[0].start)
        chunk_end = float(chunk[-1].end)
        chunk_dur = max(0.1, chunk_end - chunk_start)
        remaining_scenes = max(1, target_max - len(all_cues))
        chunk_max = max(
            1,
            min(
                remaining_scenes,
                int(round(target_max * (chunk_dur / max(audio_duration, 0.1)))),
            ),
        )
        hold_floor = max(1, int(chunk_dur / max(max_hold_sec, 1.0)))
        chunk_max = max(chunk_max, min(remaining_scenes, hold_floor))
        chunk_max = min(chunk_max, _MAX_CUES_PER_CHUNK, remaining_scenes)

        system = (
            "Plan still-image CUT POINTS for a YouTube narration video. "
            "You decide WHEN each picture appears by quoting an exact contiguous phrase "
            "from this script segment (cue_text). The picture for a cue stays on screen "
            "until the next cue. "
            "Use story_bible for global continuity: prefer cuts on character entrances, "
            "location changes, and major emotional beats listed there. "
            "Rules:\n"
            "- cue_text MUST be an exact contiguous phrase copied from the segment "
            "(2–8 words preferred). Do not paraphrase.\n"
            "- Cues must appear in script order; no overlapping / out-of-order cues.\n"
            "- Cut when the subject, location, or story beat changes — especially when a "
            "new character is INTRODUCED (cut on that character's name, not earlier).\n"
            f"- Prefer a new still about every {max_hold_sec:.0f}s of speech; never leave "
            "a long descriptive stretch without a cut if you can find a natural phrase.\n"
            f"- Aim for at most {chunk_max} cues in THIS segment.\n"
            "- First cue of the first segment should be near the opening.\n"
            "- Do not repeat previous_cues; continue after them in this segment only.\n"
            "- Each cue object MUST contain ONLY cue_text. "
            "Do NOT add visual, reason, prompt, or any other keys.\n"
            "- Prefer cue phrases without quotation marks / dialogue quotes "
            "(they break JSON); quote a nearby non-dialogue phrase instead.\n"
            'Return JSON only: {"cues":[{"cue_text":"..."}]}. '
            f"{_JSON_ONLY}"
        )
        user_obj = _cue_chunk_user_payload(
            chunk=chunk,
            chunk_i=chunk_i,
            chunk_count=len(chunks),
            characters=characters,
            style=style,
            audio_duration=audio_duration,
            chunk_max=chunk_max,
            max_hold_sec=max_hold_sec,
            story_bible=story_bible,
            previous_cues=all_cues[-3:] if all_cues else None,
        )
        data = LLMClient().complete_json(system, json.dumps(user_obj, separators=(",", ":")))
        try:
            part = _parse_cues(data)
        except RuntimeError:
            # A short trailing chunk can legitimately yield no cues — do not
            # throw away every earlier chunk's paid-for work over it.
            print(
                f"  cue chunk {chunk_i + 1}/{len(chunks)}: no cues returned; skipping",
                flush=True,
            )
            continue
        if all_cues and part and part[0] == all_cues[-1]:
            part = part[1:]
        all_cues.extend(part)
        print(
            f"  cue chunk {chunk_i + 1}/{len(chunks)}: "
            f"+{len(part)} cues (total {len(all_cues)}, budget {chunk_max})",
            flush=True,
        )
        if len(all_cues) >= target_max:
            break

    if max_scenes is not None and len(all_cues) > max_scenes:
        all_cues = all_cues[:max_scenes]
    elif len(all_cues) > target_max:
        all_cues = all_cues[:target_max]
    return all_cues


def _cue_chunk_user_payload(
    *,
    chunk: list[SentenceTiming],
    chunk_i: int,
    chunk_count: int,
    characters: dict[str, str],
    style: str,
    audio_duration: float,
    chunk_max: int,
    max_hold_sec: float,
    story_bible: dict[str, Any],
    previous_cues: list[str] | None,
) -> dict[str, Any]:
    chunk_start = float(chunk[0].start)
    chunk_end = float(chunk[-1].end)
    user_obj: dict[str, Any] = {
        "story_bible": story_bible,
        "segment_index": chunk_i,
        "segment_count": chunk_count,
        "timed_lines": [
            f"[{s.start:.1f}-{s.end:.1f}s] {s.text.strip()}" for s in chunk
        ],
        "characters": list(characters.keys()),
        "segment_start_sec": round(chunk_start, 2),
        "segment_end_sec": round(chunk_end, 2),
        "audio_duration_sec": round(audio_duration, 2),
        "max_scenes_this_segment": chunk_max,
        "max_hold_sec": max_hold_sec,
        "style": style,
        "note": (
            "Times are HINTS for pacing only. Pick cue phrases from timed_lines. "
            "Honor story_bible entrances/locations/motifs when choosing cuts."
        ),
    }
    if previous_cues:
        user_obj["previous_cues"] = previous_cues
    return user_obj


def _chunk_sentences_for_cues(
    sentences: list[SentenceTiming],
    *,
    max_chars: int = _CUE_CHUNK_CHARS,
) -> list[list[SentenceTiming]]:
    """Split sentences into timed-line batches under ``max_chars``."""
    if not sentences:
        return []
    chunks: list[list[SentenceTiming]] = []
    buf: list[SentenceTiming] = []
    size = 0
    for s in sentences:
        line = f"[{s.start:.1f}-{s.end:.1f}s] {(s.text or '').strip()}"
        extra = len(line) + 1
        if buf and size + extra > max_chars:
            chunks.append(buf)
            buf = []
            size = 0
        buf.append(s)
        size += extra
    if buf:
        chunks.append(buf)
    return chunks


def _parse_cues(data: Any) -> list[str]:
    """Extract cue phrases from {"cues":[...]} or a bare list (truncated outer object)."""
    if isinstance(data, list):
        raw = data
    elif isinstance(data, dict):
        raw = data.get("cues", [])
        # Some models nest once: {"cues":{"cues":[...]}}.
        if isinstance(raw, dict):
            raw = raw.get("cues", [])
        # Non-list shapes (e.g. a bare string) would iterate char-by-char.
        if not isinstance(raw, list):
            raw = []
    else:
        raw = []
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


def _windowed_scene_map(
    scene_map: list[dict[str, Any]],
    index: int,
    *,
    radius: int = _SCENE_MAP_RADIUS,
) -> list[dict[str, Any]]:
    """Nearby scenes only — full maps blow n_ctx on long chapters."""
    lo = max(0, index - radius)
    hi = min(len(scene_map), index + radius + 1)
    return scene_map[lo:hi]


def _detail_scenes(
    beat_specs: list[dict[str, Any]],
    style_data: dict[str, Any],
    characters: dict[str, str],
    project_chars: dict[str, dict[str, Any]],
    *,
    story_bible: dict[str, Any],
    project_dir: Path,
    force: bool = False,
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
    total = len(beat_specs)
    scenes: list[Scene] = []
    if not force:
        scenes = _load_partial_scenes(project_dir)
        if scenes and len(scenes) > total:
            scenes = []
        elif scenes:
            # Only keep a contiguous prefix matching beat indices AND the
            # current beat specs — a partial checkpointed against an older
            # cue plan must not be stitched into the new manifest.
            kept: list[Scene] = []
            for i, scene in enumerate(scenes):
                if scene.id != i or i >= total:
                    break
                beat = beat_specs[i]
                if (
                    scene.cue_text != beat["cue_text"]
                    or abs(scene.start - float(beat["start"])) > 0.05
                ):
                    break
                kept.append(scene)
            if len(kept) < len(scenes):
                print(
                    f"Partial cache diverges from cue plan at scene "
                    f"{len(kept) + 1}; re-detailing from there.",
                    flush=True,
                )
            scenes = kept
            if scenes and len(scenes) < total:
                print(
                    f"Resuming still prompts from scene {len(scenes) + 1}/{total} "
                    f"(partial cache)...",
                    flush=True,
                )

    for i in range(len(scenes), total):
        beat = beat_specs[i]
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
                scene_map=scene_map,
                story_bible=story_bible,
                index=i,
                total=total,
                cue_text=beat["cue_text"],
                narration=beat["narration"],
                start=float(beat["start"]),
                end=float(beat["end"]),
                sentence_ids=list(beat["sentence_ids"]),
            )
        )
        _save_partial_scenes(project_dir, scenes)
    return scenes


def _detail_payload(
    *,
    style_data: dict[str, Any],
    characters: dict[str, str],
    scene_map: list[dict[str, Any]],
    story_bible: dict[str, Any],
    index: int,
    total: int,
    cue_text: str,
    narration: str,
    start: float,
    end: float,
    sentence_ids: list[int],
    previous_positive_prompt: str | None = None,
    revision_note: str | None = None,
) -> dict[str, Any]:
    token_map = {name: character_token(name) for name in characters}
    style_prompt = " ".join(str(style_data.get("style_prompt", "")).split()).strip()
    payload: dict[str, Any] = {
        "story_bible": story_bible,
        "scene_map_window": _windowed_scene_map(scene_map, index),
        "current_scene_index": index,
        "scene_count": total,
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
                "Revise this scene's positive_prompt. "
                "Honor revision_note strictly (fix the described failure modes). "
                "Keep Character A/B labels and the 1..6 block structure. "
                "Do not invent new appearance traits; keep character sheets via [tokens]. "
                "Do not write negative_prompt."
            ),
        }
        if previous_positive_prompt:
            revision["previous_positive_prompt"] = previous_positive_prompt
        if note:
            revision["revision_note"] = note
        payload["revision"] = revision
    return payload


def _detail_one_scene(
    *,
    style_data: dict[str, Any],
    characters: dict[str, str],
    project_chars: dict[str, dict[str, Any]],
    scene_map: list[dict[str, Any]],
    story_bible: dict[str, Any],
    index: int,
    total: int,
    cue_text: str,
    narration: str,
    start: float,
    end: float,
    sentence_ids: list[int],
    previous_positive_prompt: str | None = None,
    revision_note: str | None = None,
) -> Scene:
    payload = _detail_payload(
        style_data=style_data,
        characters=characters,
        scene_map=scene_map,
        story_bible=story_bible,
        index=index,
        total=total,
        cue_text=cue_text,
        narration=narration,
        start=start,
        end=end,
        sentence_ids=sentence_ids,
        previous_positive_prompt=previous_positive_prompt,
        revision_note=revision_note,
    )
    user = json.dumps(payload, separators=(",", ":"))
    data = LLMClient().complete_json(_scene_detail_system(), user)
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
