"""Shared gendered voice-sample pool → per-project cast + voice_ref materialization."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import yaml

from content_machine import paths
from content_machine.config import load_config, resolve_path
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import SPEAKER_GENDER_RULES
from content_machine.speaker_voices import speaker_ref_dir
from content_machine.voice_client import (
    VOICE_REF_CONVERTED_NAME,
    VOICE_REF_STEM,
    VOICE_REF_TXT_NAME,
    _VOICE_REF_AUDIO_EXTS,
    _VOICE_REF_SKIP_SUFFIXES,
)

_GENDERS = frozenset({"male", "female"})
_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."
_CAST_NAME = "cast.yaml"


def voice_samples_dir() -> Path:
    cfg = dict(load_config().get("tts") or {})
    raw = str(cfg.get("voice_samples_dir") or "voice samples").strip() or "voice samples"
    return resolve_path(raw)


def cast_path(project_dir: Path) -> Path:
    return paths.voices_dir(project_dir) / _CAST_NAME


def list_samples_by_gender(pool: Path | None = None) -> dict[str, list[Path]]:
    """Audio under ``male/`` and ``female/`` only (root loose files ignored)."""
    root = Path(pool) if pool is not None else voice_samples_dir()
    out: dict[str, list[Path]] = {"male": [], "female": []}
    if not root.is_dir():
        return out
    for gender in ("male", "female"):
        folder = root / gender
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            suf = path.suffix.lower()
            if suf in _VOICE_REF_SKIP_SUFFIXES or suf not in _VOICE_REF_AUDIO_EXTS:
                continue
            out[gender].append(path)
    return out


def read_pool_transcript(pool: Path | None = None) -> str:
    root = Path(pool) if pool is not None else voice_samples_dir()
    path = paths.script(root)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Put the exact words spoken in every pool sample there."
        )
    text = " ".join(path.read_text(encoding="utf-8").split()).strip()
    if not text:
        raise RuntimeError(f"{path} is empty.")
    return text


def sample_rel_path(pool: Path, sample: Path) -> str:
    """Relative path like ``male/foo.mp3`` (posix)."""
    return sample.resolve().relative_to(Path(pool).resolve()).as_posix()


def load_cast(project_dir: Path) -> dict[str, dict[str, str]]:
    path = cast_path(project_dir)
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, str]] = {}
    for speaker, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        gender = str(entry.get("gender") or "").strip().lower()
        sample = str(entry.get("sample") or "").strip().replace("\\", "/")
        if gender not in _GENDERS or not sample:
            continue
        out[str(speaker)] = {"gender": gender, "sample": sample}
    return out


def save_cast(project_dir: Path, cast: dict[str, dict[str, str]]) -> Path:
    path = cast_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve speaker order as given.
    ordered = {
        sp: {"gender": cast[sp]["gender"], "sample": cast[sp]["sample"]} for sp in cast
    }
    path.write_text(
        yaml.safe_dump(ordered, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def infer_speaker_genders(
    speakers: list[str],
    *,
    script: str,
) -> dict[str, str]:
    """LLM: map each speaker → male|female."""
    if not speakers:
        return {}
    client = LLMClient()
    client.require_configured_model()
    system = f"{SPEAKER_GENDER_RULES}\n\n{_JSON_ONLY}"
    excerpt = " ".join(script.split())
    if len(excerpt) > 2500:
        excerpt = excerpt[:2500].rstrip() + "…"
    user = json.dumps(
        {
            "speakers": speakers,
            "script_excerpt": excerpt,
        },
        indent=2,
    )
    data = client.complete_json(system, user)
    raw = data.get("genders") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        raise RuntimeError("Speaker gender LLM response missing genders object.")

    # Match speakers case-insensitively.
    by_lower = {
        str(k).strip().lower(): str(v).strip().lower() for k, v in raw.items()
    }
    out: dict[str, str] = {}
    missing: list[str] = []
    for sp in speakers:
        gender = by_lower.get(sp.strip().lower(), "")
        if gender not in _GENDERS:
            missing.append(sp)
            continue
        out[sp] = gender
    if missing:
        raise RuntimeError(
            "Speaker gender LLM did not return male/female for: "
            + ", ".join(missing)
        )
    return out


def _clear_voice_ref_audio(ref_dir: Path) -> None:
    if not ref_dir.is_dir():
        return
    for path in list(ref_dir.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        if name == VOICE_REF_CONVERTED_NAME:
            path.unlink()
            continue
        if path.stem.lower() != VOICE_REF_STEM:
            continue
        if path.suffix.lower() in _VOICE_REF_AUDIO_EXTS:
            path.unlink()


def materialize_speaker_sample(
    project_dir: Path,
    speaker: str,
    *,
    pool: Path,
    sample_rel: str,
    transcript: str,
) -> Path:
    """Copy pool sample → ``voices/.../voice_ref.<ext>`` + write transcript."""
    src = Path(pool) / sample_rel
    if not src.is_file():
        raise FileNotFoundError(f"Cast sample missing: {src}")
    ref_dir = speaker_ref_dir(project_dir, speaker)
    ref_dir.mkdir(parents=True, exist_ok=True)
    dest = ref_dir / f"{VOICE_REF_STEM}{src.suffix.lower()}"
    # Refresh only when the source changed (copy2 preserves size + mtime), so
    # repeat runs keep the ffmpeg-converted wav cache instead of rebuilding it.
    unchanged = (
        dest.is_file()
        and dest.stat().st_size == src.stat().st_size
        and dest.stat().st_mtime_ns == src.stat().st_mtime_ns
    )
    if not unchanged:
        _clear_voice_ref_audio(ref_dir)
        shutil.copy2(src, dest)
        converted = ref_dir / VOICE_REF_CONVERTED_NAME
        if converted.is_file():
            converted.unlink()
    txt = ref_dir / VOICE_REF_TXT_NAME
    content = transcript + "\n"
    if not txt.is_file() or txt.read_text(encoding="utf-8") != content:
        txt.write_text(content, encoding="utf-8")
    return dest


def ensure_voice_sample_cast(
    project_dir: Path,
    speakers: list[str],
    script: str,
    *,
    force_reassign: bool = False,
    pool_dir: Path | None = None,
    genders: dict[str, str] | None = None,
) -> None:
    """Assign unique gendered samples and materialize voice_ref files.

    A speaker whose ``voices/.../voice_ref.*`` exists but is NOT recorded in
    ``cast.yaml`` is treated as pinned (user-supplied) and left untouched —
    never overwritten by pool casting. Requires a non-empty
    ``voice samples/{male,female}/`` pool for the remaining speakers.
    """
    from content_machine.voice_client import find_voice_ref_source

    project_dir = Path(project_dir)
    pool = Path(pool_dir) if pool_dir is not None else voice_samples_dir()
    recorded = load_cast(project_dir)
    recorded_lower = {k.lower() for k in recorded}

    pinned = [
        sp
        for sp in speakers
        if sp.lower() not in recorded_lower
        and find_voice_ref_source(speaker_ref_dir(project_dir, sp)) is not None
    ]
    for sp in pinned:
        print(f"  Keeping user-supplied voice_ref for {sp!r}", flush=True)
    speakers = [sp for sp in speakers if sp not in pinned]
    if not speakers:
        return

    by_gender = list_samples_by_gender(pool)
    if not by_gender["male"] and not by_gender["female"]:
        raise RuntimeError(
            f"Voice sample pool is empty or missing under {pool}. "
            "Add clips to male/ and female/ plus script.txt "
            "(see tts.voice_samples_dir in config/default.yaml)."
        )

    transcript = read_pool_transcript(pool)
    existing = {} if force_reassign else recorded

    # Index pool samples by relative path.
    rel_to_path: dict[str, Path] = {}
    for gender, paths in by_gender.items():
        for path in paths:
            rel_to_path[sample_rel_path(pool, path)] = path

    cast: dict[str, dict[str, str]] = {}
    used: set[str] = set()

    # Keep valid prior entries for speakers still present.
    existing_by_lower = {k.lower(): (k, v) for k, v in existing.items()}
    for sp in speakers:
        hit = existing.get(sp) or (
            existing_by_lower[sp.lower()][1]
            if sp.lower() in existing_by_lower
            else None
        )
        if hit is None:
            continue
        sample = hit["sample"]
        gender = hit["gender"]
        if sample not in rel_to_path:
            continue
        # Sample folder gender must match recorded gender.
        folder = sample.split("/", 1)[0].lower()
        if folder != gender:
            continue
        if sample in used:
            continue
        cast[sp] = {"gender": gender, "sample": sample}
        used.add(sample)

    need = [sp for sp in speakers if sp not in cast]
    if need:
        if genders is None:
            print(
                f"Inferring voice gender for {len(need)} speaker(s) (LLM)…",
                flush=True,
            )
            gender_map = infer_speaker_genders(need, script=script)
        else:
            injected_lower = {
                str(k).strip().lower(): str(v).strip().lower()
                for k, v in genders.items()
            }
            gender_map = {
                sp: injected_lower.get(sp.lower(), "") for sp in need
            }
            bad = [sp for sp in need if gender_map.get(sp) not in _GENDERS]
            if bad:
                raise RuntimeError(
                    "Injected genders must be male/female for: " + ", ".join(bad)
                )

        for sp in need:
            gender = gender_map[sp]
            available = [
                p
                for p in by_gender[gender]
                if sample_rel_path(pool, p) not in used
            ]
            if not available:
                have = len(by_gender[gender])
                raise RuntimeError(
                    f"Not enough {gender} voice samples for speaker {sp!r} "
                    f"(pool has {have} {gender} sample(s); "
                    f"need more under {pool / gender})."
                )
            pick = random.choice(available)
            rel = sample_rel_path(pool, pick)
            cast[sp] = {"gender": gender, "sample": rel}
            used.add(rel)
            print(
                f"  Cast {sp!r} → {gender}/{pick.name}",
                flush=True,
            )

    ordered_cast = {sp: cast[sp] for sp in speakers if sp in cast}
    save_cast(project_dir, ordered_cast)

    for sp, entry in ordered_cast.items():
        materialize_speaker_sample(
            project_dir,
            sp,
            pool=pool,
            sample_rel=entry["sample"],
            transcript=transcript,
        )
        print(
            f"  Materialized {sp!r} ← {entry['sample']}",
            flush=True,
        )
