"""Segment script.txt into Narrator + quoted-dialogue turns for multi-voice TTS.

Quoted dialogue is sliced deterministically from the script (exact char spans) so
token reconstruction cannot fail. ModernBookNLP (joint) names speakers first when
available; the compact LLM only fills remaining gaps — never rewrites quote text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from content_machine.characters import load_project_characters
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import DIALOGUE_SPEAKER_RULES
from content_machine.title_planner import read_script

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

DIALOGUE_SCRIPT_PATH = "dialogue_script.json"
NARRATOR_SPEAKER = "Narrator"

# Curly / straight quote pairs. Apostrophe-only RIGHT SINGLE (’) mid-word is not an opener.
_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ("\u201c", "\u201d"),  # “ ”
    ("\u2018", "\u2019"),  # ‘ ’
    ('"', '"'),
)

# Same-paragraph continuation: short gap, no blank line → inherit prior speaker slot.
_CONTINUATION_GAP_MAX = 120


@dataclass(frozen=True)
class QuoteSpan:
    start: int
    end: int  # exclusive
    text: str


def dialogue_script_path(project_dir: Path) -> Path:
    return Path(project_dir) / DIALOGUE_SCRIPT_PATH


def load_dialogue_script(project_dir: Path) -> dict[str, Any]:
    path = dialogue_script_path(project_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: content-machine plan-dialogue {project_dir}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_script_tokens(text: str) -> list[str]:
    """Alphanumeric tokens for comparing script coverage (ignores punctuation)."""
    return re.findall(r"[a-z0-9']+", text.lower())


def validate_dialogue_turns(script: str, turns: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Normalize and validate turns; return cleaned ``[{speaker, text}, ...]``."""
    if not isinstance(turns, list) or not turns:
        raise RuntimeError("Dialogue plan must include a non-empty turns list.")

    cleaned: list[dict[str, str]] = []
    for i, raw in enumerate(turns):
        if not isinstance(raw, dict):
            raise RuntimeError(f"Turn {i} must be an object with speaker and text.")
        speaker = " ".join(str(raw.get("speaker", "")).split()).strip() or NARRATOR_SPEAKER
        text = str(raw.get("text", ""))
        if not text.strip():
            raise RuntimeError(f"Turn {i} ({speaker!r}) has empty text.")
        cleaned.append({"speaker": speaker, "text": text})

    if not any(t["speaker"].lower() == NARRATOR_SPEAKER.lower() for t in cleaned):
        raise RuntimeError(
            "Dialogue plan must include at least one Narrator turn "
            "(prose / attributions stay Narrator)."
        )

    script_tokens = normalize_script_tokens(script)
    joined = "".join(t["text"] for t in cleaned)
    if joined != script:
        turn_tokens = normalize_script_tokens(joined)
        if script_tokens != turn_tokens:
            raise RuntimeError(
                "Dialogue turn texts do not reconstruct the script (token mismatch). "
                f"script_tokens={len(script_tokens)} turn_tokens={len(turn_tokens)}. "
                "Each turn.text must be an exact contiguous slice; cover the full script in order."
            )
    return cleaned


def narrator_only_turns(script: str) -> list[dict[str, str]]:
    text = script.strip()
    if not text:
        raise RuntimeError("Cannot build dialogue turns from an empty script.")
    return [{"speaker": NARRATOR_SPEAKER, "text": text}]


def script_has_quoted_dialogue(script: str) -> bool:
    return bool(find_quote_spans(script))


def find_quote_spans(script: str) -> list[QuoteSpan]:
    """Find dialogue quote spans as exact script slices (including quote marks)."""
    spans: list[QuoteSpan] = []
    i = 0
    n = len(script)
    while i < n:
        opener = None
        closer = None
        for o, c in _QUOTE_PAIRS:
            if script.startswith(o, i):
                # Avoid ASCII apostrophe false starts mid-word (don't → skip).
                if o == "'" and i > 0 and (script[i - 1].isalnum()):
                    break
                opener, closer = o, c
                break
        if opener is None:
            i += 1
            continue

        start = i
        j = i + len(opener)
        end: int | None = None
        while j < n:
            if closer and script.startswith(closer, j):
                # ASCII: don't end on apostrophe inside a word (it's → keep scanning).
                if closer == "'" and j + 1 < n and script[j + 1].isalnum():
                    j += 1
                    continue
                # Curly apostrophe mid-word (Don’t) is not a closer either.
                if (
                    closer == "’"
                    and j > 0
                    and j + 1 < n
                    and script[j - 1].isalnum()
                    and script[j + 1].isalnum()
                ):
                    j += 1
                    continue
                end = j + len(closer)
                break
            # New opening quote of same style → treat previous as unclosed to here.
            if script.startswith(opener, j) and j > i + len(opener):
                end = j
                break
            j += 1
        if end is None:
            # Unclosed quote (common for long speeches): take through next blank line or EOF.
            para = script.find("\n\n", i + len(opener))
            end = para if para != -1 else n

        text = script[start:end]
        if text.strip():
            spans.append(QuoteSpan(start=start, end=end, text=text))
        i = end

    # Drop nested/overlapping (keep first).
    spans.sort(key=lambda s: (s.start, s.end))
    out: list[QuoteSpan] = []
    cursor = 0
    for span in spans:
        if span.start < cursor:
            continue
        out.append(span)
        cursor = span.end
    return out


def _normalize_speaker_name(raw: str) -> str:
    cleaned = " ".join(str(raw).split()).strip(" .,;:!?\"'“”‘’")
    cleaned = re.sub(r"^(the|a|an)\s+", "", cleaned, flags=re.IGNORECASE)
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low in {"she", "he", "they", "him", "her", "narrator", "unknown", "none"}:
        return ""
    parts = cleaned.split()
    if len(parts) > 4:
        parts = parts[:4]
    return " ".join(p[:1].upper() + p[1:] for p in parts)


_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "one",
        "of",
        "and",
        "or",
        "her",
        "his",
        "their",
        "my",
        "our",
        "your",
        "new",
        "old",
        "young",
        "youngest",
        "oldest",
    }
)


def _content_tokens(name: str) -> set[str]:
    """Content tokens for fuzzy speaker↔character matching (script-agnostic)."""
    toks = re.findall(r"[a-z]+", name.lower())
    out: set[str] = set()
    for t in toks:
        if t in _STOPWORDS or len(t) < 2:
            continue
        out.add(t)
        # Light English plural fold: maids→maid (not ss/us endings).
        if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
            out.add(t[:-1])
    return out


def match_known_character(name: str, known: list[str]) -> str | None:
    """Map a free-form name onto a known character when tokens overlap clearly."""
    if not name or not known:
        return None
    lower = name.lower().strip()
    for k in known:
        if k.lower() == lower:
            return k
    name_tokens = _content_tokens(name)
    if not name_tokens:
        return None
    best = None
    best_score = 0
    for k in known:
        kt = _content_tokens(k)
        if not kt:
            continue
        if name_tokens == kt:
            return k
        overlap = name_tokens & kt
        if not overlap:
            continue
        # Prefer containment either way, else require 2+ content tokens.
        if overlap == name_tokens or overlap == kt:
            score = len(overlap) + 10
        elif len(overlap) >= 2:
            score = len(overlap)
        else:
            # Single content-token hit only when that token is distinctive (≥4 chars).
            sole = next(iter(overlap))
            score = 3 if len(sole) >= 4 else 0
        if score > best_score:
            best_score = score
            best = k
    return best if best_score > 0 else None


def map_speakers_to_known(speakers: list[str], known: list[str]) -> list[str]:
    """Apply ``match_known_character`` to each speaker name."""
    if not known:
        return list(speakers)
    return [match_known_character(s, known) or s for s in speakers]


def merge_seed_speakers(
    seed: list[str],
    filled: list[str],
    known: list[str] | None = None,
) -> list[str]:
    """Merge seeds with LLM fills, preferring names that resolve to known cast."""
    if len(seed) != len(filled):
        raise RuntimeError(
            f"seed speakers ({len(seed)}) != filled speakers ({len(filled)})."
        )
    known = list(known or [])
    out: list[str] = []
    for s, f in zip(seed, filled):
        s_clean = " ".join(s.split()).strip()
        f_clean = " ".join(f.split()).strip()
        s_known = match_known_character(s_clean, known) if s_clean else None
        f_known = match_known_character(f_clean, known) if f_clean else None
        if s_known:
            out.append(s_known)
        elif f_known:
            out.append(f_known)
        elif s_clean:
            out.append(s_clean)
        else:
            out.append(f_clean)
    return out


def infer_speaker_aliases_llm(
    unknown: list[str],
    known: list[str],
    *,
    max_attempts: int = 2,
) -> dict[str, str]:
    """Map leftover free-form speaker labels onto known cast names."""
    if not unknown or not known:
        return {}
    client = LLMClient()
    client.require_configured_model()
    system = (
        "You map alternate speaker labels onto a known character cast.\n"
        "Return JSON only:\n"
        '{ "aliases": {"Free Label": "Canonical Name"} }\n'
        "Rules:\n"
        "- Every key in free_labels must appear in aliases.\n"
        "- Every aliases value MUST be exactly one of known_characters "
        "(copy spelling exactly).\n"
        "- Use story sense (same person under another description).\n"
        "- Never invent new character names."
    )
    base_user = {
        "known_characters": known,
        "free_labels": unknown,
        "note": "Map each free label to the best known_characters entry.",
    }
    last_error = "unknown error"
    for attempt in range(1, max_attempts + 1):
        user_obj = dict(base_user)
        if attempt > 1:
            user_obj["retry_hint"] = (
                f"Previous attempt failed ({last_error}). "
                "aliases values must be exact known_characters strings."
            )
        try:
            data = client.complete_json(system, json.dumps(user_obj, indent=2))
        except Exception as exc:
            last_error = str(exc)
            print(f"Speaker alias attempt {attempt}/{max_attempts}: {exc}", flush=True)
            continue
        raw = data.get("aliases") if isinstance(data, dict) else None
        if not isinstance(raw, dict):
            last_error = "aliases missing or not an object"
            continue
        out: dict[str, str] = {}
        ok = True
        for label in unknown:
            val = raw.get(label)
            if val is None:
                # Tolerate key whitespace / case drift.
                val = next(
                    (
                        raw[k]
                        for k in raw
                        if str(k).strip().lower() == label.strip().lower()
                    ),
                    None,
                )
            mapped = match_known_character(str(val or ""), known)
            if not mapped:
                ok = False
                last_error = f"bad alias for {label!r}: {val!r}"
                break
            out[label] = mapped
        if ok and len(out) == len(unknown):
            return out
        print(
            f"Speaker alias attempt {attempt}/{max_attempts}: {last_error}",
            flush=True,
        )
    raise RuntimeError(
        f"Speaker alias LLM failed after {max_attempts} attempts: {last_error}"
    )


def unify_speakers_to_known(
    speakers: list[str],
    known: list[str],
    *,
    use_llm: bool = True,
) -> list[str]:
    """Resolve free-form speaker names onto known cast (lexical, then LLM aliases)."""
    if not known:
        return list(speakers)
    mapped = map_speakers_to_known(speakers, known)
    unknown = sorted(
        {
            s
            for s in mapped
            if s.strip()
            and s.lower() != NARRATOR_SPEAKER.lower()
            and match_known_character(s, known) is None
        }
    )
    if not unknown:
        return mapped
    if not use_llm:
        return mapped
    print(
        f"Unifying {len(unknown)} speaker label(s) onto known cast (LLM)…",
        flush=True,
    )
    aliases = infer_speaker_aliases_llm(unknown, known)
    out: list[str] = []
    for s in mapped:
        if s in aliases:
            out.append(aliases[s])
        else:
            out.append(match_known_character(s, known) or s)
    return out


def apply_structural_continuation(
    script: str,
    spans: list[QuoteSpan],
    speakers: list[str],
) -> list[str]:
    """Fill empty speaker slots by inheriting the previous quote in the same paragraph.

    Structural only — no role dictionaries or name guessing from verbs.
    """
    if len(speakers) != len(spans):
        raise RuntimeError(
            f"Speaker count {len(speakers)} != quote count {len(spans)}."
        )
    out = list(speakers)
    last_end = 0
    last_speaker = ""
    for i, span in enumerate(spans):
        gap = script[last_end : span.start]
        name = " ".join(out[i].split()).strip()
        if not name and last_speaker and "\n\n" not in gap and len(gap) < _CONTINUATION_GAP_MAX:
            name = last_speaker
            out[i] = name
        if name:
            last_speaker = name
        last_end = span.end
    return out


def _parse_speakers_payload(data: Any, n: int) -> list[str] | None:
    if not isinstance(data, dict):
        return None
    raw = data.get("speakers")
    if not isinstance(raw, list) or len(raw) != n:
        return None
    out: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            name = str(item.get("speaker") or item.get("name") or "").strip()
        else:
            name = str(item).strip()
        out.append(_normalize_speaker_name(name))
    return out


def infer_speakers_llm(
    script: str,
    spans: list[QuoteSpan],
    *,
    known: list[str],
    seed_speakers: list[str] | None = None,
    max_attempts: int = 3,
) -> list[str]:
    """Ask LLM only for speaker names (not full script text). Retries; raises on failure.

    When ``seed_speakers`` is provided, non-empty seeds are kept and the model is
    asked to fill only the empty slots (full-length array still required).
    """
    if not spans:
        return []

    seeds = list(seed_speakers) if seed_speakers is not None else [""] * len(spans)
    if len(seeds) != len(spans):
        raise RuntimeError(
            f"seed_speakers ({len(seeds)}) != quote count ({len(spans)})."
        )

    # Nothing for the LLM to do.
    if all(s.strip() for s in seeds):
        out = []
        for name in seeds:
            matched = match_known_character(name, known)
            out.append(matched or name)
        return out

    client = LLMClient()
    client.require_configured_model()

    quotes_payload = []
    for i, span in enumerate(spans):
        before = script[max(0, span.start - 80) : span.start]
        after = script[span.end : min(len(script), span.end + 80)]
        preview = " ".join(span.text.split())
        if len(preview) > 180:
            preview = preview[:180].rstrip() + "…"
        quotes_payload.append(
            {
                "index": i,
                "quote": preview,
                "before": " ".join(before.split())[-80:],
                "after": " ".join(after.split())[:80],
                "seed_speaker": seeds[i] or None,
            }
        )

    empty_idxs = [i for i, s in enumerate(seeds) if not s.strip()]
    system = f"{DIALOGUE_SPEAKER_RULES}\n\n{_JSON_ONLY}"
    base_user = {
        "known_characters": known,
        "quotes": quotes_payload,
        "note": (
            "Return exactly one speaker name per quote index "
            f"(speakers length must be {len(spans)}). "
            "Keep seed_speaker values when present; only invent/fill empty seeds. "
            f"Empty indexes: {empty_idxs}. "
            "Prefer known_characters when they fit; otherwise invent stable short names."
        ),
    }

    last_error = "unknown error"
    for attempt in range(1, max_attempts + 1):
        user_obj = dict(base_user)
        if attempt > 1:
            user_obj["retry_hint"] = (
                f"Previous attempt failed ({last_error}). "
                f"Return JSON with speakers array of length {len(spans)}; "
                "no empty names for previously empty seeds; never Narrator."
            )
        user = json.dumps(user_obj, indent=2)
        try:
            data = client.complete_json(system, user)
        except Exception as exc:
            last_error = f"LLM error: {exc}"
            print(
                f"Speaker naming attempt {attempt}/{max_attempts} failed: {exc}",
                flush=True,
            )
            continue

        parsed = _parse_speakers_payload(data, len(spans))
        if parsed is None:
            raw = data.get("speakers") if isinstance(data, dict) else None
            got = 0 if not isinstance(raw, list) else len(raw)
            last_error = f"bad speakers list (got {got}, need {len(spans)})"
            print(
                f"Speaker naming attempt {attempt}/{max_attempts}: {last_error}",
                flush=True,
            )
            continue

        merged = merge_seed_speakers(seeds, parsed, known)
        filled = apply_structural_continuation(script, spans, merged)
        if any(not s.strip() for s in filled):
            empty = sum(1 for s in filled if not s.strip())
            last_error = f"{empty} empty speaker name(s) after continuation"
            print(
                f"Speaker naming attempt {attempt}/{max_attempts}: {last_error}",
                flush=True,
            )
            continue

        out: list[str] = []
        for name in filled:
            matched = match_known_character(name, known)
            out.append(matched or name)
        return out

    raise RuntimeError(
        f"Speaker naming LLM failed after {max_attempts} attempts "
        f"for {len(spans)} quoted span(s): {last_error}"
    )


def build_turns_from_quotes(
    script: str,
    spans: list[QuoteSpan],
    speakers: list[str],
) -> list[dict[str, str]]:
    """Build ordered turns from exact quote spans + narrator gaps."""
    if len(speakers) != len(spans):
        raise RuntimeError(
            f"Speaker count {len(speakers)} != quote count {len(spans)}."
        )
    if not spans:
        return narrator_only_turns(script)

    turns: list[dict[str, str]] = []
    cursor = 0
    pending_ws = ""

    def _emit(speaker: str, text: str) -> None:
        nonlocal pending_ws
        chunk = pending_ws + text
        pending_ws = ""
        if not chunk.strip():
            pending_ws = chunk
            return
        if turns and turns[-1]["speaker"] == speaker:
            turns[-1]["text"] += chunk
        else:
            turns.append({"speaker": speaker, "text": chunk})

    for span, speaker in zip(spans, speakers):
        gap = script[cursor : span.start]
        if gap.strip():
            _emit(NARRATOR_SPEAKER, gap)
        elif gap:
            if turns:
                turns[-1]["text"] += gap
            else:
                pending_ws += gap
        _emit(speaker, span.text)
        cursor = span.end

    tail = script[cursor:]
    if tail.strip():
        _emit(NARRATOR_SPEAKER, tail)
    elif tail and turns:
        turns[-1]["text"] += tail
    elif pending_ws and turns:
        turns[-1]["text"] = pending_ws + turns[-1]["text"]
        pending_ws = ""

    if not turns:
        return narrator_only_turns(script)
    return turns


def plan_dialogue_from_quotes(
    script: str,
    *,
    known: list[str] | None = None,
    speakers: list[str] | None = None,
    use_llm: bool = True,
    use_booknlp: bool = True,
    project_dir: Path | None = None,
    force_booknlp: bool = False,
    max_attempts: int = 3,
) -> list[dict[str, str]]:
    """Deterministic quote slicing + BookNLP/LLM (or provided) speaker names."""
    spans = find_quote_spans(script)
    if not spans:
        return narrator_only_turns(script)

    known = list(known or [])
    if speakers is not None:
        if len(speakers) != len(spans):
            raise RuntimeError(
                f"Provided speakers ({len(speakers)}) != quote count ({len(spans)})."
            )
        named = apply_structural_continuation(script, spans, list(speakers))
        named = [
            match_known_character(s, known) or s
            for s in named
        ]
        if any(not s.strip() for s in named):
            raise RuntimeError(
                "Speaker list still has empty names after structural continuation."
            )
    else:
        seeds = [""] * len(spans)
        if use_booknlp and project_dir is not None:
            from content_machine.booknlp_attribution import (
                booknlp_enabled,
                infer_speakers_booknlp,
            )

            if booknlp_enabled():
                print(
                    f"Naming {len(spans)} quoted dialogue span(s) (ModernBookNLP)…",
                    flush=True,
                )
                seeds = infer_speakers_booknlp(
                    script,
                    spans,
                    Path(project_dir),
                    force=force_booknlp,
                )
                seeds = [
                    match_known_character(s, known) or s if s.strip() else ""
                    for s in seeds
                ]
                seeds = apply_structural_continuation(script, spans, seeds)

        if all(s.strip() for s in seeds):
            named = [
                match_known_character(s, known) or s
                for s in seeds
            ]
        elif use_llm:
            empty = sum(1 for s in seeds if not s.strip())
            print(
                f"Naming {empty}/{len(spans)} remaining quote span(s) (LLM)…",
                flush=True,
            )
            named = infer_speakers_llm(
                script,
                spans,
                known=known,
                seed_speakers=seeds,
                max_attempts=max_attempts,
            )
        else:
            raise RuntimeError(
                "Quoted dialogue requires speaker names: pass speakers=…, "
                "enable ModernBookNLP with project_dir, or use_llm=True."
            )

        if any(not s.strip() for s in named):
            raise RuntimeError(
                "Speaker naming left empty slots after ModernBookNLP/LLM — "
                "refusing Narrator-only collapse."
            )

    named = unify_speakers_to_known(named, known, use_llm=use_llm)
    if any(not s.strip() for s in named):
        raise RuntimeError("Speaker unification left empty speaker names.")

    turns = build_turns_from_quotes(script, spans, named)
    return validate_dialogue_turns(script, turns)


def plan_dialogue(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> dict[str, Any]:
    """Segment script into Narrator + quoted-dialogue turns."""
    project_dir = Path(project_dir)
    out = dialogue_script_path(project_dir)
    if out.exists() and not force:
        print(f"Skipping plan-dialogue (exists): {out}", flush=True)
        return load_dialogue_script(project_dir)

    script = read_script(project_dir)
    known: list[str] = []
    try:
        known = sorted(load_project_characters(project_dir))
    except Exception:
        known = []

    print("Planning dialogue turns…", flush=True)
    try:
        if script_has_quoted_dialogue(script):
            turns = plan_dialogue_from_quotes(
                script,
                known=known,
                use_llm=True,
                use_booknlp=True,
                project_dir=project_dir,
                force_booknlp=force,
            )
        else:
            print("No quoted dialogue found; Narrator-only.", flush=True)
            turns = narrator_only_turns(script)
            turns = validate_dialogue_turns(script, turns)
        plan = {"turns": turns}
    except Exception as exc:
        if script_has_quoted_dialogue(script):
            # Never silently collapse multi-voice scripts to one narrator.
            raise RuntimeError(
                "Dialogue planning failed for a script that has quoted dialogue. "
                f"{exc}"
            ) from exc
        raise
    finally:
        if unload_after:
            LLMClient().unload_models()

    out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    speakers = sorted({t["speaker"] for t in plan["turns"]})
    print(
        f"Wrote dialogue → {out} "
        f"({len(plan['turns'])} turns, speakers={speakers})",
        flush=True,
    )
    return plan


def ensure_dialogue_script(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> dict[str, Any]:
    """Load dialogue_script.json or plan it when missing."""
    path = dialogue_script_path(project_dir)
    if path.exists() and not force:
        return load_dialogue_script(project_dir)
    return plan_dialogue(project_dir, force=force, unload_after=unload_after)
