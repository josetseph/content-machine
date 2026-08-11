"""Resolve script display cues against word-level alignment and build a gapless timeline."""

from __future__ import annotations

from dataclasses import dataclass

from content_machine.models import AlignedTiming, ScriptWordTiming, SentenceTiming

# ASCII + typographic punctuation Whisper/scripts often glue onto tokens.
_EDGE_PUNCT = ".,!?;:\"'()[]“”‘’„—–…«»‹›`"


def normalize_token(text: str) -> str:
    """Lowercase and strip edge punctuation so cues match Whisper tokens with curly quotes."""
    t = (
        text.lower()
        .replace("\u2019", "'")  # ’
        .replace("\u2018", "'")  # ‘
        .replace("\u02bc", "'")
        .replace("\u201c", "")  # “
        .replace("\u201d", "")  # ”
        .replace("\u200a", "")
        .replace("\u200b", "")
        .strip()
    )
    return t.strip(_EDGE_PUNCT)


def tokenize_phrase(text: str) -> list[str]:
    return [tok for w in text.split() if (tok := normalize_token(w))]


@dataclass
class ResolvedCue:
    cue_text: str
    word_index: int
    start: float


def find_cue_word_index(
    words: list[ScriptWordTiming],
    cue_text: str,
    *,
    min_index: int = 0,
) -> int:
    """Find the first word index where ``cue_text`` matches as a contiguous token run."""
    cue_tokens = tokenize_phrase(cue_text)
    if not cue_tokens:
        raise ValueError(f"Empty cue_text {cue_text!r}")
    if not words:
        raise ValueError("No aligned words available to resolve cues")

    n = len(cue_tokens)
    # Skip words that normalize to nothing (standalone em dashes, ellipses,
    # bare quotes) — tokenize_phrase drops them from the cue side, so keeping
    # them in the haystack would make exact script phrases unresolvable.
    hay: list[str] = []
    hay_word_idx: list[int] = []
    for wi, w in enumerate(words):
        tok = normalize_token(w.word)
        if tok:
            hay.append(tok)
            hay_word_idx.append(wi)
    start_at = 0
    while start_at < len(hay_word_idx) and hay_word_idx[start_at] < max(0, min_index):
        start_at += 1
    for i in range(start_at, len(hay) - n + 1):
        if hay[i : i + n] == cue_tokens:
            return hay_word_idx[i]

    raise ValueError(
        f"Could not resolve cue {cue_text!r} in script words "
        f"(searched from index {start_at}). Use an exact contiguous phrase from the script."
    )


def resolve_cues(
    cue_texts: list[str],
    words: list[ScriptWordTiming],
) -> list[ResolvedCue]:
    """Resolve ordered cues; each cue must appear at or after the previous match."""
    resolved: list[ResolvedCue] = []
    cursor = 0
    for cue in cue_texts:
        idx = find_cue_word_index(words, cue, min_index=cursor)
        resolved.append(
            ResolvedCue(cue_text=cue, word_index=idx, start=float(words[idx].start))
        )
        cursor = idx + 1
    return resolved


def script_slice_between(
    words: list[ScriptWordTiming],
    sentences: list[SentenceTiming],
    start_word: int,
    end_word: int | None,
) -> tuple[str, list[int]]:
    """Narration text + overlapping sentence ids for words [start_word, end_word)."""
    if not words:
        return "", []
    end = len(words) if end_word is None else min(end_word, len(words))
    start = max(0, min(start_word, len(words)))
    if start >= end:
        end = min(start + 1, len(words))
    chunk = words[start:end]
    narration = " ".join((w.surface or w.word) for w in chunk)
    # Prefer original sentence casing when the span covers whole sentences.
    by_id = {s.id: s for s in sentences}
    sid_set = sorted({w.sentence_id for w in chunk})
    if sid_set and all(sid in by_id for sid in sid_set):
        # If the chunk is exactly those sentences' tokens, use sentence text.
        sent_text = " ".join(by_id[sid].text for sid in sid_set)
        chunk_tokens = [t for w in chunk if (t := normalize_token(w.word))]
        if tokenize_phrase(sent_text) == chunk_tokens:
            narration = sent_text
    return narration, sid_set


def build_display_windows(
    resolved: list[ResolvedCue],
    *,
    audio_duration: float,
    lead_with_first: bool = True,
) -> list[tuple[float, float]]:
    """Absolute [start, end) windows on the audio timeline (gapless to audio_duration)."""
    if not resolved:
        return []
    starts = [r.start for r in resolved]
    if lead_with_first:
        starts[0] = 0.0
    # Enforce monotonic non-decreasing starts (ties get a tiny epsilon later via ends).
    for i in range(1, len(starts)):
        if starts[i] < starts[i - 1]:
            starts[i] = starts[i - 1]
    windows: list[tuple[float, float]] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else float(audio_duration)
        if end <= start:
            end = start + 0.1
        windows.append((start, end))
    # Ensure last window reaches audio end.
    if windows:
        s, _ = windows[-1]
        windows[-1] = (s, max(s + 0.1, float(audio_duration)))
    return windows


def pick_split_cue(
    words: list[ScriptWordTiming],
    start_word: int,
    end_word: int,
) -> tuple[str, int]:
    """Choose a mid-span cue near the temporal midpoint (prefer sentence boundary)."""
    if end_word - start_word < 4:
        mid = start_word + max(1, (end_word - start_word) // 2)
        cue = " ".join(
            (w.surface or w.word) for w in words[mid : mid + min(3, end_word - mid)]
        )
        return cue, mid

    t0 = words[start_word].start
    t1 = words[end_word - 1].end
    mid_t = (t0 + t1) / 2.0

    # Prefer first word of a sentence near the midpoint.
    best_i = start_word + 1
    best_dist = abs(words[best_i].start - mid_t)
    for i in range(start_word + 1, end_word - 1):
        at_boundary = words[i].sentence_id != words[i - 1].sentence_id
        dist = abs(words[i].start - mid_t)
        score = dist - (0.35 if at_boundary else 0.0)
        if score < best_dist:
            best_dist = score
            best_i = i

    span = min(4, end_word - best_i)
    cue = " ".join((w.surface or w.word) for w in words[best_i : best_i + span])
    return cue, best_i


def split_long_holds(
    cue_texts: list[str],
    words: list[ScriptWordTiming],
    *,
    audio_duration: float,
    max_hold_sec: float,
) -> list[str]:
    """Insert mid-cues until no display window exceeds ``max_hold_sec`` (when possible).

    Runs until every hold fits, a span is too short to split, or a new cue would
    collide with an existing one — no fixed round cap.
    """
    cues = list(cue_texts)
    if not cues or max_hold_sec <= 0 or len(words) < 4:
        return cues

    while True:
        resolved = resolve_cues(cues, words)
        windows = build_display_windows(
            resolved, audio_duration=audio_duration, lead_with_first=True
        )
        longest_i = max(range(len(windows)), key=lambda i: windows[i][1] - windows[i][0])
        dur = windows[longest_i][1] - windows[longest_i][0]
        if dur <= max_hold_sec:
            break

        # Word span for this window.
        start_w = resolved[longest_i].word_index
        end_w = (
            resolved[longest_i + 1].word_index
            if longest_i + 1 < len(resolved)
            else len(words)
        )
        if end_w - start_w < 6:
            break  # cannot split further usefully

        new_cue, _ = pick_split_cue(words, start_w, end_w)
        # Insert after longest_i
        insert_at = longest_i + 1
        # Avoid duplicating an existing cue string in the same neighborhood.
        if new_cue.lower() in {c.lower() for c in cues}:
            # Nudge one word forward.
            mid = start_w + (end_w - start_w) // 2 + 1
            if mid >= end_w - 1:
                break
            new_cue = " ".join(
                (w.surface or w.word) for w in words[mid : mid + min(3, end_w - mid)]
            )
            if new_cue.lower() in {c.lower() for c in cues}:
                break  # nudged cue still collides — stop splitting this window
        cues.insert(insert_at, new_cue)

    return cues


def timeline_duration(aligned: AlignedTiming) -> float:
    if aligned.total_duration > 0:
        return float(aligned.total_duration)
    if aligned.words:
        return float(aligned.words[-1].end)
    if aligned.sentences:
        return float(aligned.sentences[-1].end)
    return 0.0
