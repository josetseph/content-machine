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


def _normalized_haystack(
    words: list[ScriptWordTiming],
) -> tuple[list[str], list[int]]:
    """Normalized tokens + their word indexes, skipping words that normalize
    to nothing (standalone em dashes, ellipses, bare quotes) — tokenize_phrase
    drops those from the cue side, so keeping them in the haystack would make
    exact script phrases unresolvable."""
    hay: list[str] = []
    idx: list[int] = []
    for wi, w in enumerate(words):
        tok = normalize_token(w.word)
        if tok:
            hay.append(tok)
            idx.append(wi)
    return hay, idx


def find_cue_word_index(
    words: list[ScriptWordTiming],
    cue_text: str,
    *,
    min_index: int = 0,
    haystack: tuple[list[str], list[int]] | None = None,
) -> int:
    """Find the first word index where ``cue_text`` matches as a contiguous token run.

    Pass a prebuilt ``haystack`` (from ``_normalized_haystack``) when resolving
    many cues against the same words — building it dominates on long scripts.
    """
    cue_tokens = tokenize_phrase(cue_text)
    if not cue_tokens:
        raise ValueError(f"Empty cue_text {cue_text!r}")
    if not words:
        raise ValueError("No aligned words available to resolve cues")

    n = len(cue_tokens)
    hay, hay_word_idx = (
        haystack if haystack is not None else _normalized_haystack(words)
    )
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
    haystack = _normalized_haystack(words)
    resolved: list[ResolvedCue] = []
    cursor = 0
    for cue in cue_texts:
        idx = find_cue_word_index(words, cue, min_index=cursor, haystack=haystack)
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

    # Resolve ONCE, then split by word index — inserted cues carry their own
    # index from pick_split_cue, so no re-resolution is needed. Every over-long
    # window splits per round (previously one split per full re-resolve, which
    # was minutes of O(k²·w) Python on hour-long chapters).
    entries: list[tuple[str, int]] = [
        (r.cue_text, r.word_index) for r in resolve_cues(cues, words)
    ]
    seen = {c.lower() for c in cues}
    unsplittable: set[int] = set()

    while True:
        starts = [float(words[wi].start) for _, wi in entries]
        if starts:
            starts[0] = 0.0
        for i in range(1, len(starts)):
            if starts[i] < starts[i - 1]:
                starts[i] = starts[i - 1]

        inserted = False
        new_entries: list[tuple[str, int]] = []
        for i, (cue, wi) in enumerate(entries):
            new_entries.append((cue, wi))
            start_t = starts[i]
            end_t = starts[i + 1] if i + 1 < len(starts) else float(audio_duration)
            end_w = entries[i + 1][1] if i + 1 < len(entries) else len(words)
            if end_t - start_t <= max_hold_sec or wi in unsplittable:
                continue
            if end_w - wi < 6:
                unsplittable.add(wi)
                continue

            new_cue, split_w = pick_split_cue(words, wi, end_w)
            # Avoid duplicating an existing cue string (re-resolution downstream
            # matches by text, so duplicates would land on the wrong word).
            if new_cue.lower() in seen:
                # Nudge one word forward.
                mid = wi + (end_w - wi) // 2 + 1
                if mid >= end_w - 1:
                    unsplittable.add(wi)
                    continue
                new_cue = " ".join(
                    (w.surface or w.word) for w in words[mid : mid + min(3, end_w - mid)]
                )
                split_w = mid
                if new_cue.lower() in seen:
                    unsplittable.add(wi)
                    continue
            seen.add(new_cue.lower())
            new_entries.append((new_cue, split_w))
            inserted = True

        entries = new_entries
        if not inserted:
            break

    return [c for c, _ in entries]


def _ceil_int(value: float) -> int:
    """Ceil with a hair of tolerance, so 24.000000001 frames is not 25."""
    rounded = round(value)
    return rounded if abs(value - rounded) < 1e-6 else int(value) + (value > int(value))


def timeline_duration(aligned: AlignedTiming) -> float:
    if aligned.total_duration > 0:
        return float(aligned.total_duration)
    if aligned.words:
        return float(aligned.words[-1].end)
    if aligned.sentences:
        return float(aligned.sentences[-1].end)
    return 0.0

def merge_short_holds(
    cue_texts: list[str],
    words: list[ScriptWordTiming],
    *,
    audio_duration: float,
    min_hold_sec: float,
) -> list[str]:
    """Drop cues that would put a picture on screen for less than ``min_hold_sec``.

    There was a ceiling on how long a shot may run and no floor on how short it
    may be, so one run produced beats of 0.92s. A clip that brief cannot show a
    movement completing: the reference-to-video model renders a figure running
    without going anywhere, because there is no room for it to travel. Measured
    guidance puts coherent AI video at 3-10s and narrated storytelling at 5-15s
    per shot, so anything under a few seconds is below both floors.

    Dropping a cue merges its window into the shot before it, which is the
    conservative direction: a picture held slightly longer reads as a held shot,
    while one held too briefly reads as a glitch.
    """
    cues = list(cue_texts)
    if len(cues) < 2 or min_hold_sec <= 0:
        return cues

    while len(cues) > 1:
        resolved = resolve_cues(cues, words)
        if len(resolved) != len(cues):
            return cues  # a cue no longer resolves; leave the list alone
        windows = build_display_windows(
            resolved, audio_duration=audio_duration, lead_with_first=True
        )
        short = [
            i for i, (a, b) in enumerate(windows) if (b - a) < min_hold_sec
        ]
        if not short:
            return cues
        # Drop the shortest first: merging it may lift its neighbours over the
        # floor, so re-measuring each round removes fewer cues than one pass.
        worst = min(short, key=lambda i: windows[i][1] - windows[i][0])
        # The opening shot has no predecessor to merge back into, so dropping
        # the cue that opens it would delete the first picture. Drop the next
        # cue instead, which merges the shot forward.
        cues.pop(worst + 1 if worst == 0 else worst)
    return cues
