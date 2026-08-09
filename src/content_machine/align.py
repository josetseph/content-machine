from __future__ import annotations

import difflib
from pathlib import Path

from content_machine.models import (
    AlignedTiming,
    ScriptWordTiming,
    SentenceTiming,
    WhisperRaw,
)
from content_machine.transcribe import split_sentences


def align_script_to_whisper(
    script_path: Path,
    whisper_raw: WhisperRaw,
    output_path: Path,
    audio_duration: float | None = None,
) -> AlignedTiming:
    sentences = split_sentences(script_path.read_text())
    whisper_words = _flatten_whisper_words(whisper_raw)
    script_words = _tokenize_script(sentences)

    mapping = _align_word_sequences(script_words, whisper_words)
    aligned_sentences: list[SentenceTiming] = []
    aligned_words: list[ScriptWordTiming] = []

    cursor = 0
    for sid, sentence in enumerate(sentences):
        surface_words = _tokenize_sentence_surface(sentence)
        sent_words = [w.lower() for w in surface_words]
        if not sent_words:
            continue
        indices = mapping[cursor : cursor + len(sent_words)]
        word_timings: list[ScriptWordTiming] = []
        for offset, token in enumerate(sent_words):
            widx = indices[offset] if offset < len(indices) else None
            if widx is None or not whisper_words:
                # Step from the latest word INCLUDING this sentence's buffer,
                # so consecutive unmatched words advance 0.35s each instead of
                # stacking on the same timestamp.
                if word_timings:
                    prev_end = word_timings[-1].end
                elif aligned_words:
                    prev_end = aligned_words[-1].end
                elif aligned_sentences:
                    prev_end = aligned_sentences[-1].end
                else:
                    prev_end = 0.0
                start = prev_end
                end = start + 0.35
            else:
                ww = whisper_words[widx]
                start = float(ww.start)
                end = float(ww.end)
            wt = ScriptWordTiming(
                index=len(aligned_words) + offset,
                word=token,
                start=start,
                end=max(end, start + 0.05),
                sentence_id=sid,
                surface=surface_words[offset],
            )
            word_timings.append(wt)

        cursor += len(sent_words)
        start = word_timings[0].start
        end = word_timings[-1].end
        # Re-index globally as we append.
        for i, wt in enumerate(word_timings):
            wt.index = len(aligned_words) + i
        aligned_words.extend(word_timings)

        aligned_sentences.append(
            SentenceTiming(id=sid, text=sentence, start=start, end=end)
        )

    speech_end = aligned_words[-1].end if aligned_words else (
        aligned_sentences[-1].end if aligned_sentences else 0.0
    )
    total = float(audio_duration) if audio_duration and audio_duration > 0 else speech_end
    if total < speech_end:
        total = speech_end

    result = AlignedTiming(
        sentences=aligned_sentences,
        words=aligned_words,
        total_duration=total,
        alignment_method="whisper_sequence",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.model_dump_json(indent=2))
    return result


def _flatten_whisper_words(whisper_raw: WhisperRaw):
    from content_machine.models import WordTiming

    words: list[WordTiming] = []
    for seg in whisper_raw.segments:
        if seg.words:
            words.extend(seg.words)
        else:
            for token in _tokenize_sentence(seg.text):
                words.append(WordTiming(word=token, start=seg.start, end=seg.end))
    return words


def _tokenize_script(sentences: list[str]) -> list[str]:
    tokens: list[str] = []
    for sentence in sentences:
        tokens.extend(_tokenize_sentence(sentence))
    return tokens


def _tokenize_sentence(text: str) -> list[str]:
    return [w.lower() for w in _tokenize_sentence_surface(text)]


def _tokenize_sentence_surface(text: str) -> list[str]:
    return [w.strip(".,!?;:\"'()[]") for w in text.split() if w.strip()]


def _align_word_sequences(script_words: list[str], whisper_words) -> list[int]:
    if not whisper_words:
        return []
    whisper_tokens = [w.word.lower().strip(".,!?;:\"'()[]") for w in whisper_words]
    matcher = difflib.SequenceMatcher(None, script_words, whisper_tokens)
    mapping: list[int | None] = [None] * len(script_words)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in {"equal", "replace"}:
            for offset, j in enumerate(range(j1, j2)):
                # Clamp to this opcode's script range: a longer whisper side
                # must not overwrite indices that belong to later opcodes.
                if offset >= i2 - i1:
                    break
                mapping[i1 + offset] = j
    last = 0
    for i, idx in enumerate(mapping):
        if idx is None:
            mapping[i] = min(last, len(whisper_words) - 1)
        last = mapping[i]  # type: ignore[index]
    return [int(i) for i in mapping if i is not None]


def align_script_proportional(
    script_path: Path,
    audio_path: Path,
    output_path: Path,
) -> AlignedTiming:
    """Fallback: distribute sentences (and words) across narration duration."""
    from content_machine.audio_utils import get_audio_duration
    from content_machine.config import load_config
    from content_machine.timing import estimate_speech_duration

    sentences = split_sentences(script_path.read_text())
    audio_total = get_audio_duration(audio_path)
    align_cfg = load_config().get("alignment", {})
    wpm = align_cfg.get("words_per_minute", 150.0)

    if not sentences:
        result = AlignedTiming(
            sentences=[],
            words=[],
            total_duration=audio_total,
            alignment_method="proportional",
        )
    else:
        weights = [max(1, len(s.split())) for s in sentences]
        word_count = sum(weights)
        estimated = estimate_speech_duration(word_count, wpm)
        # Use full audio as timeline so assemble can cover the whole file.
        # Speech estimate only used when audio is wildly longer than narration.
        if audio_total > estimated * 1.5:
            speech_total = estimated * 1.05
        else:
            speech_total = audio_total
        weight_sum = sum(weights)
        cursor = 0.0
        aligned: list[SentenceTiming] = []
        aligned_words: list[ScriptWordTiming] = []
        for sid, (sentence, weight) in enumerate(zip(sentences, weights)):
            duration = speech_total * (weight / weight_sum)
            sent_start = cursor
            sent_end = cursor + duration
            tokens_surface = _tokenize_sentence_surface(sentence) or ["…"]
            tokens = [t.lower() for t in tokens_surface]
            step = duration / len(tokens)
            for i, token in enumerate(tokens):
                w_start = sent_start + i * step
                w_end = sent_start + (i + 1) * step
                aligned_words.append(
                    ScriptWordTiming(
                        index=len(aligned_words),
                        word=token,
                        start=w_start,
                        end=w_end,
                        sentence_id=sid,
                        surface=tokens_surface[i],
                    )
                )
            aligned.append(
                SentenceTiming(id=sid, text=sentence, start=sent_start, end=sent_end)
            )
            cursor += duration
        result = AlignedTiming(
            sentences=aligned,
            words=aligned_words,
            total_duration=max(audio_total, cursor),
            alignment_method="proportional",
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.model_dump_json(indent=2))
    return result
