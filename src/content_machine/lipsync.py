"""Lip sync for reference-to-video: mouths that match the narration we recorded.

MiniMax H3 will happily generate speech on its own, but the voice it invents is
not the voice in the finished video — so a clip that lip-syncs its own invention
is worse than one that keeps its mouth shut. ``MiniMaxH3ReferenceToVideo`` takes
a ``ref_audios`` input, which lets us hand it the real line instead: the mouth
then matches the Qwen3-TTS audio the viewer actually hears.

**Only character dialogue.** The narrator is not in the frame, and a character
mouthing a narrator's sentence is a worse artifact than no lip sync at all. So
the speech that drives a clip is exactly the non-Narrator turns of
``dialogue_script.json`` and nothing else.

**Where the audio comes from.** Per-turn wavs do not survive synthesis — the
turns are concatenated into one file — but that file is the better source
anyway, because it is what the viewer hears. Each turn is located in
``aligned_timing.json`` by aligning its tokens against the aligned transcript,
which gives a start and end on the timeline.

**Why the track is beat-length with silence in it.** The audio handed to the
model spans the whole clip, carrying the line at the offset it actually falls
at, with everything else muted. That does two jobs at once: the mouth starts
moving at the right moment rather than on frame one, and the narrator's own
sentences never reach the model, so a character cannot end up mouthing them.
"""

from __future__ import annotations

import difflib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from content_machine import paths
from content_machine.timing import slugify
from content_machine.audio_utils import find_ffmpeg
from content_machine.dialogue_planner import NARRATOR_SPEAKER, normalize_script_tokens
from content_machine.models import MotionBeat
from content_machine.progress import current_reporter


@dataclass(frozen=True)
class VoiceCue:
    """One speaker's line in one shot, as a clip-length track.

    One cue per speaker, never one merged track for a whole shot: two characters
    sharing a clip and sharing an audio reference gives the model no way to tell
    who is talking, and it syncs both mouths to all of it. ``ref_audios`` is an
    autogrow list precisely so each figure can have its own.
    """

    handle: str
    speaker: str
    track: Path
    # The words, verbatim. MiniMax wants dialogue written out and tagged with a
    # speaker id — the audio alone is a timbre and timing hint, and its
    # documented failure mode is reading the reference from 0 s regardless of
    # where the silence says the line starts. The text is what actually drives
    # the mouth.
    line: str = ""
    # When the line actually starts, in seconds from the top of the clip. The
    # prompt used to assert every line began within 0.3s while handing the model
    # a reference track silent for the first 1.6 — instruction and audio
    # disagreeing about when the mouth should move. Last, so the existing
    # positional VoiceCue(handle, speaker, track, line) keeps working.
    start: float = 0.0
    # When the line is over. Clip length is rounded up onto the frame grid, so
    # the timeline shows only the first ~85% of a speaking clip; a model that
    # paces the line to fill the whole clip is behind the sound throughout.
    ends: float = 0.0


@dataclass(frozen=True)
class SpeechSpan:
    """One character's spoken line, located on the finished narration timeline."""

    speaker: str
    text: str
    start: float
    end: float
    # The words this line is made of, each with its own window. A span clipped
    # to a shot has to clip its TEXT too: one turn ran 18.12-28.36s across three
    # beats, and every one of them was handed the whole ten-second line, so the
    # model chose which part to say. One clip's mouth said "Besides, I had no
    # idea the cranes were going to steal" while the audio under it said "I
    # belong to the Stork family". Same line, different halves.
    words: tuple[tuple[float, float, str], ...] = ()

    @property
    def seconds(self) -> float:
        return max(0.0, self.end - self.start)

    def text_between(self, lo: float, hi: float) -> str:
        """Just the words audible in ``lo``-``hi``. Whole text if unknown."""
        if not self.words:
            return self.text
        kept = [w for a, b, w in self.words if (a + b) / 2 >= lo and (a + b) / 2 <= hi]
        return " ".join(kept).strip() or self.text


def _load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _words_between(
    project_dir: Path, start: float, end: float
) -> tuple[tuple[float, float, str], ...]:
    """Word windows inside ``start``-``end``, from the aligned transcript.

    This is what lets a span clipped to a shot clip its text as well. Empty when
    there is no alignment, in which case the clipped span keeps the whole line —
    worse, but no worse than before this existed.
    """
    timing = _load_json(paths.aligned(Path(project_dir)))
    if not isinstance(timing, dict):
        return ()
    words = timing.get("words")
    if not isinstance(words, list):
        return ()
    out: list[tuple[float, float, str]] = []
    for w in words:
        if not isinstance(w, dict):
            continue
        try:
            a, b = float(w.get("start", 0.0)), float(w.get("end", 0.0))
        except (TypeError, ValueError):
            continue
        mid = (a + b) / 2
        if b <= a or mid < start or mid > end:
            continue
        surface = str(w.get("surface") or w.get("word") or "").strip()
        if surface:
            out.append((a, b, surface))
    return tuple(out)


def dialogue_spans(project_dir: Path) -> list[SpeechSpan]:
    """Every character line, with the timeline window it occupies.

    Prefers ``turns.json`` beside the narration, written at synthesis time from
    the sample counts that built the file. Those offsets are exact. Falls back to
    aligning the script against the Whisper transcript, which is an estimate —
    correct to within a word boundary, and word boundaries drift by tens of
    milliseconds, which is visible on a mouth. Projects whose narration predates
    the manifest still work; re-run generate-voice to get the exact version.
    """
    exact = _spans_from_manifest(project_dir)
    if exact is not None:
        return exact
    return _spans_from_alignment(project_dir)


def _spans_from_manifest(project_dir: Path) -> list[SpeechSpan] | None:
    """Character lines from the offsets recorded when the audio was made."""
    from content_machine.video_assembler import _find_audio

    try:
        narration = _find_audio(Path(project_dir))
    except (FileNotFoundError, RuntimeError):
        return None
    from content_machine.voice_client import turn_manifest_path

    data = _load_json(turn_manifest_path(narration))
    if not isinstance(data, dict):
        return None
    turns = data.get("turns")
    if not isinstance(turns, list) or not turns:
        return None

    spans: list[SpeechSpan] = []
    for turn in turns:
        speaker = " ".join(str(turn.get("speaker") or "").split()).strip()
        if not speaker or speaker == NARRATOR_SPEAKER:
            continue
        start = float(turn.get("start", 0.0))
        end = float(turn.get("end", start))
        if end <= start:
            continue
        spans.append(
            SpeechSpan(
                speaker=speaker,
                text=" ".join(str(turn.get("text") or "").split()).strip(),
                start=start,
                end=end,
                words=_words_between(project_dir, start, end),
            )
        )
    return spans


def _spans_from_alignment(project_dir: Path) -> list[SpeechSpan]:
    """Fallback: locate each turn in the Whisper transcript.

    Turns and the aligned transcript are two tokenisations of the same script,
    so they are aligned with difflib rather than assumed to agree token for
    token — punctuation restoration and Whisper both move boundaries around, and
    a fixed offset would drift further into the video the longer it ran.
    """
    project_dir = Path(project_dir)
    script = _load_json(paths.dialogue(project_dir))
    timing = _load_json(paths.aligned(project_dir))
    if not isinstance(script, dict) or not isinstance(timing, dict):
        return []
    turns = script.get("turns") or []
    words = timing.get("words") or []
    if not turns or not words:
        return []

    # Flatten both sides to token sequences, remembering which turn each
    # script token came from and which word each transcript token came from.
    script_tokens: list[str] = []
    token_turn: list[int] = []
    for i, turn in enumerate(turns):
        for tok in normalize_script_tokens(str(turn.get("text") or "")):
            script_tokens.append(tok)
            token_turn.append(i)

    word_tokens: list[str] = []
    token_word: list[int] = []
    for j, word in enumerate(words):
        toks = normalize_script_tokens(str(word.get("word") or word.get("surface") or ""))
        for tok in toks:
            word_tokens.append(tok)
            token_word.append(j)

    if not script_tokens or not word_tokens:
        return []

    # turn index -> matched word indices
    hits: dict[int, list[int]] = {}
    matcher = difflib.SequenceMatcher(a=script_tokens, b=word_tokens, autojunk=False)
    for a0, b0, size in matcher.get_matching_blocks():
        for k in range(size):
            hits.setdefault(token_turn[a0 + k], []).append(token_word[b0 + k])

    spans: list[SpeechSpan] = []
    for i, turn in enumerate(turns):
        speaker = " ".join(str(turn.get("speaker") or "").split()).strip()
        if not speaker or speaker == NARRATOR_SPEAKER:
            continue
        matched = hits.get(i)
        if not matched:
            continue
        first, last = min(matched), max(matched)
        start = float(words[first].get("start", 0.0))
        end = float(words[last].get("end", start))
        if end <= start:
            continue
        spans.append(
            SpeechSpan(
                speaker=speaker,
                text=" ".join(str(turn.get("text") or "").split()).strip(),
                start=start,
                end=end,
                words=_words_between(project_dir, start, end),
            )
        )
    return spans


# Shorter than a spoken syllable, so nothing below this can carry a mouth.
_MIN_SPAN_SECONDS = 0.15


def spans_for_beat(beat: MotionBeat, spans: list[SpeechSpan]) -> list[SpeechSpan]:
    """Lines that overlap this beat's clip, clipped to it and made relative.

    Relative because the model is handed one clip-length track: a line that
    starts two seconds into the beat has to start two seconds into the audio, or
    the mouth moves at the wrong time.
    """
    clip_start = float(beat.start)
    clip_end = clip_start + float(beat.seconds)
    out: list[SpeechSpan] = []
    for span in spans:
        lo = max(span.start, clip_start)
        hi = min(span.end, clip_end)
        # A sliver left by a cut through the middle of a word is not a line.
        # One beat opened with 0.06s of speech, then 1.5s of silence, then the
        # real line: the gate unmuted that blip, so the track appeared to start
        # talking at t=0 and the model had two onsets to choose between.
        if hi - lo < _MIN_SPAN_SECONDS:
            continue
        out.append(
            SpeechSpan(
                speaker=span.speaker,
                text=span.text_between(lo, hi),
                start=lo - clip_start,
                end=hi - clip_start,
                words=tuple(
                    (a - clip_start, b - clip_start, w)
                    for a, b, w in span.words
                    if (a + b) / 2 >= lo and (a + b) / 2 <= hi
                ),
            )
        )
    return out


def speaking_handles(beat: MotionBeat, spans: list[SpeechSpan]) -> dict[str, str]:
    """Blocking handle -> speaker, for the lines staged in this shot.

    A line whose speaker is not staged in the shot is dropped: telling the model
    that someone off-frame is talking invites it to put them on frame.

    Matched on the slug, because the blocking name is whatever the planner wrote
    and the speaker name comes from the dialogue attribution. Across one 13-beat
    plan the model returned "The Stork", "the stork" and "the_stork" for the same
    bird, and an exact lookup here silently dropped every variant: three of six
    speaking beats got no lip sync at all. Worse than losing the mouth movement,
    they got no reference audio either, so the model invented its own speech and
    its own timing — and the clip carrying that invented voice was then not
    excluded from the foley bed, because exclusion follows the lip-sync cue. The
    result was MiniMax and the narrator saying the same line, seconds apart.
    """
    by_character = {
        slugify(f.character): f.handle
        for f in beat.blocking
        if f.character and f.handle
    }
    found: dict[str, str] = {}
    for span in spans:
        handle = by_character.get(slugify(span.speaker))
        if handle:
            found[handle] = span.speaker
    return found


def lipsync_dir(project_dir: Path) -> Path:
    return paths.lipsync_dir(project_dir)


def voice_track_path(project_dir: Path, scene_id: int, handle: str = "") -> Path:
    return paths.voice_track(project_dir, scene_id, handle)


def beat_has_voice(project_dir: Path, scene_id: int) -> bool:
    """True when any speaker track exists for this beat."""
    return bool(list(lipsync_dir(project_dir).glob(f"voice_{int(scene_id):04d}*.wav")))


def build_voice_track(
    project_dir: Path,
    beat: MotionBeat,
    spans: list[SpeechSpan],
    narration: Path,
    dest: Path,
) -> Path | None:
    """A clip-length track carrying only this beat's character speech.

    Everything outside a line is muted rather than cut, so offsets survive: the
    model receives audio the same length as the clip it is generating, with the
    line where the line actually is.
    """
    if not spans:
        return None
    seconds = float(beat.seconds)
    if seconds <= 0:
        return None

    windows = []
    for span in spans:
        lo = max(0.0, span.start)
        hi = min(seconds, span.end)
        if hi > lo:
            windows.append(f"between(t,{lo:.3f},{hi:.3f})")
    if not windows:
        return None

    dest.parent.mkdir(parents=True, exist_ok=True)
    # The sum is 1 inside any window and 0 outside; lines never overlap because
    # they are consecutive turns of one script.
    gate = "+".join(windows)
    try:
        subprocess.run(
            [
                find_ffmpeg(), "-y", "-loglevel", "error",
                "-ss", f"{float(beat.start):.3f}",
                "-t", f"{seconds:.3f}",
                "-i", str(narration),
                # apad + an output -t guarantee the promised length. Clip
                # length is rounded up onto the frame grid, so on the final
                # beat the narration runs out first and the track came back
                # 0.59s short of the clip it was cut for.
                "-af", f"volume=volume='{gate}':eval=frame,aresample=48000,apad",
                "-ac", "1",
                "-t", f"{seconds:.3f}",
                str(dest),
            ],
            check=True,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        # Lip sync is an enhancement, not the render. A track that will not cut
        # costs this clip its mouth movement; it must not cost the run.
        detail = getattr(exc, "stderr", b"") or b""
        current_reporter().log(
            f"    (could not cut a voice track for scene {beat.scene_id}: "
            f"{detail.decode(errors='replace').strip().splitlines()[-1] if detail else exc})"
        )
        dest.unlink(missing_ok=True)
        return None
    return dest


def min_speech_seconds() -> float:
    """Below this, a beat is not worth lip-syncing.

    Measured on the current project: a beat catching the last 0.21 s of a line
    produced a track peaking at -46.7 dB against -3.1 dB for a beat that holds a
    whole line. The mouth would barely move, and the clip would still be pulled
    out of the foley bed to avoid an echo that is not there — paying the cost of
    lip sync for none of the benefit.
    """
    from content_machine.config import load_config

    motion = (load_config().get("video") or {}).get("motion") or {}
    return float(motion.get("min_speech_seconds", 0.4))


def prepare_lip_sync(
    project_dir: Path,
    beats: list[MotionBeat],
) -> dict[int, list[VoiceCue]]:
    """scene_id -> one VoiceCue per speaking figure, for every beat with a line.

    Returns an empty mapping when the project has no dialogue or no narration,
    so a project without character speech renders exactly as it would have.
    """
    from content_machine.video_assembler import _find_audio

    project_dir = Path(project_dir)
    spans = dialogue_spans(project_dir)
    if not spans:
        return {}
    try:
        narration = _find_audio(project_dir)
    except (FileNotFoundError, RuntimeError):
        return {}

    floor = min_speech_seconds()
    out: dict[int, list[VoiceCue]] = {}
    skipped_offstage = 0
    skipped_fragment = 0
    for beat in beats:
        here = spans_for_beat(beat, spans)
        if not here:
            continue
        handles = speaking_handles(beat, here)
        if not handles:
            skipped_offstage += 1
            continue
        if sum(s.seconds for s in here if s.speaker in set(handles.values())) < floor:
            skipped_fragment += 1
            continue

        cues: list[VoiceCue] = []
        # One track per speaker, in blocking order so <Audio N> follows the same
        # ordering the pictures do.
        for handle in sorted(handles):
            speaker = handles[handle]
            mine = [s for s in here if s.speaker == speaker]
            track = build_voice_track(
                project_dir, beat, mine, narration,
                voice_track_path(project_dir, beat.scene_id, handle),
            )
            if track is not None:
                spoken = " ".join(s.text for s in mine).strip()
                cues.append(
                    VoiceCue(
                        handle=handle,
                        speaker=speaker,
                        track=track,
                        start=min(s.start for s in mine),
                        ends=max(s.end for s in mine),
                        line=spoken,
                    )
                )
        if cues:
            out[beat.scene_id] = cues

    reporter = current_reporter()
    if out:
        reporter.log(f"  lip sync: {len(out)} beat(s) carry a staged character line.")
    if skipped_fragment:
        reporter.log(
            f"    ({skipped_fragment} beat(s) catch under {floor:.2f}s of a line — "
            "too little to move a mouth, so they keep their foley instead.)"
        )
    if skipped_offstage:
        reporter.log(
            f"    ({skipped_offstage} beat(s) have a line whose speaker is not staged "
            "in the shot — left silent rather than putting them on frame.)"
        )
    return out
