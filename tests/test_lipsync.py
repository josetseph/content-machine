"""Lip sync driven by the narration we actually recorded.

The point of feeding ``ref_audios`` is that the mouth matches the voice in the
finished video rather than one MiniMax invents. Two rules carry most of the
risk: only character dialogue drives a mouth (a character mouthing the
narrator's sentences is worse than a still mouth), and the track handed to the
model is clip-length with everything but the line muted, so the mouth starts
when the line does instead of on frame one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from content_machine import paths
from content_machine.lipsync import (
    SpeechSpan,
    VoiceCue,
    dialogue_spans,
    spans_for_beat,
    speaking_handles,
)
from content_machine.models import FigureBlocking, MotionBeat

SCRIPT = {
    "turns": [
        {"speaker": "Narrator", "text": "A Stork stood in the field at dusk."},
        {"speaker": "The Stork", "text": '"Please spare me,"'},
        {"speaker": "Narrator", "text": " he pleaded softly. "},
        {"speaker": "The Farmer", "text": '"You were caught with thieves."'},
    ]
}


def _words() -> list[dict]:
    """One aligned word per token, half a second each, in script order."""
    text = " ".join(t["text"] for t in SCRIPT["turns"])
    import re

    toks = re.findall(r"[a-z0-9']+", text.lower())
    return [
        {"index": i, "word": w, "start": i * 0.5, "end": i * 0.5 + 0.5, "sentence_id": 0}
        for i, w in enumerate(toks)
    ]


def _narration(project: Path, seconds: float = 60.0) -> Path:
    """A real silent track — ffmpeg refuses an empty file, and so should we."""
    import subprocess

    from content_machine.audio_utils import find_ffmpeg

    dest = paths.narration(project)
    subprocess.run(
        [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "lavfi",
         "-i", f"anullsrc=r=24000:cl=mono", "-t", f"{seconds}", str(dest)],
        check=True,
    )
    return dest


def _project(tmp_path: Path) -> Path:
    paths.ensure_project(tmp_path)
    paths.ensure_project(tmp_path)
    (paths.dialogue(tmp_path)).write_text(json.dumps(SCRIPT))
    (paths.aligned(tmp_path)).write_text(
        json.dumps({"words": _words(), "sentences": [], "total_duration": 60.0})
    )
    return tmp_path


def _beat(start: float, seconds: float, cast=(("A", "The Stork"),)) -> MotionBeat:
    return MotionBeat(
        scene_id=1,
        start=start,
        end=start + seconds,
        seconds=seconds,
        frames=73,
        subject_motion="A turns his head and speaks.",
        camera="mid shot",
        hold="A stays in position.",
        ambience="wind",
        effects="feathers",
        blocking=[
            FigureBlocking(handle=h, character=c, position="screen-left", facing="right")
            for h, c in cast
        ],
    )


# --- finding the lines -----------------------------------------------------


def test_only_character_turns_become_spans(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """The narrator is not in frame. A character mouthing a narrator's sentence
    is a worse artifact than a character that never opens its mouth."""
    spans = dialogue_spans(_project(tmp_path))
    assert {s.speaker for s in spans} == {"The Stork", "The Farmer"}


def test_a_line_lands_where_the_transcript_puts_it(tmp_path: Path):
    paths.ensure_project(tmp_path)
    spans = dialogue_spans(_project(tmp_path))
    stork = next(s for s in spans if s.speaker == "The Stork")
    # "A Stork stood in the field at dusk" is 8 tokens at 0.5 s each.
    assert stork.start == pytest.approx(4.0, abs=0.01)
    assert stork.end > stork.start


def test_the_lines_stay_in_script_order(tmp_path: Path):
    paths.ensure_project(tmp_path)
    spans = dialogue_spans(_project(tmp_path))
    assert [s.speaker for s in spans] == ["The Stork", "The Farmer"]
    assert spans[0].end <= spans[1].start


def test_a_project_with_no_dialogue_yields_nothing(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """Every project without character speech must render exactly as before."""
    (paths.dialogue(tmp_path)).write_text(
        json.dumps({"turns": [{"speaker": "Narrator", "text": "All narration here."}]})
    )
    (paths.aligned(tmp_path)).write_text(json.dumps({"words": _words()}))
    assert dialogue_spans(tmp_path) == []


def test_missing_files_are_not_an_error(tmp_path: Path):
    paths.ensure_project(tmp_path)
    assert dialogue_spans(tmp_path) == []


def test_a_corrupt_script_does_not_crash_a_render(tmp_path: Path):
    paths.ensure_project(tmp_path)
    (paths.dialogue(tmp_path)).write_text("{ not json")
    (paths.aligned(tmp_path)).write_text(json.dumps({"words": _words()}))
    assert dialogue_spans(tmp_path) == []


def test_turns_are_aligned_not_assumed_to_match_token_for_token(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """Punctuation restoration and Whisper both move boundaries, so a fixed
    offset would drift further into the video the longer it ran."""
    words = _words()
    words.insert(3, {"index": 3, "word": "um", "start": 1.5, "end": 1.6})
    for i, w in enumerate(words):
        w["index"] = i
    (paths.dialogue(tmp_path)).write_text(json.dumps(SCRIPT))
    (paths.aligned(tmp_path)).write_text(json.dumps({"words": words}))
    spans = dialogue_spans(tmp_path)
    assert {s.speaker for s in spans} == {"The Stork", "The Farmer"}


# --- placing them on a clip ------------------------------------------------


def test_a_span_is_made_relative_to_its_clip():
    """One clip-length track: a line two seconds into the beat has to start two
    seconds into the audio or the mouth moves at the wrong time."""
    span = SpeechSpan("The Stork", "x", start=10.0, end=11.0)
    got = spans_for_beat(_beat(8.0, 4.0), [span])
    assert got[0].start == pytest.approx(2.0)
    assert got[0].end == pytest.approx(3.0)


def test_a_span_is_clipped_to_the_beat():
    span = SpeechSpan("The Stork", "x", start=2.0, end=20.0)
    got = spans_for_beat(_beat(0.0, 3.0), [span])
    assert got[0].start == pytest.approx(2.0)
    assert got[0].end == pytest.approx(3.0)


def test_a_span_outside_the_beat_is_dropped():
    span = SpeechSpan("The Stork", "x", start=30.0, end=31.0)
    assert spans_for_beat(_beat(0.0, 3.0), [span]) == []


def test_a_barely_touching_span_is_dropped():
    """A few milliseconds of a line is a click, not a mouth movement."""
    span = SpeechSpan("The Stork", "x", start=2.99, end=9.0)
    assert spans_for_beat(_beat(0.0, 3.0), [span]) == []


# --- who speaks ------------------------------------------------------------


def test_the_speaker_is_bound_to_the_handle_staged_in_the_shot():
    span = SpeechSpan("The Stork", "x", start=0.0, end=1.0)
    assert speaking_handles(_beat(0.0, 3.0), [span]) == {"A": "The Stork"}


def test_a_line_from_someone_not_in_the_shot_is_dropped():
    """Telling the model that someone off-frame is talking invites it to put
    them on frame."""
    span = SpeechSpan("The Farmer", "x", start=0.0, end=1.0)
    assert speaking_handles(_beat(0.0, 3.0), [span]) == {}


def test_two_speakers_in_one_shot_both_bind():
    beat = _beat(0.0, 3.0, cast=(("A", "The Stork"), ("B", "The Farmer")))
    spans = [
        SpeechSpan("The Stork", "x", 0.0, 1.0),
        SpeechSpan("The Farmer", "y", 1.2, 2.0),
    ]
    assert speaking_handles(beat, spans) == {"A": "The Stork", "B": "The Farmer"}


# --- the prompt ------------------------------------------------------------


def _doc(voice):
    from content_machine.prompt_builder import build_ref_prompt

    style = {"medium": "2D hand-drawn cel animation", "style_prompt": "anime"}
    return build_ref_prompt(
        _beat(0.0, 3.0),
        style=style,
        characters={"The Stork": "A tall white bird."},
        plates={"The Stork": Path("/p/the_stork.png")},
        voice=voice,
    )


def test_a_speaking_shot_names_the_audio_and_the_handle():
    shot = _doc([VoiceCue("A", "The Stork", Path("/p/voice_0001_a.wav"), "Please spare me.")])
    assert "A (S1) speaks with natural lip movement" in shot.prompt
    assert "<Audio 1>" in shot.prompt
    assert "<d>[English] Please spare me.</d>" in shot.prompt
    assert shot.audios == [Path("/p/voice_0001_a.wav")]


def test_two_speakers_get_one_audio_each():
    """One shared reference gives the model no way to tell who is talking, and
    it syncs both mouths to all of it."""
    shot = _doc([
        VoiceCue("A", "The Stork", Path("/p/v_a.wav"), "Please spare me."),
        VoiceCue("B", "The Farmer", Path("/p/v_b.wav"), "You were caught."),
    ])
    assert "A (S1) speaks with natural lip movement" in shot.prompt
    assert "B (S2) speaks with natural lip movement" in shot.prompt
    assert "<Audio 1>" in shot.prompt and "<Audio 2>" in shot.prompt
    assert shot.audios == [Path("/p/v_a.wav"), Path("/p/v_b.wav")]


def test_each_speaker_gets_their_own_track_on_a_real_beat(tmp_path: Path):
    paths.ensure_project(tmp_path)
    from content_machine.lipsync import prepare_lip_sync

    project = _project(tmp_path)
    _narration(project)
    beat = _beat(4.0, 12.0, cast=(("A", "The Stork"), ("B", "The Farmer")))
    cues = prepare_lip_sync(project, [beat]).get(1, [])
    assert [c.handle for c in cues] == ["A", "B"]
    assert len({c.track for c in cues}) == 2


def test_a_speaking_shot_still_forbids_every_other_voice():
    """The permissive half has to be as tight as the forbidding half: told only
    that someone speaks, the model adds its own voices around them."""
    prompt = _doc([VoiceCue("A", "The Stork", Path("/p/v.wav"), "Hello.")]).prompt
    assert "listens in silence with still lips" in prompt


def test_a_silent_shot_keeps_the_blanket_speech_ban():
    shot = _doc(None)
    assert shot.audios == []
    assert "no speech" in shot.prompt.lower()
    assert "<Audio 1>" not in shot.prompt


# --- wiring ----------------------------------------------------------------


def test_audio_1_is_wired_to_ref_audio_0():
    """Same off-by-one as the pictures, and the same silent failure if wrong."""
    import json as _json

    from content_machine.config import resolve_path
    from content_machine.video_client import _encode_batch
    from content_machine.prompt_builder import RefShot

    wf = _json.loads(Path(resolve_path("comfy-ui/mmh3_text.json")).read_text())
    beat = _beat(0.0, 3.0)
    shot = RefShot("prompt with <Audio 1>", [Path("/p/a.png")], [Path("/p/v.wav")])
    batch = _encode_batch(
        wf, [beat], {1: shot}, slug="p", subfolder="cm/p/plates",
        voice_dir="cm/p/voice", width=1024, height=576,
    )
    assert batch["7_0"]["inputs"]["ref_audios.ref_audio_0"] == ["audio_0_0", 0]
    assert batch["audio_0_0"]["inputs"]["audio"] == "cm/p/voice/v.wav"
    assert batch["audio_0_0"]["class_type"] == "LoadAudio"


def test_a_silent_clip_wires_no_audio_reference():
    import json as _json

    from content_machine.config import resolve_path
    from content_machine.video_client import _encode_batch
    from content_machine.prompt_builder import RefShot

    wf = _json.loads(Path(resolve_path("comfy-ui/mmh3_text.json")).read_text())
    batch = _encode_batch(
        wf, [_beat(0.0, 3.0)], {1: RefShot("p", [Path("/p/a.png")], [])},
        slug="p", subfolder="cm/p/plates", voice_dir="", width=1024, height=576,
    )
    assert not [k for k in batch["7_0"]["inputs"] if k.startswith("ref_audios.")]


def test_recutting_the_narration_invalidates_the_clip(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """The mouth was matched to a specific performance. A different one is a
    different clip, however similar it sounds."""
    from content_machine.video_client import ref_clip_signature

    a = tmp_path / "a.wav"
    a.write_bytes(b"x" * 100)
    b = tmp_path / "b.wav"
    b.write_bytes(b"x" * 200)
    kw = dict(width=1024, height=576, prompt="p", steps=4)
    beat = _beat(0.0, 3.0)
    assert ref_clip_signature(beat, [], voices=[a], **kw) != ref_clip_signature(
        beat, [], voices=[b], **kw
    )
    assert ref_clip_signature(beat, [], voices=None, **kw) != ref_clip_signature(
        beat, [], voices=[a], **kw
    )
    # Two speakers swapped is a different shot: the mouths were bound by order.
    assert ref_clip_signature(beat, [], voices=[a, b], **kw) != ref_clip_signature(
        beat, [], voices=[b, a], **kw
    )


def test_a_beat_catching_only_a_fragment_of_a_line_is_left_alone(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """All of the cost of lip sync, none of the benefit: the mouth barely moves
    and the clip loses its foley to avoid an echo that is not there."""
    from content_machine.lipsync import min_speech_seconds, prepare_lip_sync

    floor = min_speech_seconds()
    project = _project(tmp_path)
    _narration(project)
    fragment = _beat(3.5, 0.6)  # overlaps the first line by well under the floor
    assert sum(s.seconds for s in spans_for_beat(fragment, dialogue_spans(project))) < floor
    assert prepare_lip_sync(project, [fragment]) == {}


def test_the_fragment_floor_is_configured_not_hardcoded():
    from content_machine.config import load_config
    from content_machine.lipsync import min_speech_seconds

    motion = (load_config().get("video") or {}).get("motion") or {}
    assert motion["min_speech_seconds"] == min_speech_seconds()


def test_an_unusable_narration_costs_a_mouth_not_the_run(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """Lip sync is an enhancement. A track that will not cut must not take a
    twenty-hour render down with it."""
    from content_machine.lipsync import build_voice_track

    project = _project(tmp_path)
    broken = paths.narration(project)
    broken.write_bytes(b"not audio")
    got = build_voice_track(
        project, _beat(0.0, 3.0),
        [SpeechSpan("The Stork", "x", 0.0, 1.0)],
        broken, tmp_path / "out.wav",
    )
    assert got is None
    assert not (tmp_path / "out.wav").exists()


# --- exact offsets ---------------------------------------------------------


def _manifest(project: Path, turns: list[dict]) -> None:
    (paths.turns(project)).write_text(json.dumps({"sample_rate": 24000, "turns": turns}))


def test_recorded_offsets_are_preferred_over_the_alignment(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """The manifest is exact — computed from the sample counts that built the
    file. The alignment is an estimate, and word boundaries drift by tens of
    milliseconds, which is visible on a mouth."""
    project = _project(tmp_path)
    _narration(project)
    _manifest(project, [
        {"speaker": "Narrator", "text": "n", "start": 0.0, "end": 1.0},
        {"speaker": "The Stork", "text": "line", "start": 1.0, "end": 2.5},
    ])
    spans = dialogue_spans(project)
    assert [(s.speaker, s.start, s.end) for s in spans] == [("The Stork", 1.0, 2.5)]


def test_the_alignment_still_carries_a_project_with_no_manifest(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """Narration made before the manifest existed must still lip sync."""
    project = _project(tmp_path)
    _narration(project)
    assert {s.speaker for s in dialogue_spans(project)} == {"The Stork", "The Farmer"}


def test_an_empty_manifest_falls_back_rather_than_losing_every_line(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project = _project(tmp_path)
    _narration(project)
    _manifest(project, [])
    assert {s.speaker for s in dialogue_spans(project)} == {"The Stork", "The Farmer"}


def test_the_manifest_records_exact_turn_boundaries():
    """Sample counts in, seconds out — no transcription anywhere in the path."""
    import numpy as np

    from content_machine.voice_client import _write_turn_manifest

    sr = 24000
    prepared = [
        {"speaker": "Narrator", "text": "n", "chunks": ["a"]},
        {"speaker": "The Stork", "text": "s", "chunks": ["b", "c"]},
    ]
    wavs = [np.zeros(sr), np.zeros(sr // 2), np.zeros(sr // 2)]
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = _write_turn_manifest(prepared, wavs, sr, paths.narration(d))
        data = json.loads(Path(path).read_text())
    stork = data["turns"][1]
    # 1.0 s of narration + one 120 ms gap.
    assert stork["start"] == pytest.approx(1.12, abs=0.001)
    # then 0.5 + gap + 0.5.
    assert stork["end"] == pytest.approx(2.24, abs=0.001)


def _two_speaker_shot():
    """A shot where B speaks first and A answers."""
    from types import SimpleNamespace

    from content_machine.models import FigureBlocking, MotionBeat
    from content_machine.prompt_builder import build_ref_prompt

    beat = MotionBeat(
        scene_id=2, start=0.0, end=8.0, seconds=8.0, frames=192,
        subject_motion="A turns his head toward B and answers him flatly.",
        camera="slow pan right", shot="wide two-shot, eye level",
        hold="both keep their footing.", lighting="midday sun",
        ambience="wind", effects="cloth",
        blocking=[
            FigureBlocking(handle="A", character="The Greedy Traveler",
                           position="screen-left", facing="screen-right"),
            FigureBlocking(handle="B", character="The Principled Traveler",
                           position="screen-right", facing="screen-left"),
        ],
    )
    voice = [
        SimpleNamespace(handle="A", track="/t/a.wav", line="I am going to keep it",
                        start=3.4, ends=6.8),
        SimpleNamespace(handle="B", track="/t/b.wav", line="share alike the fortunes",
                        start=0.3, ends=3.1),
    ]
    return build_ref_prompt(
        beat, style={"medium": "2D cel", "style_prompt": "flat"},
        characters={"The Greedy Traveler": "stout", "The Principled Traveler": "tall"},
        plates={}, voice=voice,
    )


def test_two_lines_are_not_each_called_the_only_line():
    """The clause was emitted per cue, so a two-speaker shot asserted it of
    both — then added that everyone else listens in silence. The model was
    told B was silent while B was handed a line, and the wrong mouth moved."""
    prompt = _two_speaker_shot().prompt

    assert prompt.count("It is the only thing said in this shot") == 0
    assert "Each figure's lips move only for their own line" in prompt


def test_speakers_are_listed_in_the_order_they_speak():
    """One shot listed A before B while B spoke 3.1s earlier."""
    shot = _two_speaker_shot()

    assert shot.prompt.index("B (S2) speaks") < shot.prompt.index("A (S1) speaks")
    assert shot.audios[0].name == "b.wav", "audio numbering follows the same order"


def test_a_single_speaker_still_gets_the_stronger_wording():
    from types import SimpleNamespace

    from content_machine.models import FigureBlocking, MotionBeat
    from content_machine.prompt_builder import build_ref_prompt

    beat = MotionBeat(
        scene_id=1, start=0.0, end=5.0, seconds=5.0, frames=120,
        subject_motion="A lifts the purse and grins at it.",
        camera="locked-off static", shot="medium, eye level",
        hold="the purse keeps its shape.", lighting="sun",
        ambience="wind", effects="cloth",
        blocking=[FigureBlocking(handle="A", character="The Greedy Traveler",
                                 position="screen-centre", facing="camera")],
    )
    voice = [SimpleNamespace(handle="A", track="/t/a.wav", line="how lucky I am",
                             start=0.2, ends=3.0)]
    prompt = build_ref_prompt(
        beat, style={"medium": "2D cel", "style_prompt": "flat"},
        characters={"The Greedy Traveler": "stout"}, plates={}, voice=voice,
    ).prompt

    assert "It is the only thing said in this shot" in prompt


def test_every_timing_statement_names_whose_mouth_it_governs():
    """"The lips stay closed for the first 3.5 seconds" reads fine in a
    one-speaker shot and is ambiguous in a two-speaker one: the model gets A's
    timing then B's, both about "the lips". A mouth moved before its audio."""
    prompt = _two_speaker_shot().prompt
    block = prompt.split("DIALOGUE\n", 1)[1].split("\n\n", 1)[0]

    assert "The lips" not in block, "an unowned mouth in a two-speaker shot"
    assert "A's lips" in block or "A begins the line" in block
    assert "B's lips" in block


def test_the_onset_clause_owns_both_ends_of_the_line():
    from content_machine.prompt_builder import dialogue_onset_clause

    c = dialogue_onset_clause(3.5, 7.2, who="B")

    assert c.startswith("B's lips stay closed")
    assert "then B begins the line 3.5 seconds" in c
    assert "B's lips are closed and still from then" in c


def test_an_unowned_clause_still_reads_for_a_single_speaker():
    from content_machine.prompt_builder import dialogue_onset_clause

    assert dialogue_onset_clause(3.5, 7.2).startswith("The lips stay closed")


def test_the_track_is_padded_to_the_clip_it_was_cut_for():
    """Clip length rounds up onto the frame grid, so on the final beat the
    narration runs out first — one track came back 0.59s short."""
    import inspect

    from content_machine import lipsync

    src = inspect.getsource(lipsync)
    filt = src.index("aresample=48000,apad")          # the filter, not the comment

    assert '"-t", f"{seconds:.3f}"' in src[filt:filt + 200], (
        "apad pads forever; it needs an output -t to trim back to"
    )
