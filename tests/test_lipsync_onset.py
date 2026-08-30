"""The prompt must say when the line actually starts.

Every dialogue cue used to assert "The line begins within the first 0.3 seconds
of the shot". Measured on a finished run, that was false for two of the six
speaking beats: one Farmer line started 1.58s into its clip and another 2.16s.
The model was handed that sentence together with a reference track that was
silent for the whole of that opening, so the instruction and the audio
disagreed about when the mouth should move.
"""

from __future__ import annotations

from pathlib import Path

from content_machine.lipsync import VoiceCue, spans_for_beat, SpeechSpan
from content_machine.prompt_builder import dialogue_onset_clause
from content_machine.models import FigureBlocking, MotionBeat


def _beat(start=0.0, seconds=6.0) -> MotionBeat:
    return MotionBeat(
        scene_id=1,
        start=start,
        seconds=seconds,
        end=start + seconds,
        frames=1,
        blocking=[
            FigureBlocking(
                handle="A", character="The Farmer", position="screen-centre"
            )
        ],
    )


def _render(cue: VoiceCue) -> str:
    """The dialogue sentence the prompt actually builds — the shipping function."""
    return dialogue_onset_clause(float(cue.start or 0.0))


def test_an_immediate_line_still_reads_as_immediate():
    assert "within the first 0.3 seconds" in _render(
        VoiceCue(handle="A", speaker="s", track=Path("/tmp/a"), start=0.0)
    )


def test_a_late_line_is_announced_with_its_real_offset():
    out = _render(VoiceCue(handle="A", speaker="s", track=Path("/tmp/a"), start=1.58))
    assert "1.6 seconds into the shot" in out
    assert "still for the first 1.6" in out
    assert "within the first 0.3 seconds" not in out, (
        "a line starting 1.58s in must not be described as immediate"
    )


def test_slivers_left_by_a_cut_do_not_become_an_onset():
    """One beat opened with 0.06s of speech, then silence, then the real line."""
    spans = [
        SpeechSpan(speaker="The Farmer", text="…ay", start=0.00, end=0.06),
        SpeechSpan(speaker="The Farmer", text="You may be a good bird", start=1.58, end=5.88),
    ]
    out = spans_for_beat(_beat(), spans)
    assert len(out) == 1, "the 0.06s fragment should not survive as a line"
    assert abs(out[0].start - 1.58) < 1e-6


def test_a_real_short_line_is_kept():
    spans = [SpeechSpan(speaker="The Farmer", text="No.", start=0.4, end=0.7)]
    assert len(spans_for_beat(_beat(), spans)) == 1


def test_spans_are_made_relative_to_the_clip():
    spans = [SpeechSpan(speaker="The Farmer", text="hi", start=12.0, end=13.0)]
    out = spans_for_beat(_beat(start=10.0, seconds=5.0), spans)
    assert abs(out[0].start - 2.0) < 1e-6


def test_the_clause_names_when_the_line_is_over():
    """Clip length rounds UP onto the frame grid, so the timeline shows only
    the first ~85% of a speaking clip. A model that paces the line to fill the
    clip it was given is behind the sound for the whole shot, and the part
    trimmed at the cut is the part where it would have caught up."""
    out = dialogue_onset_clause(0.0, 3.2)
    assert "finished speaking by 3.2 seconds" in out
    assert "closed and still from then" in out


def test_a_line_that_runs_to_the_end_says_nothing_extra():
    assert dialogue_onset_clause(0.0, 0.0).endswith("of the shot")


def test_the_end_is_carried_on_the_cue():
    cue = VoiceCue(
        handle="A", speaker="s", track=Path("/tmp/a"), line="hi", start=0.5, ends=2.5
    )
    out = dialogue_onset_clause(cue.start, cue.ends)
    assert "still for the first 0.5" in out
    assert "finished speaking by 2.5" in out
