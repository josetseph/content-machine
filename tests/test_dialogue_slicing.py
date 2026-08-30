"""A shot is told the words spoken in it, not the whole line.

spans_for_beat clipped a span's timing to the shot and left its text whole. One
turn ran 18.12-28.36s across three beats, so all three were handed the entire
ten-second line and the model chose which part to perform. Transcribing the
generated audio proved it: clip 7's mouth said "Besides, I had no idea the
cranes were going to steal" while the narration under it said "I belong to the
Stork family". The same line, different halves — which is exactly what "the
mouths are saying something else" looks like.
"""

from __future__ import annotations

from content_machine.lipsync import SpeechSpan, spans_for_beat
from content_machine.models import FigureBlocking, MotionBeat

WORDS = (
    (0.0, 0.5, "I"), (0.5, 1.0, "belong"), (1.0, 1.5, "to"),
    (1.5, 2.0, "the"), (2.0, 2.5, "Stork"), (2.5, 3.0, "family"),
    (3.0, 3.5, "Besides"), (3.5, 4.0, "I"), (4.0, 4.5, "had"),
    (4.5, 5.0, "no"), (5.0, 5.5, "idea"),
)
WHOLE = "I belong to the Stork family. Besides, I had no idea."


def _span() -> SpeechSpan:
    return SpeechSpan(speaker="The Stork", text=WHOLE, start=0.0, end=5.5, words=WORDS)


def _beat(start: float, seconds: float) -> MotionBeat:
    return MotionBeat(
        scene_id=1, start=start, end=start + seconds, seconds=seconds, frames=48,
        blocking=[
            FigureBlocking(handle="A", character="The Stork", position="screen-centre")
        ],
    )


def test_the_first_shot_gets_only_its_own_words():
    """A word is in the shot that holds its midpoint, so 'family' (2.5-3.0)
    belongs to a window reaching 3.0, not to one ending at 2.6."""
    out = spans_for_beat(_beat(0.0, 3.0), [_span()])
    assert out[0].text == "I belong to the Stork family"
    assert "Besides" not in out[0].text, "the next shot's sentence leaked in"


def test_the_second_shot_gets_the_rest():
    out = spans_for_beat(_beat(2.9, 2.6), [_span()])
    assert "Besides" in out[0].text
    assert "belong" not in out[0].text, "the previous shot's sentence leaked in"


def test_the_whole_line_survives_when_it_fits_in_one_shot():
    out = spans_for_beat(_beat(0.0, 6.0), [_span()])
    assert out[0].text.split() == WHOLE.replace(".", "").replace(",", "").split()


def test_a_span_with_no_word_timing_keeps_its_text():
    """No alignment is worse, but no worse than before this existed."""
    span = SpeechSpan(speaker="The Stork", text=WHOLE, start=0.0, end=5.5)
    out = spans_for_beat(_beat(0.0, 2.6), [span])
    assert out[0].text == WHOLE


def test_text_between_never_returns_nothing():
    """An empty line would tell the model to animate silence with a cue."""
    span = _span()
    assert span.text_between(99.0, 100.0) == WHOLE


def test_the_clipped_span_carries_its_own_words_forward():
    out = spans_for_beat(_beat(0.0, 2.6), [_span()])
    assert out[0].words, "a clipped span must keep the words it kept"
    assert all(w in ("I", "belong", "to", "the", "Stork", "family")
               for _, _, w in out[0].words)
