"""A sparse cue is thrown away and re-rolled, not shipped with a warning.

The pad ratio is a free sparsity preview: 35847 is the model's "nothing
happening" code, so a high ratio means the planner scheduled silence and the
cue will arrive short and full of holes. That is exactly why the check sits
between encode and diffusion — encoding is the cheap phase, so a bad roll can
be discarded before anything expensive runs.

It only ever printed a warning. One run's 12 second outro came back 58% pad,
rendered as 0.4 MB of near-silence, and the end card played out over nothing
while the video kept going.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from content_machine import music_client
from content_machine.models import MusicCue, MusicPlan

PLAN = MusicPlan(bpm=80, keyscale="D minor")


def _cues(n: int) -> list[MusicCue]:
    return [
        MusicCue(index=i, start=float(i * 10), end=float(i * 10 + 10),
                 caption="warm strings", seed=1000 + i)
        for i in range(n)
    ]


@pytest.fixture
def bench(monkeypatch, tmp_path):
    """Encode rounds recorded; pad ratios scripted per cue, per attempt."""
    state = {"rounds": [], "ratios": {}}

    def fake_round(client, plan, cues, slug, *, seed_offset=0):
        state["rounds"].append(([c.index for c in cues], seed_offset))

    def fake_measure(client, cue, slug):
        seq = state["ratios"][cue.index]
        ratio = seq[min(len(state["rounds"]) - 1, len(seq) - 1)]
        return tmp_path / f"cond_{cue.index}_r{len(state['rounds'])}.bin", 0, ratio

    monkeypatch.setattr(music_client, "_encode_round", fake_round)
    monkeypatch.setattr(music_client, "_measure", fake_measure)
    monkeypatch.setattr(music_client, "_hand_back", lambda c, p, s: p)
    monkeypatch.setattr(
        music_client, "_cfg", lambda: {"pad_ratio_max": 0.15, "pad_rerolls": 2}
    )
    return state


def test_a_healthy_cue_is_encoded_once(bench):
    bench["ratios"] = {0: [0.11], 1: [0.08]}

    music_client._phase_encode(object(), PLAN, _cues(2), "proj")

    assert len(bench["rounds"]) == 1, "nothing sparse — no reason to re-roll"


def test_a_sparse_cue_is_re_encoded_at_a_new_seed(bench):
    bench["ratios"] = {0: [0.11], 1: [0.58, 0.09]}

    music_client._phase_encode(object(), PLAN, _cues(2), "proj")

    assert len(bench["rounds"]) == 2
    indices, offset = bench["rounds"][1]
    assert indices == [1], "only the sparse cue is re-encoded, not the healthy one"
    assert offset != 0, "the same seed would produce the same silence"


def test_the_better_roll_is_the_one_kept(bench):
    """A re-roll can come back worse; the point is to keep the best, not the
    latest."""
    bench["ratios"] = {0: [0.40, 0.72, 0.55]}

    resolved = music_client._phase_encode(object(), PLAN, _cues(1), "proj")

    assert "_r1" in resolved[0].name, "the first roll was the best of the three"


def test_re_rolling_stops_as_soon_as_a_cue_comes_back_clean(bench):
    bench["ratios"] = {0: [0.58, 0.10, 0.10]}

    music_client._phase_encode(object(), PLAN, _cues(1), "proj")

    assert len(bench["rounds"]) == 2, "one re-roll fixed it; the second is waste"


def test_it_gives_up_after_the_configured_number_of_rolls(bench):
    """Unbounded re-rolling on a caption that genuinely asks for sparseness
    would spin forever on the cheap phase."""
    bench["ratios"] = {0: [0.58, 0.55, 0.60, 0.59]}

    music_client._phase_encode(object(), PLAN, _cues(1), "proj")

    assert len(bench["rounds"]) == 3, "one encode plus two re-rolls"


def test_a_cue_that_stays_sparse_is_still_returned(bench):
    """Bad music beats no music: the run must not fail over this."""
    bench["ratios"] = {0: [0.58, 0.55, 0.60]}

    resolved = music_client._phase_encode(object(), PLAN, _cues(1), "proj")

    assert len(resolved) == 1


def test_every_cue_comes_back_in_plan_order(bench):
    """The sample phase pairs conditionings to cues by position."""
    bench["ratios"] = {0: [0.11], 1: [0.58, 0.09], 2: [0.10]}

    resolved = music_client._phase_encode(object(), PLAN, _cues(3), "proj")

    assert [p.name.split("_")[1] for p in resolved] == ["0", "1", "2"]
