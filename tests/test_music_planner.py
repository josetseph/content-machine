from __future__ import annotations

import pytest

from content_machine.models import MusicCue, MusicPlan, Scene, SceneManifest
from content_machine.music_client import PAD_CODE, inspect_codes
from content_machine.music_planner import (
    _validate_plan,
    cue_count_for,
    music_generation_seconds,
    plan_cue_segments,
)

_GOOD = (
    "Lo-fi hip-hop instrumental with a continuous laid-back groove. Warm Rhodes "
    "electric piano chords playing throughout, soft brushed drums, round upright "
    "bass. Mellow, warm, dusty texture with an open uncluttered midrange. Bedroom "
    "lo-fi production, tape saturation. Relaxed steady groove, unbroken."
)


def _manifest(seconds: float, scene_len: float = 10.0) -> SceneManifest:
    n = max(1, int(seconds / scene_len))
    return SceneManifest(
        scenes=[
            Scene(
                id=i,
                start=i * scene_len,
                end=min((i + 1) * scene_len, seconds),
                narration=f"beat {i}",
                cue_text=f"beat {i}",
            )
            for i in range(n)
        ]
    )


def _plan(n: int = 2, **cue_overrides) -> MusicPlan:
    def cue(i: int) -> MusicCue:
        base = dict(
            index=i, start=i * 150.0, end=(i + 1) * 150.0,
            caption=_GOOD, mood_reason="The hare mocks the tortoise before the race.",
        )
        base.update(cue_overrides)
        return MusicCue(**base)

    return MusicPlan(
        bpm=80, keyscale="D minor",
        cues=[cue(i) for i in range(n)],
        outro=MusicCue(
            index=n, start=n * 150.0, end=n * 150.0 + 12,
            caption=_GOOD, mood_reason="The moral settles after the finish line.",
        ),
    )


def test_cue_count_scales_with_length():
    assert cue_count_for(120, 100) == 1
    assert cue_count_for(300, 100) == 2
    assert cue_count_for(600, 100) == 4
    assert cue_count_for(1200, 100) == 8
    assert cue_count_for(1800, 100) == 12


def test_cue_count_never_exceeds_available_beats():
    """Can't score more transitions than the story has."""
    assert cue_count_for(1800, 3) == 3


def test_segments_land_on_scene_boundaries():
    manifest = _manifest(600)
    windows = plan_cue_segments(manifest)
    starts = {float(s.start) for s in manifest.scenes}
    assert len(windows) == 4
    for start, _ in windows[1:]:
        assert start in starts, "cue changes must fall on story beats"


def test_segments_cover_the_whole_narration_without_gaps():
    windows = plan_cue_segments(_manifest(600))
    assert windows[0][0] == 0.0
    assert windows[-1][1] == pytest.approx(600.0)
    for (_, prev_end), (next_start, _) in zip(windows, windows[1:]):
        assert prev_end == next_start


def test_short_narration_yields_one_cue():
    assert len(plan_cue_segments(_manifest(45, scene_len=15))) == 1


def test_short_trailing_segment_merges_into_its_neighbour():
    windows = plan_cue_segments(_manifest(310))
    assert all(end - start >= 60.0 for start, end in windows)


def test_validate_rejects_sparsity_words():
    """Measured failure mode: these make the planner schedule literal silence."""
    plan = _plan(caption=_GOOD.replace("Lo-fi hip-hop", "Sparse ambient"))
    with pytest.raises(RuntimeError, match="sparsity words"):
        _validate_plan(plan, 2)


def test_validate_rejects_vocals():
    plan = _plan(caption=_GOOD + " Soft female vocal on top.")
    with pytest.raises(RuntimeError, match="vocals"):
        _validate_plan(plan, 2)


def test_validate_rejects_thin_caption():
    plan = _plan(caption="warm piano")
    with pytest.raises(RuntimeError, match="too thin"):
        _validate_plan(plan, 2)


def test_validate_rejects_bad_keyscale():
    plan = _plan()
    plan.keyscale = "Dm"
    with pytest.raises(RuntimeError, match="keyscale"):
        _validate_plan(plan, 2)


def test_validate_accepts_a_good_plan():
    _validate_plan(_plan(), 2)


def test_generation_seconds_counts_the_outro():
    plan = _plan(2)
    assert music_generation_seconds(plan) == pytest.approx(2 * 150 + 12)


def test_inspect_codes_flags_out_of_range_and_pad_ratio():
    bad, ratio = inspect_codes([1, 2, PAD_CODE, PAD_CODE, -13795, 70000])
    assert bad == 2
    assert ratio == pytest.approx(2 / 6)


def test_inspect_codes_treats_empty_plan_as_fully_sparse():
    assert inspect_codes([]) == (0, 1.0)
