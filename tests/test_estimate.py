"""The estimate must come in high, and be reachable before anything is planned.

The old numbers were wrong in both directions. Speech was assumed at 150 wpm
when Qwen3-TTS reads nearer 190, so a 176-word script was quoted 70.4s and
came out 55.8s. The render was assumed at 8.71 s/frame, extrapolated from a
published 5090 benchmark, when this pipeline measures 7.03 twice. And nothing
estimated cost at all, or anything outside the clip render — provisioning
alone has cost 18 minutes of billed time.
"""

from __future__ import annotations

import pytest

from content_machine.estimate import SECONDS_PER_FRAME, estimate_run


def test_it_overestimates_the_run_we_actually_measured():
    """v5: 176 words -> 55.8s video, 1322 frames, ~3h of GPU, about $6."""
    e = estimate_run(176)

    assert e.video_seconds >= 55.8, "video length must not come in short"
    assert e.frames >= 1322, "frame count must not come in short"
    assert e.gpu_minutes >= 158, "GPU time must not come in short"
    assert e.usd >= 6.0, "cost must not come in short"
    assert e.total_minutes >= 201.2, "wall clock must not come in short"


def test_it_does_not_overestimate_absurdly():
    """An estimate nobody believes is one nobody uses. Stacking a margin on
    worst-case constants put this run at 1.7x real, which is that."""
    e = estimate_run(176)

    assert e.total_minutes < 201.2 * 1.5, "should land near 1.3x, not 1.7x"
    assert e.usd < 12.0


def test_cost_tracks_gpu_time_only():
    """Local planning bills nothing — no pod is up for it."""
    e = estimate_run(1000)

    assert e.usd == pytest.approx(e.gpu_minutes / 60.0 * 2.09, rel=0.01)
    assert e.local_minutes > 0
    assert e.total_minutes > e.gpu_minutes


def test_a_long_story_scales_and_is_reported_in_hours():
    short, long = estimate_run(200), estimate_run(4000)

    assert long.frames > short.frames * 15
    assert long.usd > short.usd * 10
    assert "h" in "\n".join(long.lines())


def test_the_render_rate_is_the_measured_one():
    assert SECONDS_PER_FRAME == pytest.approx(7.17)

    from content_machine import motion_planner

    import ast
    import inspect

    # The comment may name 8.71 to explain what changed; the code must not use it.
    tree = ast.parse(inspect.getsource(motion_planner.motion_render_estimate).strip())
    literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                and isinstance(n.value, (int, float))}

    assert 8.71 not in literals, "the extrapolated 5090 rate ran 24% high"
    assert "SECONDS_PER_FRAME" in inspect.getsource(motion_planner.motion_render_estimate)


def test_an_empty_script_estimates_nothing():
    e = estimate_run(0)

    assert e.usd == 0.0 and e.frames == 0 and e.total_minutes == 0.0


def test_the_clip_estimate_says_what_it_leaves_out():
    """It covers the render only; quoting it as the run's cost is how a 3h job
    reads as 2h33m."""
    import inspect

    from content_machine import motion_planner

    src = inspect.getsource(motion_planner.motion_render_estimate)
    assert "excludes provisioning" in src
