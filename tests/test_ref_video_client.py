"""The MiniMax H3 reference-to-video client.

Two things here have cost real time to discover and are pinned hard:

``ref_images`` is a ``COMFY_AUTOGROW_V3`` input addressed by dotted path. The
nested-dictionary form is accepted and then *silently ignored* — no error, the
reference simply never reaches the model, and you find out an hour later that
the clip ignored its cast.

MiniMax accepts only frame counts where ``n % 17 == 5``, a different grid from
LTX's ``n % 8 == 1``. A plan made for one engine is rejected by the other at
sample time, which on this hardware is an expensive way to learn it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from content_machine import profiles
from content_machine.config import resolve_path
from content_machine.models import FigureBlocking, MotionBeat
from content_machine.prompt_builder import RefShot
from content_machine.ref_video_client import (
    _ENCODE_BRANCH,
    _ENCODE_SHARED,
    _FRAME_MODULUS,
    _FRAME_REMAINDER,
    _RENDER_BRANCH,
    _RENDER_SHARED,
    _encode_batch,
    _ref_resolution,
    _render_batch,
    motion_engine,
    ref_clip_signature,
    ref_frame_count,
)

PLATE_A = Path("/p/characters/plates/the_stork.png")
PLATE_B = Path("/p/characters/plates/the_cranes.png")


@pytest.fixture(autouse=True)
def _restore_active_profile():
    before = profiles._active_name
    yield
    profiles._active_name = before


def _wf(name: str) -> dict:
    return json.loads(Path(resolve_path(f"comfy-ui/mmh3_{name}.json")).read_text())


def _beat(scene_id: int = 3, frames: int = 73, seed: int = 11) -> MotionBeat:
    return MotionBeat(
        scene_id=scene_id,
        start=0.0,
        end=3.04,
        seconds=3.04,
        frames=frames,
        seed=seed,
        subject_motion="A turns his head toward B and blinks once.",
        camera="both figures fully in frame",
        hold="A and B stay in their positions throughout.",
        ambience="soft wind through the field throughout",
        effects="a light rustle of feathers",
        blocking=[
            FigureBlocking(handle="A", character="The Stork",
                           position="screen-left", facing="screen-right"),
            FigureBlocking(handle="B", character="The Cranes",
                           position="screen-right", facing="toward A"),
        ],
    )


def _shots(beat: MotionBeat, plates: list[Path]) -> dict[int, RefShot]:
    return {beat.scene_id: RefShot(prompt="STYLE\nx.\n\nCAST\nA: <Picture 1>", plates=plates)}


# --- the frame grid --------------------------------------------------------


@pytest.mark.parametrize("seconds", [0.1, 1.0, 2.0, 3.04, 3.5, 4.4, 5.0, 30.0])
def test_every_frame_count_is_accepted_by_minimax(seconds: float):
    n = ref_frame_count(seconds, fps=24, min_seconds=2.0, max_seconds=5.0)
    assert n % _FRAME_MODULUS == _FRAME_REMAINDER


def test_the_grid_is_not_ltx_s():
    """73 happens to satisfy both; 49 and 121 are LTX-only and would be rejected."""
    assert 73 % 17 == 5
    for ltx_only in (49, 97, 121):
        assert ltx_only % 17 != 5


def test_length_rounds_up_so_a_beat_never_freezes():
    """Rounding down leaves a gap the assembler covers by freezing a frame;
    rounding up is trimmed invisibly at the cut."""
    n = ref_frame_count(3.0, fps=24, min_seconds=2.0, max_seconds=5.0)
    assert n / 24 >= 3.0


def test_the_ceiling_is_never_exceeded():
    """Above the cap the clip does not fit in memory, so a long beat must clamp
    down to a valid length rather than up past the limit."""
    n = ref_frame_count(30.0, fps=24, min_seconds=2.0, max_seconds=5.0)
    assert n / 24 <= 5.0
    assert n % _FRAME_MODULUS == _FRAME_REMAINDER


def test_short_beats_are_floored_not_dropped():
    n = ref_frame_count(0.2, fps=24, min_seconds=2.0, max_seconds=5.0)
    assert n >= 2.0 * 24 - _FRAME_MODULUS


def test_a_bad_window_is_a_clear_error():
    with pytest.raises(ValueError, match="exceeds"):
        ref_frame_count(3.0, fps=24, min_seconds=5.0, max_seconds=2.0)
    with pytest.raises(ValueError, match="fps"):
        ref_frame_count(3.0, fps=0, min_seconds=2.0, max_seconds=5.0)


# --- resolution ------------------------------------------------------------


def test_every_shipped_profile_has_a_valid_minimax_size():
    for p in profiles.list_profiles():
        w, h = _ref_resolution(p)
        assert w % 32 == 0 and h % 32 == 0


def test_the_landscape_profile_renders_at_the_size_that_was_chosen_by_eye():
    """832x480 read as poor, 1280x704 was a negligible gain over this."""
    profiles.set_active_profile("landscape")
    assert _ref_resolution(profiles.active_profile()) == (1024, 576)


def test_a_size_off_the_32_grid_is_refused():
    """1280x720 is the classic near-miss: valid for LTX-free maths, and 720/32
    is 22.5, so MiniMax rejects it at sample time."""
    class _P:
        name = "bad"
        ref_resolution = "1280x720"

    with pytest.raises(RuntimeError, match="multiple of 32"):
        _ref_resolution(_P())


# --- the encode graph ------------------------------------------------------


def test_every_encode_node_is_either_shared_or_cloned():
    assert set(_wf("text")) == _ENCODE_BRANCH | _ENCODE_SHARED | {"2"}


def test_every_render_node_is_either_shared_or_cloned():
    assert set(_wf("render")) == _RENDER_BRANCH | _RENDER_SHARED


def test_references_are_wired_by_dotted_path_not_a_nested_dict():
    """The nested form is accepted and silently ignored — the reference is
    dropped with no error and the clip renders without its cast."""
    beat = _beat()
    batch = _encode_batch(
        _wf("text"), [beat], _shots(beat, [PLATE_A, PLATE_B]),
        slug="p", subfolder="cm/p/plates", width=1024, height=576,
    )
    inputs = batch["7_0"]["inputs"]
    assert inputs["ref_images.ref_image_0"] == ["2_0_0", 0]
    assert inputs["ref_images.ref_image_1"] == ["2_0_1", 0]
    assert not isinstance(inputs.get("ref_images"), dict)


def test_picture_n_is_wired_to_ref_image_n_minus_one():
    """The off-by-one that binds the action to the wrong character."""
    beat = _beat()
    batch = _encode_batch(
        _wf("text"), [beat], _shots(beat, [PLATE_A, PLATE_B]),
        slug="p", subfolder="cm/p/plates", width=1024, height=576,
    )
    # <Picture 1> is plates[0] is ref_image_0.
    assert batch["2_0_0"]["inputs"]["image"].endswith(PLATE_A.name)
    assert batch["2_0_1"]["inputs"]["image"].endswith(PLATE_B.name)


def test_the_template_reference_never_survives_into_the_batch():
    """The shipped workflow wires ref_image_0 to an un-cloned LoadImage. Left in
    place it either fails to queue or resolves to a placeholder image."""
    beat = _beat()
    batch = _encode_batch(
        _wf("text"), [beat], _shots(beat, []),
        slug="p", subfolder="", width=1024, height=576,
    )
    assert not [k for k in batch["7_0"]["inputs"] if k.startswith("ref_images.")]
    assert "2" not in batch


def test_each_clip_gets_its_own_reference_nodes():
    """Two clips staging different casts must not share a LoadImage."""
    a, b = _beat(scene_id=1), _beat(scene_id=2)
    shots = {1: RefShot("x", [PLATE_A]), 2: RefShot("y", [PLATE_B])}
    batch = _encode_batch(
        _wf("text"), [a, b], shots,
        slug="p", subfolder="cm/p/plates", width=1024, height=576,
    )
    assert batch["7_0"]["inputs"]["ref_images.ref_image_0"] == ["2_0_0", 0]
    assert batch["7_1"]["inputs"]["ref_images.ref_image_0"] == ["2_1_0", 0]
    assert batch["2_0_0"]["inputs"]["image"] != batch["2_1_0"]["inputs"]["image"]


def test_the_encoder_loads_once_for_the_whole_batch():
    """That the loaders stay un-cloned IS the batching."""
    a, b = _beat(scene_id=1), _beat(scene_id=2)
    batch = _encode_batch(
        _wf("text"), [a, b], {1: RefShot("x", []), 2: RefShot("y", [])},
        slug="p", subfolder="", width=1024, height=576,
    )
    assert batch["1"]["class_type"] == "ClipProjLoader"
    assert "1_0" not in batch and "1_1" not in batch


def test_the_clip_size_and_length_reach_the_node():
    beat = _beat(frames=90)
    batch = _encode_batch(
        _wf("text"), [beat], _shots(beat, []),
        slug="p", subfolder="", width=1024, height=576,
    )
    inputs = batch["7_0"]["inputs"]
    assert (inputs["width"], inputs["height"], inputs["length"]) == (1024, 576, 90)


# --- the render graph ------------------------------------------------------


def test_the_render_graph_carries_size_seed_and_conditioning():
    beat = _beat(scene_id=4, frames=73, seed=99)
    batch = _render_batch(
        _wf("render"), [beat], {4: Path("/p/comfy/refcond_0004.conditioning")},
        slug="p", fps=24, width=1024, height=576, steps=4,
        shift_video=12, shift_audio=6,
    )
    assert batch["6_0"]["inputs"]["length"] == 73
    assert (batch["6_0"]["inputs"]["width"], batch["6_0"]["inputs"]["height"]) == (1024, 576)
    assert batch["10_0"]["inputs"]["noise_seed"] == 99
    assert batch["209_0"]["inputs"]["path"].endswith("refcond_0004.conditioning")


def test_the_conditioning_path_is_absolute():
    """ComfyUI runs from its own working directory; a relative path reaches it
    as one it cannot find. This exact bug cost a run."""
    beat = _beat(scene_id=4)
    batch = _render_batch(
        _wf("render"), [beat], {4: Path("projects/current/comfy/x.conditioning")},
        slug="p", fps=24, width=1024, height=576, steps=4,
        shift_video=12, shift_audio=6,
    )
    assert Path(batch["209_0"]["inputs"]["path"]).is_absolute()


def test_steps_and_sigma_shift_are_shared_not_per_clip():
    a, b = _beat(scene_id=1), _beat(scene_id=2)
    batch = _render_batch(
        _wf("render"), [a, b], {1: Path("/a"), 2: Path("/b")},
        slug="p", fps=24, width=1024, height=576, steps=4,
        shift_video=12, shift_audio=6,
    )
    assert batch["9"]["inputs"]["steps"] == 4
    assert batch["3"]["inputs"]["shift_audio"] == 6
    assert "9_0" not in batch and "34_0" not in batch


def test_the_dit_loads_once_for_the_whole_batch():
    a, b = _beat(scene_id=1), _beat(scene_id=2)
    batch = _render_batch(
        _wf("render"), [a, b], {1: Path("/a"), 2: Path("/b")},
        slug="p", fps=24, width=1024, height=576, steps=4,
        shift_video=12, shift_audio=6,
    )
    assert batch["34"]["class_type"] == "UnetLoaderGGUF"
    assert batch["35"]["class_type"] == "LoraLoaderModelOnly"


# --- signature -------------------------------------------------------------


def _sig(**over) -> str:
    base = dict(
        plates=[PLATE_A], width=1024, height=576, prompt="a shot document", steps=4
    )
    base.update(over)
    plates = base.pop("plates")
    return ref_clip_signature(_beat(), plates, **base)


def test_a_regenerated_plate_invalidates_every_clip_that_uses_it():
    """A new plate is a different character; clips referencing it are stale."""
    assert _sig(plates=[PLATE_A]) != _sig(plates=[PLATE_B])


def test_reordered_plates_invalidate_the_clip():
    """Order is the <Picture N> binding, so swapping two plates swaps who does
    what — it must not be treated as the same render."""
    assert _sig(plates=[PLATE_A, PLATE_B]) != _sig(plates=[PLATE_B, PLATE_A])


def test_changing_steps_invalidates_the_clip():
    assert _sig(steps=4) != _sig(steps=20)


def test_changing_the_render_size_invalidates_the_clip():
    assert _sig(width=1024, height=576) != _sig(width=832, height=480)


def test_an_unchanged_clip_keeps_its_signature():
    assert _sig() == _sig()


def test_the_engine_is_part_of_the_signature():
    """Both engines write clip_NNNN.mp4 to the same profile-scoped directory, so
    the signature is the only thing stopping a switch from serving the other
    model's clip."""
    from content_machine.video_client import clip_signature

    beat = _beat()
    ltx = clip_signature(beat, None, width=1024, height=576, prompt="p", source="text")
    assert _sig(prompt="p") != ltx


# --- dispatch --------------------------------------------------------------


def test_the_shipped_default_is_ltx():
    """MiniMax is opt-in: it costs roughly 2.5x per second of output."""
    assert motion_engine() == "ltx"


def test_an_unknown_engine_is_a_clear_error(monkeypatch):
    from content_machine import pipeline

    monkeypatch.setattr(
        "content_machine.ref_video_client.motion_engine", lambda: "wan"
    )
    with pytest.raises(RuntimeError, match="Unknown video.motion.engine"):
        pipeline.render_clips(Path("/nope"))


def test_a_beat_at_the_planner_ceiling_never_renders_short():
    """The round-up rule has to survive the clamp, and this is where it nearly
    did not: the valid lengths either side of five seconds are 4.46 s and
    5.17 s, so a ceiling of 5.0 rounds a five-second beat DOWN and hands the
    assembler half a second to freeze. Ties the two config values together so
    changing either one without the other fails here rather than on screen.
    """
    from content_machine.config import load_config

    cfg = load_config()
    max_hold = float((cfg.get("scene_planner") or {}).get("max_hold_sec", 5.0))
    mm = ((cfg.get("video") or {}).get("motion") or {}).get("minimax") or {}
    n = ref_frame_count(
        max_hold,
        fps=24,
        min_seconds=float(mm.get("min_seconds", 2.0)),
        max_seconds=float(mm.get("max_seconds", 5.0)),
    )
    assert n / 24 >= max_hold


def test_the_ltx_ceiling_is_untouched_by_the_minimax_one():
    """Two engines, two grids, two limits. LTX's five seconds is a real memory
    ceiling (the MPS single-allocation cap on its second pass) and must not
    drift because MiniMax needed a different number."""
    from content_machine.config import load_config

    motion = (load_config().get("video") or {}).get("motion") or {}
    assert float(motion["max_seconds"]) == 5.0
    assert float(motion["minimax"]["max_seconds"]) > 5.0


def test_the_planner_uses_the_minimax_grid_when_the_engine_is_minimax(monkeypatch):
    """The plan carries frame counts, so planning under the wrong engine bakes in
    lengths the renderer will reject."""
    from content_machine.motion_planner import clip_frames_for

    monkeypatch.setattr("content_machine.ref_video_client.motion_engine", lambda: "minimax")
    frames, seconds = clip_frames_for(3.0)
    assert frames % _FRAME_MODULUS == _FRAME_REMAINDER
    assert seconds == pytest.approx(frames / 24)


def test_the_planner_still_uses_the_ltx_grid_by_default():
    from content_machine.motion_planner import clip_frames_for

    frames, seconds = clip_frames_for(3.0)
    assert (frames - 1) % 8 == 0
    assert seconds == pytest.approx((frames - 1) / 24)
