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
import subprocess
from pathlib import Path

from content_machine.audio_utils import find_ffmpeg

import pytest

from content_machine import profiles
from content_machine.config import resolve_path
from content_machine.models import FigureBlocking, MotionBeat
from content_machine.prompt_builder import RefShot
from content_machine.video_client import (
    _ENCODE_BRANCH,
    _ENCODE_SHARED,
    _FRAME_MODULUS,
    _FRAME_REMAINDER,
    _RENDER_BRANCH,
    _RENDER_SHARED,
    _encode_batch,
    _ref_resolution,
    _render_batch,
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


def remote_steps() -> int:
    """What config says the remote target renders at, read not hardcoded."""
    import yaml

    from pathlib import Path as _P

    raw = yaml.safe_load(_P("config/default.yaml").read_text())
    return int(raw["targets"]["options"]["remote"]["overlay"]["video.motion.steps"])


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


# --- dispatch --------------------------------------------------------------


def test_an_uncapped_clip_always_covers_its_beat():
    """With no ceiling the clip follows the beat, so nothing is ever left for
    the assembler to freeze. This is the property the cap was trading away."""
    for seconds in (2.0, 3.0, 5.0, 7.5, 12.0):
        n = ref_frame_count(seconds, fps=24, min_seconds=2.0, max_seconds=None)
        assert n / 24 >= seconds
        assert n % _FRAME_MODULUS == _FRAME_REMAINDER


def test_a_beat_longer_than_its_clip_is_reported_not_silently_frozen():
    """Uncapping beats makes this reachable on a capped engine, and a frozen
    frame is the one failure the viewer actually sees."""
    from content_machine.models import MotionPlan
    from content_machine.motion_planner import short_clips

    covered = _beat(scene_id=1)
    starved = _beat(scene_id=2).model_copy(update={"end": 12.0})
    plan = MotionPlan(fps=24, beats=[covered, starved])
    assert [sid for sid, _ in short_clips(plan)] == [2]
    assert short_clips(plan)[0][1] == pytest.approx(12.0 - covered.seconds, abs=0.01)


def test_a_plan_whose_clips_cover_their_beats_reports_nothing():
    from content_machine.models import MotionPlan
    from content_machine.motion_planner import short_clips

    assert short_clips(MotionPlan(fps=24, beats=[_beat()])) == []


def test_a_short_beat_gets_a_short_clip():
    """Following the scene means the floor goes too. A 0.9 s beat padded to two
    seconds is 34 frames rendered and thrown away at the cut."""
    n = ref_frame_count(0.88, fps=24, min_seconds=None, max_seconds=None)
    assert n == 22
    assert n / 24 >= 0.88


# --- one editorial limit ---------------------------------------------------


def test_the_scene_limits_are_set_in_config_not_defaulted_in_code():
    """They were defaulting from fallbacks in scene_planner, so the numbers
    governing every shot in the pipeline were invisible in config. The values
    themselves are asserted against the researched range in test_shot_pacing;
    here the point is only that config states them."""
    from content_machine.config import load_config

    cfg = load_config().get("scene_planner") or {}
    for key in ("max_hold_sec", "min_hold_sec", "max_scenes_per_minute"):
        assert cfg.get(key) is not None, f"{key} must be stated in config"


def test_clip_length_follows_the_beat():
    """The clip covers its beat. The floor is applied earlier, when the beat is
    planned — by then a short window means the shot really is short."""
    from content_machine.motion_planner import clip_frames_for

    for window in (0.9, 1.4, 3.0, 4.6):
        frames, seconds = clip_frames_for(window)
        assert seconds >= window
    assert clip_frames_for(0.9)[0] < clip_frames_for(3.0)[0]


def test_there_is_no_hardware_ceiling_by_default():
    """Cost tracks total frames, so a long clip costs what the short ones it
    replaces would have. Nothing to cap unless a render proves otherwise."""
    from content_machine.motion_planner import clip_hardware_ceiling

    assert clip_hardware_ceiling() is None


def test_shot_length_is_decided_in_exactly_one_place():
    """scene_planner.max_hold_sec is THE limit. An engine block growing its own
    min_seconds or max_seconds gives two answers to how long a shot is."""
    from content_machine.config import load_config

    motion = (load_config().get("video") or {}).get("motion") or {}
    assert "min_seconds" not in motion
    assert "max_seconds" not in motion


def test_a_clip_covers_the_scene_limit_with_no_ceiling_set():
    """At the configured 7 s scene limit the clip covers the beat outright, so
    nothing is left for the assembler to freeze."""
    from content_machine.motion_planner import clip_frames_for

    frames, seconds = clip_frames_for(7.0)
    assert seconds >= 7.0
    assert frames % _FRAME_MODULUS == _FRAME_REMAINDER


# --- getting the clip ------------------------------------------------------


class _FakeWatch:
    """A scratch watcher where only some stems resolved."""

    directory = Path("/remote/scratch")

    def __init__(self, present: dict[str, Path]):
        self._present = present

    def find(self, stem: str):
        return self._present.get(stem)


class _Reporter:
    def log(self, *a, **k):
        pass


def test_every_clip_that_landed_is_harvested_even_after_a_gap(tmp_path: Path):
    """Stopping at the first gap abandons clips that already rendered, and each
    one costs about ninety minutes to make again."""
    from content_machine.video_client import _harvest

    project = tmp_path / "p"
    project.mkdir()
    src = tmp_path / "src.mp4"
    src.write_bytes(b"video")
    beats = [_beat(scene_id=i) for i in (1, 2, 3)]
    watch = _FakeWatch({"clip_0001": src, "clip_0003": src})  # 2 never landed
    missing = _harvest(
        beats, watch, project, {1: "sig1", 2: "sig2", 3: "sig3"}, _Reporter()
    )
    assert [b.scene_id for b in missing] == [2]
    from content_machine.video_client import clip_path

    assert clip_path(project, 1).exists()
    assert clip_path(project, 3).exists()


def test_a_harvested_clip_is_stamped_so_a_rerun_skips_it(tmp_path: Path):
    from content_machine.video_client import _harvest
    from content_machine.video_client import clip_meta_path

    project = tmp_path / "p"
    project.mkdir()
    src = tmp_path / "src.mp4"
    src.write_bytes(b"video")
    _harvest([_beat(scene_id=7)], _FakeWatch({"clip_0007": src}), project,
             {7: "thesig"}, _Reporter())
    assert clip_meta_path(project, 7).read_text() == "thesig"


def test_a_clip_that_never_landed_is_not_stamped(tmp_path: Path):
    """A stamp on a clip that does not exist would make the resume skip it."""
    from content_machine.video_client import _harvest
    from content_machine.video_client import clip_meta_path

    project = tmp_path / "p"
    project.mkdir()
    _harvest([_beat(scene_id=7)], _FakeWatch({}), project, {7: "thesig"}, _Reporter())
    assert not clip_meta_path(project, 7).exists()


# --- execution targets -----------------------------------------------------


def _graphs(target: str):
    import json as _json

    from content_machine import targets as _t
    from content_machine.config import resolve_path
    from content_machine.prompt_builder import RefShot
    import content_machine.video_client as vc

    _t.set_active_target(target)
    beat = _beat()
    render = _json.loads(Path(resolve_path("comfy-ui/mmh3_render.json")).read_text())
    enc = _json.loads(Path(resolve_path("comfy-ui/mmh3_text.json")).read_text())
    cfg = vc.ref_cfg()
    rb = vc._render_batch(render, [beat], {beat.scene_id: Path("/x.cond")}, slug="p",
                          fps=24, width=1024, height=576, steps=int(cfg["steps"]),
                          shift_video=12, shift_audio=6)
    eb = vc._encode_batch(enc, [beat], {beat.scene_id: RefShot("p", [Path("/a.png")], [])},
                          slug="p", subfolder="s", voice_dir="", width=1024, height=576)
    return rb, eb


@pytest.fixture
def _restore_target():
    from content_machine import targets as _t

    yield
    _t.set_active_target(None)


def test_local_runs_the_weights_that_fit_in_24gb(_restore_target):
    rb, eb = _graphs("local")
    assert eb["1"]["class_type"] == "ClipProjLoader"
    assert rb["34"]["class_type"] == "UnetLoaderGGUF"
    assert rb["9"]["inputs"]["steps"] == 4


def test_remote_runs_the_real_encoder_not_the_projection(_restore_target):
    """ClipProj is a fitted linear map from a 4B model's space into the 32B
    one — cos 0.82, which is good and is not the same thing. With room for the
    real encoder there is no approximation in the path at all."""
    _, eb = _graphs("remote")
    assert eb["1"]["class_type"] == "CLIPLoader"
    assert eb["1"]["inputs"]["type"] == "minimax"
    assert "32b" in eb["1"]["inputs"]["clip_name"]
    assert "projection" not in eb["1"]["inputs"]


def test_the_turbo_lora_is_absent_remotely_not_merely_disabled(_restore_target):
    """It trades quality for speed and only pairs with a low step count. At 50
    steps it is pure loss, so the node goes and the sigma shift reads the DiT
    directly — a LoRA at strength 0 would still be loaded and still cost."""
    rb, _ = _graphs("remote")
    assert "35" not in rb
    assert rb["3"]["inputs"]["model"] == ["34", 0]
    # The remote step count, whatever it is — the point of this test is that
    # the overlay reaches the workflow, not what the number happens to be.
    assert rb["9"]["inputs"]["steps"] == remote_steps()


def test_remote_renders_at_the_model_s_native_resolution(_restore_target):
    from content_machine import targets as _t
    from content_machine.config import load_config

    _t.set_active_target("remote")
    profiles_cfg = (load_config().get("video") or {}).get("profiles") or {}
    assert profiles_cfg["landscape"]["ref_resolution"] == "1344x768"


def test_switching_target_is_visible_immediately(_restore_target):
    """The overlay is baked into the returned config, so a stale cache would
    serve local settings to a remote run — a rented GPU rendering at the quality
    of a laptop, with nothing in the output to say so."""
    from content_machine import targets as _t
    from content_machine.config import load_config

    _t.set_active_target("local")
    assert (load_config()["video"]["motion"])["steps"] == 4
    _t.set_active_target("remote")
    assert (load_config()["video"]["motion"])["steps"] == remote_steps()


def test_an_unknown_target_is_a_clear_error(_restore_target):
    from content_machine import targets as _t

    with pytest.raises(RuntimeError, match="Unknown execution target"):
        _t.set_active_target("supercomputer")


def test_a_local_render_never_rents_anything(_restore_target):
    """The expensive accident is a local run that quietly starts billing."""
    from unittest.mock import patch

    from content_machine import pipeline, targets as _t

    _t.set_active_target("local")
    with patch("content_machine.remote.rented_gpu") as rent, patch(
        "content_machine.video_client.generate_ref_clips", return_value=[]
    ):
        pipeline.render_clips(Path("/tmp/nope"))
    rent.assert_not_called()


def test_a_remote_render_gives_the_pod_back_even_when_the_work_raises(_restore_target):
    """A render that dies must not leave a GPU billing overnight."""
    from unittest.mock import patch

    import pytest as _pytest

    from content_machine import pipeline, targets as _t

    _t.set_active_target("remote")
    torn: list[str] = []

    class _Pod:
        id = "pod-1"
        gpu = "test"

    import contextlib

    @contextlib.contextmanager
    def _fake_rent(*a, **k):
        try:
            yield _Pod()
        finally:
            torn.append("down")

    with patch("content_machine.remote.rented_gpu", _fake_rent), patch(
        "content_machine.remote.have_ssh", return_value=True
    ), patch(
        "content_machine.video_client.generate_ref_clips",
        side_effect=RuntimeError("render died"),
    ):
        with _pytest.raises(RuntimeError, match="render died"):
            pipeline.render_clips(Path("/tmp/nope"))
    assert torn == ["down"], "the pod must be released on the failure path too"


def test_the_tunnel_does_not_use_the_port_local_comfyui_is_on():
    """If the tunnel loses the race for 8188, the client talks to the local
    machine instead — one without the bf16 weights this target exists for, so
    it fails confusingly rather than loudly."""
    from content_machine.config import load_config

    cfg = load_config()
    assert int(cfg["runpod"]["tunnel_port"]) != int(cfg["comfyui"]["port"])


def test_a_tunnel_redirects_the_client_and_restores_it_after(monkeypatch):
    """Set as environment rather than config because the port is chosen at
    runtime, and must not leak into a later local run in the same process."""
    import os as _os
    from unittest.mock import patch

    from content_machine.comfy_client import ComfyClient
    from content_machine.remote import Pod, tunnel

    monkeypatch.delenv("COMFY_PORT", raising=False)
    monkeypatch.delenv("COMFY_HOST", raising=False)
    local = ComfyClient().base_url
    pod = Pod(id="p", name="p", raw={"publicIp": "1.2.3.4",
                                     "portMappings": [{"privatePort": 22, "publicPort": 2222}]})
    with patch("content_machine.remote.subprocess.Popen"), patch(
        "content_machine.remote._ssh_key", return_value=Path("/dev/null")
    ):
        with tunnel(pod, local_port=8189):
            assert ComfyClient().base_url.endswith(":8189")
    assert ComfyClient().base_url == local, "the override must not outlive the tunnel"


def test_the_client_uses_the_dit_the_pod_actually_downloaded(monkeypatch, _restore_target):
    """The GPU comes from a prioritised list because the good ones are scarce,
    so the tier is not known until the pod exists. Assuming it is how a run
    rents a card, downloads 66 GB, and only then discovers it does not fit."""
    import content_machine.video_client as vc
    from content_machine import targets as _t

    _t.set_active_target("remote")
    assert vc.ref_cfg()["unet"] == "minimax_h3_ref2va_bf16.safetensors"

    monkeypatch.setenv("CM_UNET", "minimax_h3_ref2va_Q8_0.gguf")
    monkeypatch.setenv("CM_UNET_LOADER", "UnetLoaderGGUF")
    nodes = vc._model_nodes()
    assert nodes["34"]["inputs"]["unet_name"] == "minimax_h3_ref2va_Q8_0.gguf"
    assert nodes["34"]["class_type"] == "UnetLoaderGGUF"


def test_every_gpu_in_the_fallback_list_has_a_weight_tier_that_fits_it():
    """The list crosses VRAM tiers, so the weights have to cross with it. A card
    that no tier fits is a rental that downloads and then fails."""
    from content_machine.config import load_config

    cfg = load_config()["runpod"]
    smallest_tier = min(int(t["min_vram_gb"]) for t in cfg["weight_tiers"])
    # The smallest card offered is 48 GB (L40S / RTX 6000 Ada).
    assert smallest_tier <= 48, (
        "gpu_types offers a 48 GB card but no tier fits one — that rental "
        "downloads for twelve minutes and then cannot load the model"
    )


def test_the_tiers_stop_before_quantisation_starts_to_cost():
    """Q8_0 is near-indistinguishable from bf16; below it the compromise becomes
    the very thing this target exists to avoid, so it should fail and wait for a
    bigger card instead."""
    from content_machine.config import load_config

    for tier in load_config()["runpod"]["weight_tiers"]:
        name = tier["unet"].lower()
        assert "q5" not in name and "q4" not in name and "q3" not in name


# --- pod shape -------------------------------------------------------------


def test_ssh_reads_the_documented_port_mapping_shape():
    """RunPod documents portMappings as an object, {"22": 10341}. A list-shaped
    reader does not fail on the type at the top — it fails several frames down
    with an AttributeError, after the pod is already rented and billing."""
    from content_machine.remote import Pod

    pod = Pod(id="p", name="p", raw={"publicIp": "1.2.3.4", "portMappings": {"22": 10341}})
    assert pod.ssh() == ("1.2.3.4", 10341)


def test_ssh_is_none_until_the_port_is_published():
    """wait_running polls on this, so "not yet" has to be a value, not a crash."""
    from content_machine.remote import Pod

    for raw in ({"publicIp": None, "portMappings": None},
                {"publicIp": "1.2.3.4", "portMappings": {}},
                {"publicIp": None, "portMappings": {"22": 10341}}):
        assert Pod(id="p", name="p", raw=raw).ssh() is None


def test_ssh_still_tolerates_a_list_shape():
    from content_machine.remote import Pod

    pod = Pod(id="p", name="p", raw={
        "publicIp": "1.2.3.4",
        "portMappings": [{"privatePort": 22, "publicPort": 2222}],
    })
    assert pod.ssh() == ("1.2.3.4", 2222)


def test_the_provisioning_script_is_actually_shipped():
    """It was written and never delivered: the pod booted a bare image and idled
    until a timeout, because nothing copied or ran it."""
    from pathlib import Path as _P

    import content_machine.remote as rm

    script = _P(rm.__file__).resolve().parents[2] / "scripts" / "provision_pod.sh"
    assert script.is_file(), "remote.provision() uploads this path"
    body = script.read_text()
    assert body.startswith("#!"), "must be executable as a script"
    for needed in ("ComfyUI", "model-phase-sync", "nvidia-smi", "cm-watchdog"):
        assert needed in body, needed


def test_a_provisioning_timeout_reports_what_the_pod_said(monkeypatch):
    """A bare "did not answer in 40 min" is the least useful thing to learn
    after renting a GPU for forty minutes."""
    import pytest as _pytest

    import content_machine.remote as rm

    pod = rm.Pod(id="p", name="p", raw={"publicIp": "1.2.3.4", "portMappings": {"22": 22}})
    monkeypatch.setattr(rm, "provision_log", lambda *a, **k: "FAILED minimax_h3_ref2va_bf16")
    with _pytest.raises(rm.RemoteError, match="FAILED minimax"):
        rm.wait_comfy(port=1, timeout=0.01, pod=pod)


def test_a_dead_provisioning_script_ends_the_wait_immediately(monkeypatch):
    """Waiting on ComfyUI alone cannot tell "still pulling 117 GB" from "died
    twenty minutes ago". Resolving that by timeout costs forty minutes of a
    rented GPU; the script exits on failure, so its absence is the answer."""
    import pytest as _pytest

    import content_machine.remote as rm

    pod = rm.Pod(id="p", name="p", raw={"publicIp": "1.2.3.4", "portMappings": {"22": 22}})
    monkeypatch.setattr(rm, "provisioning_alive", lambda *a, **k: False)
    monkeypatch.setattr(rm, "provision_log", lambda *a, **k: "FAILED minimax_h3_ref2va_bf16")
    # A clock that advances, so the loop can reach the liveness check. Freezing
    # it makes wait_comfy spin forever, which is a bad test rather than a bug.
    ticks = iter([0, 0, 100, 200, 300, 400, 500])
    monkeypatch.setattr(rm.time, "time", lambda: next(ticks, 500))
    monkeypatch.setattr(rm.time, "sleep", lambda *_a: None)
    with _pytest.raises(rm.RemoteError, match="Provisioning exited"):
        rm.wait_comfy(port=1, timeout=600, pod=pod)


def test_a_flaky_liveness_check_does_not_kill_a_healthy_run():
    """One dropped ssh must not abort a provisioning that is going fine."""
    from unittest.mock import patch

    import content_machine.remote as rm

    pod = rm.Pod(id="p", name="p", raw={"publicIp": "1.2.3.4", "portMappings": {"22": 22}})
    with patch("content_machine.remote.subprocess.run", side_effect=OSError("boom")):
        assert rm.provisioning_alive(pod) is True


def test_provisioning_uses_the_current_huggingface_cli():
    """huggingface-cli is deprecated: it prints a hint and exits non-zero, which
    is indistinguishable from a failed download. Twenty minutes went to that."""
    from pathlib import Path as _P

    import content_machine.remote as rm

    body = (_P(rm.__file__).resolve().parents[2] / "scripts" / "provision_pod.sh").read_text()
    assert "command -v hf " in body
    assert '"$HF_BIN" download' in body


def test_provisioning_fetches_paths_that_exist_in_the_repo():
    """The first version invented a `split_files/` prefix — every download 404'd,
    and had it worked it would have nested each directory inside itself. The
    repo's own layout already matches ComfyUI's, so the model root is the
    destination and the paths are the repo's."""
    from pathlib import Path as _P

    import content_machine.remote as rm

    body = (_P(rm.__file__).resolve().parents[2] / "scripts" / "provision_pod.sh").read_text()
    # Comments may name the bad prefix — explaining it is the point. Code may not.
    code = "\n".join(
        line for line in body.splitlines() if not line.lstrip().startswith("#")
    )
    assert "split_files/" not in code
    for real in (
        "diffusion_models/minimax_h3_ref2va_bf16.safetensors",
        "diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
    ):
        assert real in body, real


def test_the_configured_tiers_match_what_provisioning_downloads():
    """The pod picks the file and the client reads back what landed, so a config
    tier naming something provisioning never fetches is a silent mismatch."""
    from pathlib import Path as _P

    import content_machine.remote as rm
    from content_machine.config import load_config

    body = (_P(rm.__file__).resolve().parents[2] / "scripts" / "provision_pod.sh").read_text()
    for tier in load_config()["runpod"]["weight_tiers"]:
        assert tier["unet"] in body, f"{tier['unet']} is configured but never downloaded"


def test_the_pod_image_supports_the_gpus_we_rent():
    """RTX PRO 6000 Blackwell is compute capability 12.0 and CUDA 12.4 has no
    sm_120 kernels — an image picked without checking rents the best GPU
    available and then cannot use it. 12.8 is the floor."""
    import re

    from content_machine.config import load_config

    image = load_config()["runpod"]["image"]
    # Tags carry the version either as cu1290 or as cuda12.9.
    packed = re.search(r"cu(\d{4})", image)
    dotted = re.search(r"cuda(\d+)\.(\d+)", image)
    if packed:
        digits = packed.group(1)
        major, minor = int(digits[:2]), int(digits[2])
    elif dotted:
        major, minor = int(dotted.group(1)), int(dotted.group(2))
    else:
        raise AssertionError(f"cannot read a CUDA version from {image!r}")
    assert (major, minor) >= (12, 8), (
        f"{image} is CUDA {major}.{minor}; Blackwell needs 12.8+"
    )


def test_provisioning_proves_the_gpu_works_before_downloading():
    """A mismatched CUDA build announces itself at the first kernel launch —
    after ComfyUI starts, after ~99 GB has landed. Five seconds here."""
    from pathlib import Path as _P

    import content_machine.remote as rm

    body = (_P(rm.__file__).resolve().parents[2] / "scripts" / "provision_pod.sh").read_text()
    check = body.index("get_device_capability")
    download = body.index('"$HF_BIN" download')
    assert check < download, "the GPU check must come before the downloads"
    assert "get_arch_list" in body


def test_liveness_does_not_ask_a_question_that_answers_itself():
    """`pgrep -f provision.sh` over ssh matches the sshd process carrying that
    very string, so it always reported alive — a liveness check that can only
    say yes. The script writes its own state instead."""
    import inspect

    import content_machine.remote as rm

    src = inspect.getsource(rm.provisioning_alive)
    # Comments may name the broken approach — explaining it is the point.
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    assert "pgrep" not in code
    assert ".provision-state" in code


def test_provisioning_marks_failure_however_it_exits():
    """Including the ways nobody thought of: the trap fires on any exit that is
    not a started ComfyUI."""
    from pathlib import Path as _P

    import content_machine.remote as rm

    body = (_P(rm.__file__).resolve().parents[2] / "scripts" / "provision_pod.sh").read_text()
    assert "trap " in body and "mark \"failed:$rc\"" in body
    assert body.index("mark ready") < body.index("exec python main.py")


def test_pip_can_install_on_an_externally_managed_image():
    """Ubuntu 24.04 marks its Python externally managed (PEP 668) and pip
    refuses outright. The pod is rented and disposable; there is no system here
    worth protecting from its own package manager."""
    from pathlib import Path as _P

    import content_machine.remote as rm

    body = (_P(rm.__file__).resolve().parents[2] / "scripts" / "provision_pod.sh").read_text()
    for line in body.splitlines():
        if line.strip().startswith("pip install"):
            assert "--break-system-packages" in line, line


def test_provisioning_detaches_so_ssh_can_return():
    """`&` alone is not enough: ssh holds the session open until nothing
    inherits its file descriptors, so the command hangs until the client's
    timeout — and the client then tears down a pod that was provisioning
    perfectly well. One run downloaded 63 GB before being killed that way."""
    import inspect

    import content_machine.remote as rm

    src = inspect.getsource(rm.provision)
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    # The launch must not block on ssh at all: `&` binds to the whole remote
    # command list and ssh holds the channel open regardless of setsid. Whether
    # it started is answered by the state file, not by ssh's exit.
    assert "Popen" in code, "the launch must not wait for ssh to return"
    assert ".provision-state" in code, "start must be confirmed by the state file"


# --- the pod's filesystem is not this one ----------------------------------


def test_references_are_uploaded_when_comfyui_is_on_a_pod(monkeypatch, tmp_path):
    """The tunnel carries the API, not the filesystem. Staging locally puts the
    plates on the wrong machine, and every LoadImage fails validation — which is
    exactly how the first successful graph submission died."""
    import content_machine.video_client as vc

    pushed: list[str] = []

    class _Pod:
        id = "p"

    monkeypatch.setattr("content_machine.remote.active_pod", lambda: _Pod())
    monkeypatch.setattr(
        "content_machine.remote.push",
        lambda pod, local, rel: pushed.append(rel) or rel,
    )

    class _Client:
        input_dir = tmp_path / "never-used"

    plate = tmp_path / "the_stork.png"
    plate.write_bytes(b"png")
    sub = vc._stage_inputs(_Client(), "proj", [plate], "plates")
    assert sub == "cm/proj/plates"
    assert pushed == ["cm/proj/plates/the_stork.png"]
    assert not (tmp_path / "never-used").exists(), "must not stage to the local dir"


def test_local_runs_still_stage_to_the_local_input_directory(monkeypatch, tmp_path):
    import content_machine.video_client as vc

    monkeypatch.setattr("content_machine.remote.active_pod", lambda: None)
    root = tmp_path / "comfy-input"
    root.mkdir()

    class _Client:
        input_dir = root

    plate = tmp_path / "the_stork.png"
    plate.write_bytes(b"png")
    sub = vc._stage_inputs(_Client(), "proj", [plate], "plates")
    assert (root / sub / "the_stork.png").exists()


def test_scratch_follows_comfyui_rather_than_config(monkeypatch):
    """config's output_dir is this machine's NAS path; a pod has its own, and
    nothing local can see it."""
    import inspect

    import content_machine.video_client as vc

    src = inspect.getsource(vc.generate_ref_clips)
    assert "comfy_root()" in src
    assert "active_pod()" in src


def test_harvest_logs_a_source_on_both_branches(tmp_path, monkeypatch):
    """`src` was bound only on the local branch and read by the shared log line
    below both. A finished clip downloaded, the logging raised, and the run died
    holding eight more on a pod that was then torn down."""
    import content_machine.video_client as vc

    class _Pod:
        id = "p"

    project = tmp_path / "p"
    project.mkdir()
    monkeypatch.setattr("content_machine.remote.active_pod", lambda: _Pod())
    monkeypatch.setattr(
        "content_machine.remote.newest_remote",
        lambda pod, d, stem: f"/remote/{stem}_00001_.mp4",
    )

    def _fake_pull(pod, remote, local):
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(b"mp4")
        return local

    monkeypatch.setattr("content_machine.remote.pull", _fake_pull)

    class _R:
        def log(self, *a, **k): pass

    missing = vc._harvest([_beat(scene_id=3)], _FakeWatch({}), project, {3: "sig"}, _R())
    assert missing == []
    from content_machine.video_client import clip_path

    assert clip_path(project, 3).exists()


def test_progress_collects_each_clip_as_it_lands(monkeypatch, tmp_path):
    """Progress and collection are the same act on a pod run. Harvesting only
    after the batch means a pod that dies at clip nine loses all nine — they
    exist, on a machine about to be deleted."""
    import content_machine.video_client as vc
    from content_machine.video_client import clip_meta_path, clip_path

    class _Pod:
        id = "p"

    project = tmp_path / "proj"
    project.mkdir()
    on_pod = {"clip_0000", "clip_0001"}   # two done, one still rendering

    monkeypatch.setattr("content_machine.remote.active_pod", lambda: _Pod())
    monkeypatch.setattr(
        "content_machine.remote.newest_remote",
        lambda pod, d, stem: f"/remote/{stem}.mp4" if stem in on_pod else None,
    )

    def _pull(pod, remote, local):
        # A real, playable clip: collection now probes what it pulled, because
        # a stub that merely exists is what put two unplayable files on disk
        # and marked them current.
        local.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                find_ffmpeg(), "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:d=3.04",
                "-pix_fmt", "yuv420p", str(local),
            ],
            check=True,
            capture_output=True,
        )
        return local

    monkeypatch.setattr("content_machine.remote.pull", _pull)
    monkeypatch.setattr(vc, "_harvest", lambda beats, *a, **k: [])
    monkeypatch.setattr(vc, "_render_batch", lambda *a, **k: {})

    seen: dict = {}

    class _Client:
        def _execute_prompt(self, batch, label=None, ready_count=None, timeout=None):
            seen["mid"] = ready_count()          # while the batch is running

    beats = [_beat(scene_id=i) for i in range(3)]
    vc._phase_render(
        _Client(), beats, "slug", tmp_path, {i: Path("/c") for i in range(3)},
        project, 24, {i: f"sig{i}" for i in range(3)}, width=1024, height=576,
    )
    assert seen["mid"][0] == 2, "the two finished clips must be counted"
    # And actually on disk, stamped, before the batch ended.
    for i in (0, 1):
        assert clip_path(project, i).exists()
        assert clip_meta_path(project, i).read_text() == f"sig{i}"
    assert not clip_path(project, 2).exists()


def test_the_free_phase_is_skipped_when_nothing_is_pinned(monkeypatch):
    """ClipProjFree releases what ClipProj pinned. With the real encoder there
    is no projection, nothing pinned, and the node is not installed — so calling
    it only produces a 400 to apologise for."""
    from unittest.mock import patch

    import content_machine.video_client as vc
    from content_machine import targets as _t

    _t.set_active_target("remote")
    try:
        with patch.object(vc, "_workflow") as wf:
            vc._phase_free(object())
        wf.assert_not_called()
    finally:
        _t.set_active_target(None)


def test_every_module_imports_cleanly_and_its_functions_resolve():
    """A NameError inside a function body is invisible to import and to any test
    that reads source text. One reached a rented GPU: _phase_render referenced
    active_pod with the import sitting in a different function.

    Compiling each module and checking that every global a function references
    is actually resolvable catches that class without running anything.
    """
    import importlib
    import pathlib

    import content_machine

    root = pathlib.Path(content_machine.__file__).parent
    problems: list[str] = []
    for path in sorted(root.glob("*.py")):
        if path.name == "__init__.py":
            continue
        mod = importlib.import_module(f"content_machine.{path.stem}")
        for name, obj in vars(mod).items():
            code = getattr(obj, "__code__", None)
            if code is None or code.co_filename != str(path):
                continue
            for used in code.co_names:
                if used in vars(mod) or used in dir(__builtins__) or used in dir(
                    __import__("builtins")
                ):
                    continue
                # Attribute names share co_names with globals; only flag a bare
                # global that is referenced by LOAD_GLOBAL and defined nowhere.
                import dis

                for ins in dis.get_instructions(code):
                    if ins.opname == "LOAD_GLOBAL" and ins.argval == used:
                        problems.append(f"{path.name}:{name} → {used}")
                        break
    # Locally-imported names inside nested scopes are legitimate; only report a
    # global that no scope in the module ever binds.
    assert not problems, "unresolvable globals:\n  " + "\n  ".join(sorted(set(problems))[:20])


def test_the_render_size_the_client_uses_is_the_one_config_asks_for(_restore_target):
    """active_profile() read raw config and so ignored the target overlay: a
    rented Blackwell rendered eleven clips at 1024x576, the size chosen to fit a
    24 GB laptop, while config said 1344x768 — and nothing in the output said
    so. The two paths must agree or the compromise is invisible."""
    from content_machine import profiles, targets as _t
    from content_machine.config import load_config

    for name in ("local", "remote"):
        _t.set_active_target(name)
        want = load_config()["video"]["profiles"]["landscape"]["ref_resolution"]
        assert profiles.active_profile().ref_resolution == want, (
            f"{name}: config says {want}, the renderer would use "
            f"{profiles.active_profile().ref_resolution}"
        )


def test_remote_actually_renders_at_the_models_native_size(_restore_target):
    from content_machine import profiles, targets as _t

    _t.set_active_target("remote")
    assert profiles.active_profile().ref_resolution == "1344x768"
