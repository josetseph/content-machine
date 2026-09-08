"""LLM pass: what moves in each beat, for MiniMax H3 reference-to-video.

This is deliberately a SECOND pass over the same ``Scene`` objects rather than
a change to plan-scenes. The scene planner forbids motion in still prompts and
should keep doing so: a still prompt that describes movement renders a blurred
or mid-stride frame, which then becomes a bad first frame for the clip. So the
still stays frozen and this pass says what happens next.

Everything the model needs is already on the scene — ``action``, ``camera`` and
``emotion`` — plus the narration the clip plays under. Nothing here re-describes
appearance: the still is the first frame and already carries it.

Two rules are load-bearing and non-obvious:

* name the continuous ambient bed **and** the effects tied to the action, or the
  model invents its own soundtrack;
* always say "no music" (appended when the shot document is built), or the model scores the
  scene against the ACE-Step bed that gets mixed under the finished video.

Clip length is not the LLM's decision. Each beat is generated at the length its
cue window actually needs, rounded to a frame count the model accepts (``n % 17 == 5``)
and clamped to the measured 5-second ceiling. See docs/motion-plan.md.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from content_machine import paths
from content_machine.config import load_config
from content_machine.llm_client import LLMClient
from content_machine.llm_instructions import (
    MOTION_BLOCKING_RULES,
    MOTION_CONTINUITY_RULES,
    MOTION_STAGING_RULES,
    MOTION_PLANNING_RULES,
)
from content_machine.timing import slugify
from content_machine.models import (
    DEPTH_PLANES,
    ELEVATIONS,
    SCREEN_POSITIONS,
    FigureBlocking,
    MotionBeat,
    MotionPlan,
    Scene,
    SceneManifest,
)
from content_machine.progress import current_reporter
from content_machine.project_style import load_project_style

_JSON_ONLY = "Return JSON only. No reasoning, planning, or markdown outside the JSON."

MOTION_PLAN_PATH = "motion_plan.json"
_PARTIAL_PATH = "motion_plan.partial.json"

# Words that break a single continuous shot, or ask for audio the mix already owns.
_CUT_WORDS = (
    "cut to", "cuts to", "then the scene", "the scene shifts", "meanwhile",
    "flashback", "montage", "next shot", "second shot", "another shot",
    "transition to", "dissolve to", "jump to",
)
_MUSIC_WORDS = (
    "music", "score", "soundtrack", "song", "melody", "piano", "strings",
    "guitar", "drums", "orchestra", "synth", "violin", "cello",
)
_SPEECH_WORDS = ("dialogue", "voiceover", "voice-over", "narration", "narrator", "lyrics")

# Visible speech, which is a different thing from speech in the audio. A shot
# under narration that merely describes talking must not show a mouth working:
# the audience sees the character speak seconds before any voice is heard.
_MOUTH_WORDS = (
    "beak opens", "beak parts", "mouth opens", "mouth parts", "lips part",
    "lips move", "opens its beak", "opens his mouth", "opens her mouth",
    "speaks", "speaking", "talking", "says", "mouthing", "mid-word",
    "utters", "calls out", "cries out", "shouts", "squawks",
)
_TEXT_WORDS = ("subtitle", "caption", "watermark", "logo", "text overlay", "on-screen text")
_NEGATIONS = (" no ", " not ", " never ", "without ", "avoid ", "free of ")


def motion_plan_path(project_dir: Path) -> Path:
    return paths.motion_plan(project_dir)


def _partial_path(project_dir: Path) -> Path:
    return paths.motion_plan_partial(project_dir)


def load_motion_plan(project_dir: Path) -> MotionPlan:
    path = motion_plan_path(project_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: content-machine plan-motion {project_dir}"
        )
    return MotionPlan.model_validate_json(path.read_text())


def motion_cfg() -> dict[str, Any]:
    return (load_config().get("video") or {}).get("motion") or {}


def scene_hold_ceiling() -> float | None:
    """The one editorial limit: how long a single shot may stay on screen.

    Lives in ``scene_planner.max_hold_sec`` because that is where a shot's
    length is actually decided — the cue splitter enforces it, and a motion clip
    exists to cover a beat. Neither engine carries its own idea of how long a
    shot should be.
    """
    cfg = load_config().get("scene_planner") or {}
    return _optional_seconds(cfg.get("max_hold_sec"))


def clip_hardware_ceiling() -> float | None:
    """What the machine can actually render, if there is a limit at all.

    A safety net, not a preference. It only ever binds when a beat is longer
    than the hardware can cover, and when it binds the clip is shorter than its
    beat and a frame freezes on screen — so ``warn_short_clips`` says so at plan
    time rather than letting it turn up in the finished video.
    """
    return _optional_seconds(motion_cfg().get("hardware_max_seconds"))


def clip_frames_for(seconds: float) -> tuple[int, float]:
    """(frames, actual seconds) for a beat that occupies ``seconds`` of timeline.

    Length follows the beat. There is no floor and no editorial cap here — the
    beat is already bounded by ``scene_planner.max_hold_sec`` — so the only
    clamp is the engine's hardware ceiling, and that one is reported.

    MiniMax accepts only ``n % 17 == 5`` and measures a clip as ``n / fps``.
    """
    from content_machine.video_client import ref_frame_count

    fps = int((load_config().get("video") or {}).get("fps", 24))
    frames = ref_frame_count(
        seconds, fps=fps, min_seconds=None, max_seconds=clip_hardware_ceiling()
    )
    return frames, frames / fps


def _optional_seconds(raw: Any) -> float | None:
    """``None`` means no ceiling: clip length follows the beat."""
    return None if raw is None else float(raw)


def plan_motion(
    project_dir: Path,
    force: bool = False,
    unload_after: bool = True,
) -> MotionPlan:
    """One motion beat per scene, checkpointed so a long plan can resume."""
    project_dir = Path(project_dir)
    out = motion_plan_path(project_dir)
    if out.exists() and not force:
        print(f"Skipping plan-motion (exists): {out}", flush=True)
        return load_motion_plan(project_dir)

    manifest_path = paths.scenes(project_dir)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run plan-scenes first — motion is a second "
            "pass over planned scenes, not a replacement for them."
        )
    manifest = SceneManifest.model_validate_json(manifest_path.read_text())
    scenes = manifest.scenes
    if not scenes:
        raise RuntimeError("scene_manifest.json has no scenes to animate.")

    from content_machine.profiles import active_profile

    style = load_project_style(project_dir)
    style_prompt = " ".join(str(style.get("style_prompt", "")).split()).strip()
    fps = int((load_config().get("video") or {}).get("fps", 24))
    reporter = current_reporter()

    beats = [] if force else _load_partial(project_dir, scenes)
    if beats:
        reporter.log(f"Resuming plan-motion from beat {len(beats) + 1}/{len(scenes)}…")

    try:
        client = LLMClient()
        client.require_configured_model()
        # Reference-to-video has no start frame, so the prompt owns the whole
        # shot and every beat must stage its figures explicitly.
        system = (
            f"{MOTION_PLANNING_RULES}\n{MOTION_BLOCKING_RULES}\n"
            f"{MOTION_CONTINUITY_RULES}\n{MOTION_STAGING_RULES} {_JSON_ONLY}"
        )

        speakers_by_beat = _speakers_by_beat(project_dir, scenes)
        for i in range(len(beats), len(scenes)):
            scene = scenes[i]
            frames, seconds = clip_frames_for(float(scene.end) - float(scene.start))
            reporter.log(
                f"Planning motion {i + 1}/{len(scenes)} "
                f"(scene {scene.id}, {seconds:.2f}s / {frames}f)…"
            )
            beat = _plan_one_beat(
                client,
                system,
                scene=scene,
                index=i,
                total=len(scenes),
                seconds=seconds,
                frames=frames,
                style_prompt=style_prompt,
                previous=beats[-1] if beats else None,
                speakers=speakers_by_beat.get(scene.id),
                previous_scene=scenes[i - 1] if i else None,
                project_dir=project_dir,
            )
            beats.append(beat)
            _save_partial(project_dir, beats)

        plan = MotionPlan(fps=fps, profile=active_profile().name, beats=beats)
        warn_short_clips(plan)
        out.write_text(plan.model_dump_json(indent=2))
        _partial_path(project_dir).unlink(missing_ok=True)
        reporter.log(
            f"Wrote motion plan → {out} "
            f"({len(plan.beats)} clips, {plan.total_seconds / 60:.1f} min of video)"
        )
        return plan
    finally:
        if unload_after:
            LLMClient().unload_models()


def _staging(scene: Scene) -> str:
    """The scene's composed still description, for the motion planner to read.

    This is the six-part still prompt the scene planner wrote: who is where,
    what they are doing, how the shot is framed and lit. The Style and
    Constraints blocks are dropped — style arrives separately as
    `style_prompt`, and a still's constraints ("no watermark", an aspect ratio)
    are not this stage's business and only invite the model to echo them.
    """
    from content_machine.prompt_builder import strip_baked_aspect

    # The staging carries the scene's composition line, which on an older plan
    # names the aspect it was written for. The clip is rendered at the profile's
    # shape, so that ratio is either redundant or wrong.
    text = strip_baked_aspect(str(scene.positive_prompt or ""))
    if not text:
        return ""
    for marker in ("5. Style:", "5. Style", "6. Constraints:", "6. Constraints"):
        head, sep, _ = text.partition(marker)
        if sep:
            text = head.strip()
            break
    return text.strip()


# Shorter than this inside a beat is a word clipped by the cut, not a line.
_AUDIBLE_LINE_SECONDS = 0.15


def _speakers_by_beat(project_dir: Path, scenes: list[Scene]) -> dict[int, list[str]]:
    """scene_id -> the characters who actually say something in that beat.

    Narration that *describes* speech is not a character speaking on screen.
    One beat played under "The Stork begged the Farmer to let him go" — narrator
    text, no line — and the planner turned it into "A's beak opens slightly …
    of pleading". The model rendered exactly that, so the bird was seen talking
    three seconds before the audio said a word.
    """
    try:
        from content_machine.lipsync import dialogue_spans
    except ImportError:  # pragma: no cover - lipsync is optional
        return {}
    try:
        spans = [
            s for s in dialogue_spans(project_dir)
            if not s.speaker.lower().startswith("narrator")
        ]
    except (FileNotFoundError, ValueError):
        return {}
    out: dict[int, list[str]] = {}
    for scene in scenes:
        start, end = float(scene.start), float(scene.end)
        here = sorted({
            s.speaker for s in spans
            if min(s.end, end) - max(s.start, start) > _AUDIBLE_LINE_SECONDS
        })
        if here:
            out[scene.id] = here
    return out


def _plan_one_beat(
    client: LLMClient,
    system: str,
    *,
    scene: Scene,
    index: int,
    total: int,
    seconds: float,
    frames: int,
    style_prompt: str,
    project_dir: Path,
    previous: MotionBeat | None = None,
    previous_scene: "Scene | None" = None,
    speakers: list[str] | None = None,
) -> MotionBeat:
    payload: dict[str, Any] = {
        "clip": {
            "index": index,
            "of": total,
            "seconds": round(seconds, 2),
            "note": (
                f"The clip is {seconds:.2f} seconds long. Choose an action that "
                "completes inside it — a longer action will be cut off mid-movement."
            ),
        },
        # `staging` is where the detail actually lives. The scene planner is
        # instructed to return only `characters` and `positive_prompt`, so
        # location/action/camera/emotion/objects come back empty on every scene
        # — this block used to be five empty strings and a narration line, and
        # every clip was planned without ever seeing how its shot was composed.
        # That is how a bird ends one shot tangled in a net and opens the next
        # standing free: nothing downstream was ever told about the net.
        "still": {
            "narration": scene.narration,
            "staging": _staging(scene),
            "location": scene.location,
            "action": scene.action,
            "camera": scene.camera,
            "emotion": scene.emotion,
            "characters": scene.characters,
            "objects": scene.objects,
        },
        "style_prompt": style_prompt,
    }
    # `continuity` asks what carries over from the shot before — so the shot
    # before has to be in the payload. It was not, and the model answered the
    # only way it could: with nothing. Declaring the field and reading it back
    # were both necessary and neither was sufficient.
    if previous is not None:
        previous_shot: dict[str, Any] = {
            "ended_with": previous.subject_motion,
            "was_already_true": previous.continuity,
            # The lens, so this shot can be a different one. Without it the
            # planner had no way to know what it just did: one run came back
            # with "slow push in" on eight of nine consecutive shots.
            "camera_was": previous.camera,
            "shot_was": previous.shot,
        }
        if previous_scene is not None:
            previous_shot["staging"] = _staging(previous_scene)
        payload["previous_shot"] = {
            k: v for k, v in previous_shot.items() if str(v).strip()
        }
    else:
        payload["note_first_shot"] = (
            "This is the first shot. Nothing carries over, so `continuity` "
            "describes only what the staging itself establishes."
        )
    # Whether anyone actually speaks here, so the planner does not stage a mouth
    # for narration that merely describes speech.
    if speakers:
        payload["speaking_now"] = list(speakers)
    else:
        payload["nobody_speaks_here"] = (
            "No character says anything in this shot. The audio under it is "
            "narration, so no mouth opens and no one is seen talking."
        )
    # Everyone who speaks in this window has to be in the shot. The cast comes
    # from the scene plan, which never checked it against who actually talks:
    # one beat carried the Farmer's line for 2.16 seconds while staging only the
    # Cranes and the Stork, so his line had no figure to attach to. The Stork
    # was on screen with a cue of its own, so the audience watched the Stork's
    # beak move while the Farmer answered — and the Farmer appeared a shot later.
    staged = list(scene.characters)
    for name in speakers or []:
        if not any(slugify(name) == slugify(c) for c in staged):
            staged.append(name)
    payload["stage_these_characters"] = staged
    payload["note_no_start_image"] = (
        "There is no start image. Every character listed above must appear in "
        "`blocking`, and the first frame must already contain all of them."
    )

    last_error: Exception | None = None
    base_temp = client.temperature
    beat: MotionBeat | None = None
    for attempt in range(1, 4):
        body = dict(payload)
        if last_error is not None:
            body["previous_attempt_rejected"] = True
            body["fix"] = f"{last_error} Return a NEW motion plan that fixes this."
            client.temperature = min(0.85, base_temp + 0.2 * attempt)
        try:
            data = client.complete_json(system, json.dumps(body, separators=(",", ":")))
            beat = _assemble_beat(
                data,
                scene=scene,
                seconds=seconds,
                frames=frames,
                project_dir=project_dir,
            )
            validate_beat(
                beat,
                speaks=bool(speakers),
                speakers=speakers,
                has_cast=bool(scene.characters),
                strict=attempt < 3,
            )
            # Instructions alone have failed this twice, in both directions:
            # eight pushes of nine, then six statics of six. A repeat is
            # cheap to see and cheap to reject.
            if attempt < 3 and previous is not None and beat.camera:
                if beat.camera.strip().lower() == (previous.camera or "").strip().lower():
                    raise RuntimeError(
                        f"camera repeats the previous shot ({beat.camera!r}). "
                        "Pick a different move — a video whose camera never "
                        "changes reads as a slideshow."
                    )
            break
        except (RuntimeError, ValueError, TypeError) as exc:
            last_error = exc
            beat = None
            print(
                f"Motion beat for scene {scene.id} rejected "
                f"(attempt {attempt}/3): {exc}",
                flush=True,
            )
    client.temperature = base_temp
    if beat is None:
        assert last_error is not None
        raise last_error
    return beat


def _assemble_beat(
    raw: Any,
    *,
    scene: Scene,
    seconds: float,
    frames: int,
    project_dir: Path,
) -> MotionBeat:
    if not isinstance(raw, dict):
        raise RuntimeError("Motion plan response was not a JSON object.")
    detail = raw.get("motion") if isinstance(raw.get("motion"), dict) else raw
    beat = MotionBeat(
        scene_id=scene.id,
        start=float(scene.start),
        end=float(scene.end),
        seconds=round(seconds, 3),
        frames=frames,
        subject_motion=_clean(detail.get("subject_motion")),
        camera=_clean(detail.get("camera")),
        hold=_clean(detail.get("hold")),
        ambience=_clean(detail.get("ambience")),
        effects=_clean(detail.get("effects")),
        motion_reason=_clean(detail.get("motion_reason")),
        seed=_stable_seed(project_dir, scene.id),
        blocking=_parse_blocking(detail.get("blocking")),
        shot=_clean(detail.get("shot")),
        lighting=_clean(detail.get("lighting")),
        # Asking for a field is only half of it: this constructor named every
        # field but this one, so the model's answer was parsed and dropped.
        continuity=_clean(detail.get("continuity")),
        # From the scene, not the model: the scene is already bound to a bible
        # location and the beat only needs to carry it to the render.
        location=_clean(getattr(scene, "location", "")),
        world=_clean(detail.get("world")),
    )
    # `continuity` is read twice — by the next shot's payload and by this
    # shot's render prompt — and a handle means something different in each.
    # Resolve it here, once, so neither reader has to guess.
    beat.continuity = deref_handles(beat.continuity, beat)
    return beat


# "A is", "A's", "A holds" is a handle; "A gold purse" is an article. B and C
# are not English words, so they need no such test.
_HANDLE_IN_STATE = re.compile(
    r"\b(?:A\b(?='s\b|\s+(?:is|was|has|had|holds|held|stands|stood|keeps|"
    r"kept|remains|remained|still|already))|[BC]\b(?!\.\w))"
)


def deref_handles(text: str, beat: "MotionBeat | None") -> str:
    """Replace A/B/C with the people they meant, in the shot that defined them.

    Handles are bound to positions in ONE shot and reassigned in the next, so a
    letter that crosses a cut names whoever now stands there. One run carried
    "B is clutching the purse" out of a shot where B was the greedy traveller
    into one where B was the honest one, and both men ended up holding gold.

    Resolving against the beat that wrote the sentence is what makes this safe:
    that is the only place those letters have a meaning.

    Bare "A" is also the English article, so it only counts as a handle when a
    verb or possessive follows it. "B" and "C" are not words.
    """
    text = str(text or "")
    if not text.strip() or beat is None:
        return text
    names = {
        f.handle.upper(): (f.character or "").strip()
        for f in beat.blocking
        if (f.character or "").strip()
    }
    if not names:
        return text

    def swap(match: "re.Match[str]") -> str:
        return names.get(match.group(1), match.group(0)) or match.group(0)

    # "A is", "A's", "A holds" — a handle. "A gold purse" — an article.
    text = re.sub(
        r"\b(A)\b(?='s\b|\s+(?:is|was|has|had|holds|held|stands|stood|keeps|"
        r"kept|remains|remained|still|already))",
        swap,
        text,
    )
    return re.sub(r"\b([BC])\b(?!\.\w)", swap, text)


def _parse_blocking(raw: Any) -> list[FigureBlocking]:
    if not isinstance(raw, list):
        return []
    figures: list[FigureBlocking] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        handle = _clean(item.get("handle")).upper()[:1]
        position = _clean(item.get("position")).lower()
        if not handle or not position:
            continue
        figures.append(
            FigureBlocking(
                handle=handle,
                character=_clean(item.get("character")),
                position=position,
                depth=_clean(item.get("depth")).lower() or "midground",
                elevation=_clean(item.get("elevation")).lower() or "ground-level",
                facing=_clean(item.get("facing")),
                gaze=_clean(item.get("gaze")),
                anchor=_clean(item.get("anchor")),
            )
        )
    return figures


# A proximity word cannot place a figure. Higgsfield's rule, and the reason
# their staging survives where a plain caption's does not.
_WEAK_SPATIAL = ("near ", "nearby", "beside", "around ", "somewhere", "in the area", "close to")

# Locomotion in a locked-off shot with nowhere to arrive renders as a treadmill:
# one run had a fox running in place across several shots. These are the forms
# that travel, matched only after a handle letter so the figure doing it is the
# one the shot is about.
_TRAVELS = (
    "walks", "walking", "runs", "running", "trots", "trotting", "strides",
    "striding", "paces", "pacing", "flies", "flying", "crosses", "crossing",
    "approaches", "approaching", "retreats", "retreating", "advances",
    "advancing", "circles", "circling", "wanders", "wandering",
)
# "A runs a claw down the bark" is not travel. A determiner after the verb means
# the verb took an object and the figure stayed where it was.
_TAKES_AN_OBJECT = (
    "a", "an", "the", "his", "her", "its", "their", "one", "both", "two", "three",
)
# Somewhere to arrive: a named endpoint, or an edge of frame to leave through.
_ARRIVES = (
    "to screen-", "into screen-", "out of frame", "off frame", "out of shot",
    "into frame", "into the frame", "into shot", "toward the camera",
    "towards the camera", "away from the camera", "past the camera",
    "and stops", "and halts", "and settles", "until he", "until she", "until it",
    "until they", "stopping", "halting", "coming to rest", "arriving",
)


def _travels_nowhere(beat: MotionBeat) -> str:
    """The locomotion verb in this beat that has nowhere to arrive, if any."""
    import re

    motion = beat.subject_motion.lower()
    if any(marker in motion for marker in _ARRIVES):
        return ""
    camera = beat.camera.lower()
    moving_camera = any(
        word in camera
        for word in ("track", "dolly", "follow", "pan", "push", "pull", "crane", "truck")
    )
    if moving_camera:
        return ""
    for verb in _TRAVELS:
        for match in re.finditer(rf"\b[A-Ca-c]\s+{verb}\b", beat.subject_motion):
            rest = beat.subject_motion[match.end():].strip().split()
            if rest and rest[0].lower().strip(",.") in _TAKES_AN_OBJECT:
                continue  # took an object; the figure did not move
            return verb
    return ""


def validate_beat(
    beat: MotionBeat,
    speaks: bool = True,
    speakers: list[str] | None = None,
    has_cast: bool = True,
    strict: bool = True,
) -> None:
    """Reject the failure modes that cost an hour of rendering to discover.

    Blocking is always checked: reference-to-video has no start frame, so if the
    prompt does not place the figures nothing does.
    """
    if len(beat.subject_motion.split()) < 6:
        raise RuntimeError(
            "subject_motion is too thin — describe the movement itself "
            "(direction, body part, pace, what it disturbs)."
        )
    if not beat.camera:
        raise RuntimeError("camera is required ('locked-off static' is a valid answer).")
    if not beat.hold:
        raise RuntimeError(
            "hold is required — name what must stay identical, or the clip drifts."
        )
    if not beat.ambience or not beat.effects:
        raise RuntimeError(
            "Both ambience (the continuous bed) and effects (tied to this action) "
            "are required; the model samples audio jointly with the picture."
        )

    # Handles are shot-local; continuity is not. A letter that crosses a cut
    # names whoever stands in that position now, which is how a purse ended up
    # in two pairs of hands. _assemble_beat resolves them so nothing renders
    # ambiguously, but the model should be writing names to begin with.
    if strict and _HANDLE_IN_STATE.search(beat.continuity or ""):
        raise RuntimeError(
            "`continuity` names a figure by handle. A/B/C are bound to "
            "positions in THIS shot and mean someone else in the next one, so "
            "state that crosses a cut must name the character: 'the greedy "
            "traveller is clutching the purse', not 'B is clutching the purse'."
        )

    # A quality rule, not a correctness one: a treadmill shot is a bad shot,
    # not a broken one. The last attempt takes what it is given rather than
    # failing the run over it — the planner has already been told twice.
    travelling = _travels_nowhere(beat) if strict else ""
    if travelling:
        raise RuntimeError(
            f"The action has a figure {travelling} with a locked-off camera and "
            "nowhere to arrive, which renders as running in place. Either give "
            "the travel an endpoint ('crosses from screen-left to screen-centre "
            "and stops', 'walks out of frame screen-right'), or move the camera "
            "with it, or pick an action that is not travel."
        )

    picture = f"{beat.subject_motion} {beat.camera} {beat.hold}".lower()
    audio = f"{beat.ambience} {beat.effects}".lower()
    whole = f"{picture} {audio}"

    for phrase in _CUT_WORDS:
        if phrase in whole:
            raise RuntimeError(
                f"{phrase!r} asks for a second shot. One clip is one continuous shot."
            )
    hits = [w for w in _MUSIC_WORDS if w in audio]
    if hits:
        raise RuntimeError(
            f"Audio names music {hits} — a scored bed is mixed under the whole video "
            "and clip music fights it. Describe ambience and action sounds only."
        )
    hits = [w for w in _SPEECH_WORDS if w in audio]
    if hits:
        raise RuntimeError(f"Audio names speech {hits}; the narration is already recorded.")
    for name in speakers or []:
        if not any(slugify(name) == slugify(f.character) for f in beat.blocking):
            raise RuntimeError(
                f"{name} speaks in this shot but is not in `blocking`. The line "
                "has no figure to attach to, so it lands on whoever else is on "
                "screen: one beat put the Farmer's answer on the Stork's beak. "
                "Stage everyone who speaks."
            )
    if not speaks:
        hits = [w for w in _MOUTH_WORDS if w in picture]
        if hits:
            raise RuntimeError(
                f"Motion shows a mouth working ({hits}) in a shot where no one "
                "speaks. The audio here is narration describing the character, "
                "not the character talking — staging it shows the audience "
                "someone speaking before any voice is heard. Carry it with the "
                "eyes, head, posture and hands instead."
            )
    hits = [w for w in _TEXT_WORDS if w in whole]
    if hits:
        raise RuntimeError(f"Motion mentions on-screen text {hits}; captions are burned later.")
    # Quality, not correctness, so it yields on the last attempt like the
    # travel rule. A shot whose description contains "not" renders a little
    # worse; three rejections in a row raise and render nothing at all. One run
    # spent two attempts on this and answered the second with an extra
    # negation, which is exactly the case that would have killed it.
    hits = [n.strip() for n in _NEGATIONS if n in f" {picture} "] if strict else []
    if hits:
        raise RuntimeError(
            f"Negation {hits} in the picture description — there is no negative prompt "
            "here, so naming what to avoid makes it likelier. Say what happens instead."
        )

    _validate_blocking(beat, has_cast=has_cast)


def _validate_blocking(beat: MotionBeat, has_cast: bool = True) -> None:
    """Checks that only apply when the prompt owns the whole shot.

    Blocking is only worth having if it can be checked — that is the entire
    argument for a closed vocabulary over free prose.

    ``has_cast`` is False for an establishing shot with nobody in it. A scene
    planned with characters=[] — "One bright evening, as the sun was sinking
    over a glorious world" — has nothing to block and no letter to name, so
    demanding both is a rule the planner cannot satisfy at any temperature. It
    burned three retries and killed a run before this said so.
    """
    if not beat.blocking:
        if not has_cast:
            return
        raise RuntimeError(
            "blocking is required with no start image: nothing places the figures "
            "in frame unless you do."
        )
    handles = [f.handle for f in beat.blocking]
    if len(set(handles)) != len(handles):
        raise RuntimeError(f"Duplicate blocking handles {handles}; use A, B, C once each.")
    expected = [chr(ord("A") + i) for i in range(len(handles))]
    if handles != expected:
        raise RuntimeError(f"Blocking handles must be {expected} in order, got {handles}.")

    for fig in beat.blocking:
        if fig.position not in SCREEN_POSITIONS:
            raise RuntimeError(
                f"{fig.handle}: position {fig.position!r} is not one of "
                f"{', '.join(SCREEN_POSITIONS)}."
            )
        if fig.depth not in DEPTH_PLANES:
            raise RuntimeError(
                f"{fig.handle}: depth {fig.depth!r} is not one of {', '.join(DEPTH_PLANES)}."
            )
        if fig.elevation not in ELEVATIONS:
            raise RuntimeError(
                f"{fig.handle}: elevation {fig.elevation!r} is not one of "
                f"{', '.join(ELEVATIONS)}."
            )
        if not fig.facing:
            raise RuntimeError(
                f"{fig.handle}: facing is required — body direction and gaze are "
                "separate axes and a video model guesses both without it."
            )
        if fig.elevation != "ground-level" and not fig.anchor:
            raise RuntimeError(
                f"{fig.handle}: elevation {fig.elevation!r} with no anchor. Name "
                "what holds it up ('claws closed around a high branch') — height "
                "without a support renders a floating figure."
            )
        weak = [w.strip() for w in _WEAK_SPATIAL if w in f" {fig.anchor.lower()} "]
        if weak:
            raise RuntimeError(
                f"{fig.handle}: anchor uses {weak}, which cannot place a figure. "
                "Pin it to something physical ('one hand on the rope', "
                "'both feet on the soil')."
            )

    # Every letter used in the action must be defined, or it names nothing.
    import re

    used = set(re.findall(r"\b([A-C])\b", f"{beat.subject_motion} {beat.hold}"))
    # The ACTION specifically must bind to a handle — that is where a video model
    # decides who moves, and where the wrong character gets the wrong action.
    acting = set(re.findall(r"\b([A-C])\b", beat.subject_motion))
    unknown = sorted(used - beat.handles())
    if unknown:
        raise RuntimeError(
            f"The action refers to {unknown}, which {'is' if len(unknown) == 1 else 'are'} "
            "not in blocking. Every handle must be bound to a figure."
        )
    if not acting:
        raise RuntimeError(
            "subject_motion names no handle. Refer to figures by their letter "
            "('A turns toward B') — a letter is bound to a position the model can see, "
            "a name is not."
        )
    if not beat.shot:
        raise RuntimeError("shot is required with no start image (size and camera height).")
    if not beat.lighting:
        raise RuntimeError("lighting is required with no start image (direction and quality).")


def _clean(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()


def _stable_seed(project_dir: Path, scene_id: int) -> int:
    digest = hashlib.sha256(
        f"{Path(project_dir).name}|motion|{scene_id}".encode()
    ).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def _load_partial(project_dir: Path, scenes: list[Scene]) -> list[MotionBeat]:
    """Contiguous prefix of a checkpointed plan that still matches these scenes."""
    path = _partial_path(project_dir)
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    items = raw.get("beats") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []

    kept: list[MotionBeat] = []
    for i, item in enumerate(items):
        if i >= len(scenes):
            break
        try:
            beat = MotionBeat.model_validate(item)
        except Exception:
            break
        scene = scenes[i]
        # A checkpoint written against an older scene plan must not be stitched
        # into a new one — the windows (and so the clip lengths) have moved.
        if beat.scene_id != scene.id or abs(beat.start - float(scene.start)) > 0.05:
            break
        kept.append(beat)
    return kept


def _save_partial(project_dir: Path, beats: list[MotionBeat]) -> None:
    _partial_path(project_dir).write_text(
        json.dumps({"beats": [b.model_dump() for b in beats]}, indent=2) + "\n"
    )


def short_clips(plan: MotionPlan) -> list[tuple[int, float]]:
    """Beats whose clip is shorter than the window it has to cover.

    Every one of these is a frozen frame on screen for the difference. It can
    only happen when the beat is longer than the engine's hardware ceiling —
    which is now reachable, because beats follow the scene rather than being
    pre-split to fit the renderer.
    """
    out: list[tuple[int, float]] = []
    for beat in plan.beats:
        gap = (float(beat.end) - float(beat.start)) - float(beat.seconds)
        if gap > 0.05:
            out.append((beat.scene_id, gap))
    return out


def warn_short_clips(plan: MotionPlan) -> None:
    """Say it at plan time, not after the render, and name the way out."""
    short = short_clips(plan)
    if not short:
        return
    ceiling = clip_hardware_ceiling()
    worst = max(gap for _, gap in short)
    current_reporter().log(
        f"  WARNING: {len(short)} beat(s) are longer than one clip can cover "
        f"(worst {worst:.1f}s), so the assembler will hold a frozen frame for "
        f"the difference. The active engine cannot render past {ceiling}s. "
        "Lower scene_planner.max_hold_sec to that number so long beats are "
        "split into separate shots, or switch to an engine with no such "
        "limit (video.motion.engine: minimax)."
    )


def motion_render_estimate(plan: MotionPlan) -> str:
    """Human-readable budget line — the number people actually need up front.

    Priced per frame rather than per clip, because clip length now follows the
    scene: eleven long clips and fifteen short ones can be the same render, and
    a per-clip figure says otherwise.

    The rates are measured for local (86.8 min for a 73-frame clip at 1024x576)
    and extrapolated for remote from a published benchmark, so remote is
    labelled as an estimate rather than presented as one.
    """
    from content_machine.targets import active_target

    frames = sum(int(b.frames) for b in plan.beats)
    target = active_target()
    if target.remote:
        # 1344x768, 50 steps, scaled from the RTX 5090 baseline. Unverified.
        minutes = frames * 8.71 / 60.0
        note = "estimated"
    else:
        minutes = frames * (86.8 / 73.0)
        note = "measured"
    return (
        f"{len(plan.beats)} clips, {plan.total_seconds:.0f}s of video, "
        f"{frames} frames — roughly {minutes / 60:.1f} h on {target.name} ({note})"
    )
