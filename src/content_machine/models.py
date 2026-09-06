from __future__ import annotations


from pydantic import BaseModel, ConfigDict, Field


class WordTiming(BaseModel):
    word: str
    start: float
    end: float


class WhisperSegment(BaseModel):
    text: str
    start: float
    end: float
    words: list[WordTiming] = Field(default_factory=list)


class WhisperRaw(BaseModel):
    segments: list[WhisperSegment] = Field(default_factory=list)


class SentenceTiming(BaseModel):
    id: int
    text: str
    start: float
    end: float


class ScriptWordTiming(BaseModel):
    """One script token with Whisper-aligned (or proportional) wall-clock times."""

    index: int
    word: str  # normalized lowercase — used for cue matching
    start: float
    end: float
    sentence_id: int = 0
    surface: str = ""  # original casing for narration slices


class AlignedTiming(BaseModel):
    sentences: list[SentenceTiming] = Field(default_factory=list)
    # Script words in order — used to resolve scene display cues to timestamps.
    words: list[ScriptWordTiming] = Field(default_factory=list)
    # Full audio file duration (assemble timeline length). Falls back to last word/sentence end.
    total_duration: float = 0.0
    alignment_method: str = "whisper_sequence"


class Scene(BaseModel):
    id: int
    start: float
    end: float
    narration: str
    # Exact contiguous phrase from the script; picture cuts in when this is spoken.
    cue_text: str = ""
    sentence_ids: list[int] = Field(default_factory=list)
    characters: list[str] = Field(default_factory=list)
    location: str = ""
    action: str = ""
    camera: str = ""
    objects: list[str] = Field(default_factory=list)
    emotion: str = ""
    # Labeled 6-part still prompt for the ComfyUI stills backend.
    positive_prompt: str = ""


class SceneManifest(BaseModel):
    scenes: list[Scene] = Field(default_factory=list)
    characters: dict[str, str] = Field(default_factory=dict)
    style: str = "test_minimal"


class ImageJob(BaseModel):
    scene_id: int
    beat_id: int | None = None
    suffix: str = ""
    prompt: str
    seed: int | None = None
    filename: str
    start: float = 0.0
    end: float = 0.0
    reference_image: str | None = None
    reference_strength: float | None = None
    width: int | None = None
    height: int | None = None


class ImageManifestEntry(BaseModel):
    start: float
    end: float
    filename: str
    scene_id: int
    beat_id: int | None = None
    motion_mode: str = ""


class ImageManifest(BaseModel):
    motion_mode: str
    images: list[ImageManifestEntry] = Field(default_factory=list)


# Closed vocabularies. Blocking is only worth having if it can be checked, and
# free text cannot be: "somewhere on the left" is exactly the weak phrasing the
# whole technique exists to eliminate.
SCREEN_POSITIONS = ("screen-left", "screen-centre", "screen-right")
DEPTH_PLANES = ("foreground", "midground", "background")
# The third axis. Without it a figure "high up on a branch" was placed
# beside the one on the ground, because screen-left/centre/right and
# foreground/midground/background between them cannot say "above".
ELEVATIONS = ("ground-level", "raised", "high-above")


class FigureBlocking(BaseModel):
    """Where one figure stands, and which way it is pointed.

    ``handle`` is a stable non-visual name (A, B, C) used everywhere else in the
    prompt. Binding actions to a handle rather than to a character name is what
    stops a video model attaching the farmer's action to the stork: the handle is
    defined once, against a position the model can actually see.
    """

    handle: str
    character: str = ""
    position: str
    depth: str = "midground"
    # Horizontal and depth alone flatten the staging: a cock on a high branch
    # and a fox on the ground both came out standing side by side.
    elevation: str = "ground-level"
    # Body direction and eye direction are separate axes and routinely disagree.
    facing: str = ""
    gaze: str = ""
    # A physical anchor beats a proximity word: "one hand on the net's rope".
    anchor: str = ""

    def line(self) -> str:
        who = self.character or "the figure"
        # "positioned", not "stands": characters can be plural ("The Cranes")
        # and a number-agreement slip is noise in a prompt that is otherwise precise.
        height = {
            "raised": ", raised well above the ground",
            "high-above": ", high above the ground near the top of the frame",
        }.get(self.elevation, "")
        parts = [
            f"{self.handle} — {who}: positioned {self.position} "
            f"in the {self.depth}{height}"
        ]
        if self.facing:
            parts.append(f"body facing {self.facing}")
        if self.gaze:
            parts.append(f"gaze {self.gaze}")
        if self.anchor:
            parts.append(self.anchor)
        return ", ".join(parts) + "."


class MotionBeat(BaseModel):
    """One image-to-video clip: what moves, what the camera does, what holds.

    The start frame is the beat's still, so nothing here describes appearance —
    the picture already carries it. ``hold`` is the anti-drift field: naming what
    must not change is what stops diffusion redesigning a face mid-clip.
    """

    scene_id: int
    start: float
    end: float
    # Clip length actually generated, and its frame count (n % 8 == 1).
    seconds: float
    frames: int
    subject_motion: str = ""
    camera: str = ""
    hold: str = ""
    # The model samples audio jointly with the picture: name the continuous bed AND
    # the effects tied to the action, or the model invents its own score.
    ambience: str = ""
    effects: str = ""
    # Why this movement fits this beat (planning aid; never rendered).
    motion_reason: str = ""
    seed: int = 0

    # --- text-to-video only -------------------------------------------------
    # With no start frame the prompt owns the whole shot, so these carry what
    # the still used to decide. Empty on image-to-video beats, where the picture
    # already answers them.
    blocking: list[FigureBlocking] = Field(default_factory=list)
    shot: str = ""      # shot size and camera height
    lighting: str = ""  # direction and quality
    # The place this shot happens, named from story_bible.locations. Carried
    # from the scene so the render can hand the model that place's plate: a
    # background described in prose is re-invented every shot, which is how one
    # run cut between a forest and a street.
    location: str = ""
    # What is in this shot besides the cast and the permanent place: a mob on
    # the road, a cart, smoke, weather. The location plate holds what is always
    # there and `blocking` holds the lettered figures; everything else in frame
    # had nowhere to live, so a scene that described "a blurred silhouette of
    # an angry mob carrying clubs" rendered two men flinching at an empty road.
    world: str = ""
    # What is already true when this shot opens, carried from the shot before:
    # who is holding what, what is caught in what, what has already been done.
    # Without it every shot is planned in isolation and the model re-invents the
    # situation — a bird tangled in a net in one shot stands free in the next,
    # because nothing ever said it was still caught.
    continuity: str = ""

    def handles(self) -> set[str]:
        return {b.handle for b in self.blocking}



class MotionPlan(BaseModel):
    """Motion pass over an existing scene manifest — one beat per still."""

    fps: int = 24
    profile: str = ""
    beats: list[MotionBeat] = Field(default_factory=list)

    def by_scene(self) -> dict[int, MotionBeat]:
        return {b.scene_id: b for b in self.beats}

    @property
    def total_seconds(self) -> float:
        return sum(b.seconds for b in self.beats)


class BenchmarkEntry(BaseModel):
    # Strict so a producer passing unknown fields fails loudly instead of
    # silently recording empty entries.
    model_config = ConfigDict(extra="forbid")

    scene_id: int | None = None
    motion_mode: str = ""
    image_a_sec: float | None = None
    image_b_sec: float | None = None
    image_sec: float | None = None
    interp_sec: float | None = None
    notes: str = ""


class BenchmarkResults(BaseModel):
    entries: list[BenchmarkEntry] = Field(default_factory=list)
    runs: list[dict] = Field(default_factory=list)


class VideoTitlePlan(BaseModel):
    title: str


class VideoDescriptionPlan(BaseModel):
    """YouTube description body (plain text) plus optional hashtags."""

    description: str
    hashtags: list[str] = Field(default_factory=list)


class MusicCue(BaseModel):
    """One scored segment of the narration, or the end-card outro."""

    index: int
    start: float
    end: float
    # ACE-Step caption (`tags`). Must describe continuously dense but unobtrusive
    # music — "ambient"/"sparse" make the planner schedule literal silence.
    caption: str
    lyrics: str = "[Instrumental]"
    seed: int = 0
    # Why this cue fits this stretch of story (planning aid; never rendered).
    mood_reason: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class MusicPlan(BaseModel):
    """Scored cues for one video.

    ``bpm`` and ``keyscale`` are deliberately per-video rather than per-cue: cues
    are crossfaded into each other, and shared key/tempo is what makes those
    joins seamless without beat-matching.
    """

    bpm: int = 80
    keyscale: str = "D minor"
    cues: list[MusicCue] = Field(default_factory=list)
    outro: MusicCue | None = None

    def all_cues(self) -> list[MusicCue]:
        return [*self.cues, *([self.outro] if self.outro else [])]


class ThumbnailPlan(BaseModel):
    overlay_text: str
    image_prompt: str
    seed: int = 0
    # Why this overlay fits THIS script (planning aid; not rendered on the image).
    hook_reason: str = ""
    # Per-video treatment — what keeps thumbnails from all looking identical.
    # Defaults keep plans written before these fields were added loadable.
    shot_type: str = ""
    emotion: str = ""
    curiosity_gap: str = ""
    # LLM-authored art direction for the lettering: placement, scale, colour(s),
    # letterform, finish. The image model renders it as part of the composition,
    # so this is where thumbnail-to-thumbnail variety actually comes from.
    typography: str = ""
    # Only set on the optional Pillow compositing path (thumbnail.text_mode:
    # composite). Left unset in baked mode so the plan does not imply a fixed
    # colour/corner that nothing is actually using.
    text_color: str | None = None
    text_anchor: str | None = None
