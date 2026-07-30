from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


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
    # Labeled 6-part still prompt for ComfyUI (zimage / krea2).
    positive_prompt: str = ""
    # ComfyUI negative CLIP text for this scene still.
    negative_prompt: str = ""


class SceneManifest(BaseModel):
    scenes: list[Scene] = Field(default_factory=list)
    characters: dict[str, str] = Field(default_factory=dict)
    style: str = "test_minimal"


class KenBurnsSpec(BaseModel):
    zoom: float = 1.08
    pan_x: Literal["left_to_right", "right_to_left", "none"] = "left_to_right"
    pan_y: Literal["top_to_bottom", "bottom_to_top", "none"] = "none"
    speed: Literal["slow", "medium", "fast"] = "slow"


class FrameDescription(BaseModel):
    action: str
    camera: str = "medium shot, centered"


class KeyframeScene(BaseModel):
    scene_id: int
    duration: float
    start_frame: FrameDescription
    end_frame: FrameDescription
    motion_hint: str = ""


class KeyframeManifest(BaseModel):
    scenes: list[KeyframeScene] = Field(default_factory=list)


class MotionSpec(BaseModel):
    scene_id: int
    duration: float
    ken_burns: KenBurnsSpec | None = None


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
    negative_prompt: str | None = None
    width: int | None = None
    height: int | None = None


class FrameBeat(BaseModel):
    id: int
    scene_id: int
    start: float
    end: float
    action: str
    camera: str = "medium shot, centered"
    characters: list[str] = Field(default_factory=list)
    location: str = ""
    beat_type: Literal["anchor", "cutaway", "landing"] = "anchor"
    transition_hint: str = ""
    # ComfyUI negative CLIP text for this beat.
    negative_prompt: str = ""
    reuse_of: int | None = None
    image_filename: str | None = None


class FrameManifest(BaseModel):
    beats: list[FrameBeat] = Field(default_factory=list)
    style: str = "test_minimal"


class CharacterRef(BaseModel):
    name: str
    description: str
    locked_description: str = ""
    reference_prompt: str = ""
    seed: int = 0
    filename: str = ""
    image_path: str | None = None


class CharacterManifest(BaseModel):
    characters: list[CharacterRef] = Field(default_factory=list)
    style: str = "test_minimal"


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


class BenchmarkEntry(BaseModel):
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


class ThumbnailPlan(BaseModel):
    overlay_text: str
    image_prompt: str
    # Unused for turbo backends (ConditioningZeroOut); kept for JSON back-compat.
    negative_prompt: str = ""
    seed: int = 0
    # Why this overlay fits THIS script (planning aid; not rendered on the image).
    hook_reason: str = ""
