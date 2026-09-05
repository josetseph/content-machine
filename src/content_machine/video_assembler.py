from __future__ import annotations

import functools
import hashlib
import json
import subprocess
from pathlib import Path

from content_machine import paths
from content_machine.audio_utils import find_ffmpeg, get_audio_duration
from content_machine.config import default_motion_mode, load_config
from content_machine.progress import current_reporter
from content_machine.prompt_builder import load_image_manifest
from content_machine.timing import format_time_range, resolve_image_png, scene_image_filename


# video.motion_mode value that renders every beat as a generated clip.
MOTION_MOTION_MODE = "motion"

# Final audio track. Everything upstream carries whatever Qwen3-TTS produced —
# 24 kHz mono — and muxing that straight through yields a file plenty of players
# decode as silence, which is indistinguishable from "the video has no sound".
# YouTube wants 48 kHz stereo AAC, so normalize at the one place every assemble
# path passes through rather than trusting the source format.
AUDIO_ARGS = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]


def images_dir_for(project_dir: Path) -> Path:
    """Stills for the active profile — a 16:9 still is not a 9:16 still."""
    return paths.images_dir(project_dir)


def assemble_video(
    project_dir: Path,
    motion_mode: str | None = None,
    output_name: str | None = None,
    *,
    captions: bool | None = None,
) -> Path:
    from content_machine.captions import (
        build_captions,
        captions_ass_path,
        captions_srt_path,
        load_caption_settings,
    )
    from content_machine.models import ImageManifest, ImageManifestEntry, SceneManifest

    motion_mode = motion_mode or default_motion_mode()
    reporter = current_reporter()
    output = (project_dir / output_name) if output_name else paths.video(project_dir)
    reporter.log(f"Assembling video ({motion_mode}) → {output.name}...")
    scenes = SceneManifest.model_validate_json(
        (paths.scenes(project_dir)).read_text()
    )
    audio = _soundtrack_or_narration(project_dir)
    audio_duration = get_audio_duration(audio)
    end_card, end_card_seconds = _end_card_for(project_dir, audio)
    cfg = load_config()["video"]
    fps = cfg.get("fps", 24)
    width, height = _parse_resolution(cfg.get("resolution", "1920x1080"))
    cap_settings = load_caption_settings()
    # CLI ``captions=False`` (--no-captions) skips soft files + burn.
    # ``captions=True`` forces both. ``None`` follows config enabled/burn.
    if captions is False:
        write_captions = False
        burn_captions = False
    elif captions is True:
        write_captions = True
        burn_captions = True
    else:
        write_captions = cap_settings.enabled
        burn_captions = cap_settings.enabled and cap_settings.burn

    clips_dir = paths.segments_dir(project_dir) / motion_mode
    img_dir = images_dir_for(project_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)

    # Prefer scene_manifest wall-clock windows (cue-resolved). Fall back to image manifest.
    image_manifest = load_image_manifest(project_dir, motion_mode)
    if scenes.scenes:
        entries = [
            ImageManifestEntry(
                start=s.start,
                end=s.end,
                filename=scene_image_filename(s.id),
                scene_id=s.id,
                motion_mode=motion_mode,
            )
            for s in scenes.scenes
        ]
        timeline = ImageManifest(motion_mode=motion_mode, images=entries)
    elif image_manifest is not None and image_manifest.images:
        timeline = image_manifest
    else:
        raise FileNotFoundError(
            f"No scenes in scene_manifest.json and no image_manifests/{motion_mode}.json. "
            "Run plan-scenes and generate-images first."
        )

    if write_captions:
        # Build caption files up front: validates aligned_timing BEFORE the
        # expensive segment encode, and the burn/soft mux reads them below.
        build_captions(project_dir, settings=cap_settings)

    reporter.log(
        f"Building absolute timeline ({len(timeline.images)} stills, "
        f"audio {audio_duration:.1f}s)..."
    )
    with reporter.task(
        f"Encode clips ({len(timeline.images)} stills)",
        total=len(timeline.images),
    ):
        segment_files = _assemble_absolute_timeline(
            timeline,
            img_dir,
            clips_dir,
            width,
            height,
            fps,
            motion_mode,
            audio_duration,
            end_card=end_card,
            end_card_seconds=end_card_seconds,
            project_dir=project_dir,
        )

    concat_list = clips_dir / "concat_list.txt"
    concat_list.write_text("".join(_concat_line(p) for p in segment_files))

    # Base mux: concat stream-copies the video (segments share codec/size/fps/
    # pixfmt — no second encode pass). Explicit -t locks length to the audio
    # file so narration is never truncated against a compacted video track.
    base_cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-i", str(audio),
        *AUDIO_ARGS,
        "-t", str(audio_duration),
        "-map", "0:v:0", "-map", "1:a:0",
    ]

    burn_filter: str | None = None
    if burn_captions:
        ass = captions_ass_path(project_dir)
        burn_filter = _caption_burn_vf(ass)
        if burn_filter is not None:
            reporter.log(f"Burning captions from {ass.name}…")
            # Single pass: the concat demuxer feeds the ASS filter directly —
            # no intermediate file, same number of lossy generations. CRF 18
            # keeps the second x264 generation visually lossless.
            cmd = [
                *base_cmd,
                "-vf", burn_filter,
                "-c:v", "libx264", "-crf", "18",
                "-pix_fmt", "yuv420p",
                str(output),
            ]
            mode = "burn"
        else:
            # This ffmpeg has no libass. Render the captions with Pillow and
            # overlay an alpha track instead — still burned in, no dependency.
            overlay = _pillow_caption_overlay(
                project_dir,
                width=width,
                height=height,
                duration=audio_duration,
            )
            if overlay is not None:
                reporter.log(
                    f"Burning {overlay.cue_count} captions via Pillow overlay "
                    "(this ffmpeg has no libass)…"
                )
                # Built explicitly rather than sliced from base_cmd: every -i
                # must precede the output options, and overlay remaps video.
                cmd = [
                    "ffmpeg", "-y",
                    "-f", "concat", "-safe", "0", "-i", str(concat_list),
                    "-i", str(audio),
                    *overlay.input_args(),
                    "-filter_complex", overlay.filter_complex,
                    "-map", f"[{overlay.out_label}]", "-map", "1:a:0",
                    "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p",
                    *AUDIO_ARGS,
                    "-t", str(audio_duration),
                    str(output),
                ]
                mode = "burn-pillow"
            else:
                reporter.log(
                    "Warning: no libass and no caption cues to render. "
                    "Muxing soft SRT subtitles instead."
                )
                srt = captions_srt_path(project_dir)
                cmd = [
                    "ffmpeg", "-y",
                    "-f", "concat", "-safe", "0", "-i", str(concat_list),
                    "-i", str(audio),
                    "-i", str(srt),
                    "-c:v", "copy",
                    *AUDIO_ARGS,
                    "-c:s", "mov_text",
                    "-t", str(audio_duration),
                    "-map", "0:v:0", "-map", "1:a:0", "-map", "2:0",
                    "-metadata:s:s:0", "language=eng",
                    str(output),
                ]
                mode = "soft"
    else:
        cmd = [*base_cmd, "-c:v", "copy", str(output)]
        mode = "plain"

    signature = _assemble_signature(
        project_dir,
        mode=mode,
        concat_text=concat_list.read_text(),
        audio=audio,
        audio_duration=audio_duration,
        burn=burn_filter is not None,
    )
    meta = clips_dir / f"{output.name}.meta"
    if output.exists() and meta.exists() and meta.read_text() == signature:
        reporter.log(f"Skipping mux (unchanged): {output}")
        return output

    with reporter.indeterminate("Muxing full audio with ffmpeg"):
        _run_ffmpeg(cmd)
    meta.write_text(signature)
    reporter.log(f"Assembled {output}")
    return output


def _assemble_signature(
    project_dir: Path,
    *,
    mode: str,
    concat_text: str,
    audio: Path,
    audio_duration: float,
    burn: bool,
) -> str:
    """Cache key for the final mux — burning re-encodes the whole video, so a
    re-run with unchanged segments/captions/audio must be a no-op."""
    from content_machine.captions import captions_ass_path, captions_srt_path

    caption_file = (
        captions_ass_path(project_dir) if burn else captions_srt_path(project_dir)
    )
    cap_digest = ""
    if mode != "plain" and caption_file.exists():
        cap_digest = hashlib.sha256(caption_file.read_bytes()).hexdigest()[:16]
    payload = {
        "mode": mode,
        "audio_format": "/".join(AUDIO_ARGS),
        "concat": hashlib.sha256(concat_text.encode()).hexdigest()[:16],
        "captions": cap_digest,
        "audio": f"{audio.resolve()}:{audio.stat().st_mtime_ns}",
        "duration": round(float(audio_duration), 3),
    }
    return json.dumps(payload, sort_keys=True)


def _ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for use inside an ffmpeg filtergraph argument.

    Filter option values pass through TWO parsers: the option parser
    (specials ``\\ ' :``), then the filtergraph parser (``\\ ' [ ] , ; =``) —
    so option-level specials need double escaping. Single-level escaping
    breaks on any path containing ``'`` or ``:`` (e.g. O'Brien, C:\\...).
    """
    text = str(path.resolve())
    level1 = "".join("\\" + ch if ch in "\\':" else ch for ch in text)
    return "".join("\\" + ch if ch in "\\'[],;=" else ch for ch in level1)


@functools.lru_cache(maxsize=8)
def _ffmpeg_has_filter(name: str) -> bool:
    """True when this ffmpeg build registers the named video filter."""
    ffmpeg = find_ffmpeg()
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=False,
    )
    blob = (result.stdout or "") + (result.stderr or "")
    # Lines look like: `` ... ass  V->V       Render ASS subtitles... ``
    for line in blob.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == name:
            return True
    return False


def _pillow_caption_overlay(
    project_dir: Path, *, width: int, height: int, duration: float
):
    """Pillow-rendered caption overlay, for ffmpeg builds without libass."""
    from content_machine.caption_overlay import build_caption_overlay
    from content_machine.captions import build_cues, load_aligned_timing, load_caption_settings

    try:
        settings = load_caption_settings()
        cues = build_cues(load_aligned_timing(project_dir), settings)
        font_path = (
            ((load_config().get("video") or {}).get("captions") or {}).get("font_path")
        )
        return build_caption_overlay(
            project_dir,
            cues,
            width=width,
            height=height,
            duration=duration,
            settings=settings,
            font_path=font_path or None,
        )
    except Exception as exc:  # never fail assembly over captions
        current_reporter().log(f"  Caption overlay unavailable ({exc}); falling back to soft subs.")
        return None


def _caption_burn_vf(ass_path: Path) -> str | None:
    """Return an ASS burn-in ``-vf`` value, or None if libass filters are unavailable."""
    escaped = _ffmpeg_filter_path(ass_path)
    # Prefer ``filename=`` (ffmpeg 6+ option parsing); fall back to positional.
    if _ffmpeg_has_filter("ass"):
        return f"ass=filename={escaped}"
    if _ffmpeg_has_filter("subtitles"):
        return f"subtitles=filename={escaped}"
    return None


def _concat_line(path: Path) -> str:
    # ffmpeg concat-list quoting: close the quote, emit an escaped quote, reopen.
    escaped = str(path.resolve()).replace("'", "'\\''")
    return f"file '{escaped}'\n"


def _assemble_absolute_timeline(
    manifest,
    img_dir: Path,
    clips_dir: Path,
    width: int,
    height: int,
    fps: int,
    motion_mode: str,
    audio_duration: float,
    end_card: Path | None = None,
    end_card_seconds: float = 0.0,
    project_dir: Path | None = None,
) -> list[Path]:
    """Fill each beat's wall-clock window, from its cut-in until the next cut.

    In ``scene`` mode the window holds the beat's still. In ``motion`` mode it
    plays the beat's generated clip instead, and a still is only held when that
    clip is missing — motion is not a design option there, it is every beat, and
    ``_hold_image`` is failure recovery.

    ``end_card`` holds a final still (the captionless thumbnail plate) over the
    outro music, which plays after the last narrated word.
    """
    entries = sorted(manifest.images, key=lambda e: e.start)
    if not entries:
        raise RuntimeError("Image manifest has no entries")

    # Scenes own the narration; the end card owns the tail after it.
    narration_end = float(audio_duration)
    if end_card is not None and end_card_seconds > 0:
        narration_end = max(0.1, float(audio_duration) - float(end_card_seconds))

    cut_ins: list[float] = []
    for i, entry in enumerate(entries):
        t = 0.0 if i == 0 else float(entry.start)
        if cut_ins and t < cut_ins[-1]:
            t = cut_ins[-1]
        cut_ins.append(t)

    windows: list[tuple[float, float, object]] = []
    for i, entry in enumerate(entries):
        start = cut_ins[i]
        end = cut_ins[i + 1] if i + 1 < len(cut_ins) else narration_end
        if end <= start:
            end = start + 0.1
        windows.append((start, end, entry))
    if windows:
        s, _, entry = windows[-1]
        windows[-1] = (s, max(s + 0.1, narration_end), entry)

    segment_files: list[Path] = []
    total = len(windows)
    for i, (start, end, entry) in enumerate(windows):
        # Integer frame counts from ABSOLUTE cut times, so per-segment rounding
        # never accumulates and later cuts stay on the audio wall-clock.
        frames = max(1, round(end * fps) - round(start * fps))
        current_reporter().update(
            completed=i + 1,
            total=total,
            description=(
                f"Encode · [{i + 1}/{total}] {entry.filename} "
                f"@ {start:.2f}–{end:.2f}s ({frames} frames)"
            ),
        )
        clip = (
            _motion_clip_for(project_dir, entry, min_frames=frames)
            if motion_mode == MOTION_MOTION_MODE and project_dir is not None
            else None
        )
        if clip is not None:
            segment_files.append(
                _encode_clip(clip, frames, width, height, fps, clips_dir, i)
            )
            continue

        # The still is failure recovery, so it is only required when it is
        # actually needed. Demanding it up front breaks the flows that never
        # produce one: reference-to-video renders from character plates and a
        # prompt, so a run where every clip succeeded would still have died here
        # for want of a picture nothing was going to use.
        img = resolve_image_png(img_dir, entry.filename)
        if not img.exists():
            if motion_mode == MOTION_MOTION_MODE:
                raise FileNotFoundError(
                    f"Scene {entry.scene_id} has no clip and no still to hold for "
                    f"{format_time_range(start, end)}. The clip is what this beat "
                    "is supposed to be, so render it rather than substituting a "
                    f"frozen frame: content-machine generate-clips {project_dir}. "
                    "(A still would only be a fallback here, and this flow does "
                    "not produce one.)"
                )
            hint = _manifest_mode_hint(img_dir.parent, motion_mode)
            raise FileNotFoundError(
                f"Missing image {img} for {format_time_range(start, end)}.{hint}"
            )
        segment_files.append(
            _hold_image(img, frames, width, height, fps, clips_dir, i)
        )

    if end_card is not None and end_card_seconds > 0:
        if not end_card.exists():
            raise FileNotFoundError(
                f"Missing end card {end_card}. Run generate-thumbnail first."
            )
        frames = max(1, round(float(audio_duration) * fps) - round(narration_end * fps))
        current_reporter().log(
            f"  End card: {end_card.name} for {end_card_seconds:.0f}s over the outro"
        )
        segment_files.append(
            _hold_image(end_card, frames, width, height, fps, clips_dir, len(windows))
        )
    return segment_files


def _manifest_mode_hint(project_dir: Path, motion_mode: str) -> str:
    manifest_dir = paths.plan_dir(project_dir) / "images"
    if not manifest_dir.is_dir():
        return ""
    alt_modes = [
        p.stem for p in manifest_dir.glob("*.json") if p.stem != motion_mode
    ]
    if not alt_modes:
        return ""
    suggested = alt_modes[0]
    return (
        f" Images were likely generated with --motion-mode {suggested} "
        f"(found image_manifests/{suggested}.json). "
        f"Re-run assemble with --motion-mode {suggested}."
    )


def _motion_clip_for(project_dir: Path | None, entry, *, min_frames: int) -> Path | None:
    """The generated clip for this beat, or None to fall back to its still.

    A clip that never rendered (OOM, or a pass that came out as morph soup and
    was deleted) must not take the whole video down: the beat holds its still
    for that window instead, and says so.
    """
    from content_machine.video_client import clip_path

    if project_dir is None or entry.scene_id is None:
        return None
    clip = clip_path(project_dir, entry.scene_id)
    if not clip.exists() or clip.stat().st_size == 0:
        current_reporter().log(
            f"    scene {entry.scene_id}: no clip at {clip.name} — holding the "
            "still for this beat."
        )
        return None
    return clip


def _encode_clip(
    clip: Path,
    frames: int,
    width: int,
    height: int,
    fps: int,
    clips_dir: Path,
    seg_id: int,
) -> Path:
    """Fit one generated clip to its window, matching the still segments exactly.

    Segments are concatenated with a stream copy, so every one must share codec,
    size, fps and pixel format. ``tpad`` clones the final frame indefinitely and
    ``-frames:v`` cuts the result to length: an over-long clip is trimmed at the
    cut (invisible), and a beat whose window could not be split below the
    five-second ceiling freezes on its last frame rather than going black.
    """
    clips_dir.mkdir(parents=True, exist_ok=True)
    out = clips_dir / f"segment_{seg_id:04d}.mp4"
    meta = clips_dir / f"segment_{seg_id:04d}.meta"
    signature = (
        f"clip|{clip.resolve()}|{clip.stat().st_mtime_ns}|{frames}|"
        f"{width}x{height}|{fps}"
    )
    if out.exists() and meta.exists() and meta.read_text() == signature:
        return out
    filt = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps={fps},tpad=stop_mode=clone:stop=-1"
    )
    _run_ffmpeg(
        [
            "ffmpeg", "-y", "-i", str(clip),
            "-vf", filt, "-frames:v", str(frames),
            "-an",
            "-c:v", "libx264", "-crf", "18",
            "-pix_fmt", "yuv420p", str(out),
        ]
    )
    meta.write_text(signature)
    return out


def _hold_image(
    image: Path,
    frames: int,
    width: int,
    height: int,
    fps: int,
    clips_dir: Path,
    seg_id: int,
) -> Path:
    out = clips_dir / f"segment_{seg_id:04d}.mp4"
    meta = clips_dir / f"segment_{seg_id:04d}.meta"
    signature = (
        f"{image.resolve()}|{image.stat().st_mtime_ns}|{frames}|{width}x{height}|{fps}"
    )
    if out.exists() and meta.exists() and meta.read_text() == signature:
        return out
    filt = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )
    _run_ffmpeg(
        [
            "ffmpeg", "-y", "-loop", "1", "-i", str(image),
            "-vf", filt, "-r", str(fps), "-frames:v", str(frames),
            "-pix_fmt", "yuv420p", str(out),
        ]
    )
    meta.write_text(signature)
    return out


def _find_audio(project_dir: Path) -> Path:
    from content_machine.transcribe import AUDIO_SUFFIXES

    stem = paths.narration(project_dir)
    for suffix in AUDIO_SUFFIXES:
        path = stem.with_suffix(suffix)
        if path.exists():
            return path
    raise FileNotFoundError(f"No narration audio in {stem.parent}")


def _end_card_for(project_dir: Path, audio: Path) -> tuple[Path | None, float]:
    """Thumbnail plate + outro length, when a scored soundtrack is in play.

    Returns ``(None, 0.0)`` for projects with no music so nothing changes.
    """
    from content_machine.music_mixer import outro_seconds, soundtrack_path
    from content_machine.music_planner import load_music_plan
    from content_machine.profiles import active_profile
    from content_machine.thumbnail_generator import (
        renders_text_in_image,
        thumbnail_render_path,
    )

    if renders_text_in_image():
        # This function's whole premise is a plate with no words on it. In baked
        # mode the model draws the hook lettering into the art itself, so the
        # plate is not "the image the viewer clicked, minus the text" — it is
        # the thumbnail. One run ended a fable on twelve seconds of "I AM / AM
        # LOST!", a curiosity gap addressed to someone who has just heard the
        # whole story, with the word doubled by the renderer.
        current_reporter().log(
            "  The thumbnail plate has its lettering baked in, so it is a hook "
            "and not an ending — holding the last scene over the outro instead."
        )
        return None, 0.0
    if not active_profile().end_card:
        # Vertical profiles play to the last frame — a held plate reads as a
        # stall in a feed that autoscrolls.
        return None, 0.0
    if audio != soundtrack_path(project_dir):
        return None, 0.0
    try:
        tail = outro_seconds(load_music_plan(project_dir))
    except (FileNotFoundError, ValueError):
        return None, 0.0
    if tail <= 0:
        return None, 0.0
    plate = thumbnail_render_path(project_dir)
    if not plate.exists():
        current_reporter().log(
            f"  No {plate.name} for the end card — holding the last scene instead."
        )
        return None, 0.0
    return plate, tail


def _soundtrack_or_narration(project_dir: Path) -> Path:
    """Prefer the scored soundtrack (narration + ducked music + outro tail).

    Falls back to raw narration when music is disabled or not built, so the
    assembler works unchanged on projects with no music.
    """
    from content_machine.music_mixer import soundtrack_path

    mixed = soundtrack_path(project_dir)
    if mixed.exists():
        current_reporter().log(f"Using scored soundtrack: {mixed.name}")
        return mixed
    return _find_audio(project_dir)


def _parse_resolution(res: str) -> tuple[int, int]:
    w, h = res.lower().split("x")
    return int(w), int(h)


def _run_ffmpeg(args: list[str]) -> None:
    ffmpeg = find_ffmpeg()
    cmd = [ffmpeg, *args[1:]] if args[0] == "ffmpeg" else args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr or result.stdout}")
