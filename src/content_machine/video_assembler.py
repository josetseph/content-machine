from __future__ import annotations

import subprocess
from pathlib import Path

from content_machine.audio_utils import find_ffmpeg, get_audio_duration
from content_machine.config import default_motion_mode, load_config
from content_machine.progress import current_reporter
from content_machine.prompt_builder import load_image_manifest
from content_machine.timing import format_time_range, resolve_image_png, scene_image_filename


def images_dir_for(project_dir: Path) -> Path:
    return project_dir / "images"


def assemble_video(
    project_dir: Path,
    motion_mode: str | None = None,
    output_name: str = "output.mp4",
    *,
    captions: bool | None = None,
) -> Path:
    from content_machine.captions import (
        build_captions,
        captions_ass_path,
        load_caption_settings,
    )
    from content_machine.models import ImageManifest, ImageManifestEntry, SceneManifest

    motion_mode = motion_mode or default_motion_mode()
    reporter = current_reporter()
    reporter.log(f"Assembling video ({motion_mode}) → {output_name}...")
    scenes = SceneManifest.model_validate_json(
        (project_dir / "scene_manifest.json").read_text()
    )
    audio = _find_audio(project_dir)
    audio_duration = get_audio_duration(audio)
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

    clips_dir = project_dir / "clips" / motion_mode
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
        )

    concat_list = clips_dir / "concat_list.txt"
    concat_list.write_text("".join(_concat_line(p) for p in segment_files))
    output = project_dir / output_name
    with reporter.indeterminate("Muxing full audio with ffmpeg"):
        # Segments share codec/size/fps/pixfmt, so concat stream-copies the video
        # (no second encode pass). Explicit -t locks length to the audio file so
        # narration is never truncated against a compacted video track.
        if burn_captions:
            bare = clips_dir / f"_bare_{output_name}"
            _run_ffmpeg(
                [
                    "ffmpeg", "-y",
                    "-f", "concat", "-safe", "0", "-i", str(concat_list),
                    "-i", str(audio),
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-t", str(audio_duration),
                    "-map", "0:v:0", "-map", "1:a:0",
                    str(bare),
                ]
            )
            if write_captions or not captions_ass_path(project_dir).exists():
                build_captions(project_dir, settings=cap_settings)
            ass = captions_ass_path(project_dir)
            if not ass.exists():
                raise FileNotFoundError(
                    f"Missing {ass} for burn-in. Run generate-captions first."
                )
            reporter.log(f"Burning captions from {ass.name}…")
            # Final-pass re-encode: ASS filter needs a decoded video stream.
            burn_filter = _caption_burn_vf(ass)
            if burn_filter is not None:
                _run_ffmpeg(
                    [
                        "ffmpeg", "-y",
                        "-i", str(bare),
                        "-vf", burn_filter,
                        "-c:v", "libx264",
                        "-pix_fmt", "yuv420p",
                        "-c:a", "copy",
                        str(output),
                    ]
                )
            else:
                # Homebrew ffmpeg bottles often omit libass → no ass/subtitles filters.
                srt = project_dir / "captions.srt"
                if write_captions or not srt.exists():
                    build_captions(project_dir, settings=cap_settings)
                if not srt.exists():
                    raise RuntimeError(
                        "Cannot burn captions: this ffmpeg build has no 'ass'/'subtitles' "
                        "filters (libass missing), and captions.srt is absent. "
                        "Install ffmpeg with libass, or run assemble with --no-captions."
                    )
                reporter.log(
                    "Warning: ffmpeg has no libass (ass/subtitles filters missing). "
                    "Muxing soft SRT subtitles instead of burning ASS. "
                    "For burned-in captions, install an ffmpeg build with libass."
                )
                _run_ffmpeg(
                    [
                        "ffmpeg", "-y",
                        "-i", str(bare),
                        "-i", str(srt),
                        "-c:v", "copy",
                        "-c:a", "copy",
                        "-c:s", "mov_text",
                        "-map", "0:v:0",
                        "-map", "0:a:0",
                        "-map", "1:0",
                        "-metadata:s:s:0", "language=eng",
                        str(output),
                    ]
                )
            bare.unlink(missing_ok=True)
        else:
            _run_ffmpeg(
                [
                    "ffmpeg", "-y",
                    "-f", "concat", "-safe", "0", "-i", str(concat_list),
                    "-i", str(audio),
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-t", str(audio_duration),
                    "-map", "0:v:0", "-map", "1:a:0",
                    str(output),
                ]
            )
            if write_captions:
                build_captions(project_dir, settings=cap_settings)
    reporter.log(f"Assembled {output}")
    return output


def _ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for use inside an ffmpeg filtergraph argument."""
    text = str(path.resolve())
    # ffmpeg filter escaping: \ : [ ] , ; ' =
    out: list[str] = []
    for ch in text:
        if ch in "\\:[]',;=":
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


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
) -> list[Path]:
    """Hold each still on the audio wall-clock from its cut-in until the next cut."""
    entries = sorted(manifest.images, key=lambda e: e.start)
    if not entries:
        raise RuntimeError("Image manifest has no entries")

    cut_ins: list[float] = []
    for i, entry in enumerate(entries):
        t = 0.0 if i == 0 else float(entry.start)
        if cut_ins and t < cut_ins[-1]:
            t = cut_ins[-1]
        cut_ins.append(t)

    windows: list[tuple[float, float, object]] = []
    for i, entry in enumerate(entries):
        start = cut_ins[i]
        end = cut_ins[i + 1] if i + 1 < len(cut_ins) else float(audio_duration)
        if end <= start:
            end = start + 0.1
        windows.append((start, end, entry))
    if windows:
        s, _, entry = windows[-1]
        windows[-1] = (s, max(s + 0.1, float(audio_duration)), entry)

    segment_files: list[Path] = []
    total = len(windows)
    for i, (start, end, entry) in enumerate(windows):
        # Integer frame counts from ABSOLUTE cut times, so per-segment rounding
        # never accumulates and later cuts stay on the audio wall-clock.
        frames = max(1, round(end * fps) - round(start * fps))
        img = resolve_image_png(img_dir, entry.filename)
        if not img.exists():
            hint = _manifest_mode_hint(img_dir.parent, motion_mode)
            raise FileNotFoundError(
                f"Missing image {img} for {format_time_range(start, end)}.{hint}"
            )
        current_reporter().update(
            completed=i + 1,
            total=total,
            description=(
                f"Encode · [{i + 1}/{total}] {entry.filename} "
                f"@ {start:.2f}–{end:.2f}s ({frames} frames)"
            ),
        )
        segment_files.append(
            _hold_image(img, frames, width, height, fps, clips_dir, i)
        )
    return segment_files


def _manifest_mode_hint(project_dir: Path, motion_mode: str) -> str:
    manifest_dir = project_dir / "image_manifests"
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
    from content_machine.transcribe import AUDIO_NAMES

    for name in AUDIO_NAMES:
        path = project_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No audio file in {project_dir}")


def _parse_resolution(res: str) -> tuple[int, int]:
    w, h = res.lower().split("x")
    return int(w), int(h)


def _run_ffmpeg(args: list[str]) -> None:
    ffmpeg = find_ffmpeg()
    cmd = [ffmpeg, *args[1:]] if args[0] == "ffmpeg" else args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr or result.stdout}")
