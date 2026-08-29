"""Burn captions without libass, by rendering them with Pillow.

Homebrew's ffmpeg bottle is sometimes built without libass, and on a pre-release
macOS the source-building taps fail too — which silently downgrades burn-in to
soft subtitles that most players never show.

Each cue is rendered to a transparent PNG and overlaid with
``enable='between(t,start,end)'``, so timing is exact to the frame. The concat
demuxer was tried first and rejected: it only honours the first image's
``duration`` directive, silently producing a track far shorter than the video.

One input and one overlay per cue, so this is bounded — beyond
``MAX_OVERLAY_CUES`` the caller falls back to soft subtitles rather than building
an unreasonable filter graph.

Preferred order lives in ``video_assembler``: use libass when the resolved ffmpeg
has it, fall back to here when it does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from content_machine import paths
from content_machine.captions import CaptionCue, CaptionSettings
from content_machine.progress import current_reporter

# Captions want a regular weight — bold body text at 48px reads as shouting.
_FONT_CANDIDATES: tuple[str, ...] = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

_TEXT = (255, 255, 255, 255)
_OUTLINE = (0, 0, 0, 255)
_OUTLINE_RATIO = 0.055

# One ffmpeg input + one overlay filter per cue. Generous, but past this a
# filter graph stops being a sensible way to do it.
MAX_OVERLAY_CUES = 250


@dataclass(frozen=True)
class CaptionOverlay:
    """Everything ``assemble_video`` needs to burn these captions."""

    pngs: list[Path]
    filter_complex: str
    out_label: str
    cue_count: int

    def input_args(self) -> list[str]:
        args: list[str] = []
        for png in self.pngs:
            args += ["-i", str(png)]
        return args


def resolve_caption_font(explicit: str | None = None) -> str:
    if explicit:
        if not Path(explicit).is_file():
            raise FileNotFoundError(f"Caption font not found: {explicit}")
        return explicit
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "No caption font found. Set video.captions.font_path to a .ttf file."
    )


def render_cue_png(
    text: str,
    size: tuple[int, int],
    settings: CaptionSettings,
    font: ImageFont.FreeTypeFont,
    dest: Path,
) -> Path:
    """One transparent frame with the cue drawn in the lower band."""
    width, height = size
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    lines = [ln for ln in text.replace("\\N", "\n").split("\n") if ln.strip()]
    if not lines:
        img.save(dest)
        return dest

    stroke = max(1, int(font.size * _OUTLINE_RATIO))
    widths, heights = [], []
    for line in lines:
        box = draw.textbbox((0, 0), line, font=font, stroke_width=stroke)
        widths.append(box[2] - box[0])
        heights.append(box[3] - box[1])
    line_h = max(heights)
    advance = int(line_h * 1.25)
    block_h = line_h + advance * (len(lines) - 1)

    # margin_v is measured from the bottom edge, matching ASS semantics.
    top = max(0, height - settings.margin_v - block_h)
    for i, line in enumerate(lines):
        draw.text(
            ((width - widths[i]) // 2, top + i * advance),
            line, font=font, fill=_TEXT,
            stroke_width=stroke, stroke_fill=_OUTLINE,
        )
    img.save(dest)
    return dest


def build_caption_overlay(
    project_dir: Path,
    cues: list[CaptionCue],
    *,
    width: int,
    height: int,
    duration: float,
    settings: CaptionSettings,
    font_path: str | None = None,
    first_input: int = 2,
) -> CaptionOverlay | None:
    """Render cue PNGs and the filtergraph that stamps them onto the video.

    ``first_input`` is the ffmpeg input index of the first caption PNG (the base
    video and audio occupy 0 and 1). Returns None when there is nothing to draw
    or there are too many cues to overlay.
    """
    usable = [
        c for c in sorted(cues, key=lambda c: c.start)
        if c.text.strip() and c.end > c.start and c.start < duration
    ]
    if not usable:
        return None

    reporter = current_reporter()
    if len(usable) > MAX_OVERLAY_CUES:
        reporter.log(
            f"  {len(usable)} caption cues exceeds the {MAX_OVERLAY_CUES}-cue overlay "
            "limit; falling back to soft subtitles."
        )
        return None

    work = paths.captions_overlay_dir(project_dir)
    work.mkdir(parents=True, exist_ok=True)

    # ASS sizes against PlayRes; scale to the real frame so a config tuned for
    # the libass path looks the same here.
    scale = height / max(1, settings.play_res_y)
    font = ImageFont.truetype(
        resolve_caption_font(font_path), max(8, int(settings.font_size * scale))
    )
    scaled = CaptionSettings(
        **{**settings.__dict__, "margin_v": int(settings.margin_v * scale)}
    )

    pngs: list[Path] = []
    steps: list[str] = []
    label = "0:v"
    for i, cue in enumerate(usable):
        pngs.append(
            render_cue_png(cue.text, (width, height), scaled, font, work / f"cue_{i:05d}.png")
        )
        end = min(float(cue.end), duration)
        nxt = f"c{i}"
        steps.append(
            f"[{label}][{first_input + i}:v]overlay=0:0:format=auto:"
            f"enable='between(t,{cue.start:.3f},{end:.3f})'[{nxt}]"
        )
        label = nxt

    return CaptionOverlay(
        pngs=pngs,
        filter_complex=";".join(steps),
        out_label=label,
        cue_count=len(usable),
    )
