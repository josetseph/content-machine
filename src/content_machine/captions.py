"""Build soft SRT/ASS captions from aligned_timing.json word clocks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from content_machine.config import load_config
from content_machine.models import AlignedTiming, ScriptWordTiming

CAPTIONS_SRT = "captions.srt"
CAPTIONS_ASS = "captions.ass"
ALIGNED_TIMING_PATH = "aligned_timing.json"

# Defaults match config/default.yaml video.captions
_DEFAULTS = {
    "max_chars_per_line": 42,
    "max_lines": 2,
    "max_cps": 17.0,
    "min_cue_seconds": 0.833,
    "gap_merge_seconds": 0.35,
    "font_name": "Arial",
    "font_size": 48,
    "margin_v": 80,
}


@dataclass(frozen=True)
class CaptionCue:
    start: float
    end: float
    text: str  # may include a single \\N for two-line ASS/SRT wrap


@dataclass(frozen=True)
class CaptionsArtifacts:
    srt_path: Path
    ass_path: Path
    cue_count: int


@dataclass(frozen=True)
class CaptionSettings:
    max_chars_per_line: int = 42
    max_lines: int = 2
    max_cps: float = 17.0
    min_cue_seconds: float = 0.833
    gap_merge_seconds: float = 0.35
    font_name: str = "Arial"
    font_size: int = 48
    margin_v: int = 80
    play_res_x: int = 1920
    play_res_y: int = 1080
    enabled: bool = True
    burn: bool = True


def captions_srt_path(project_dir: Path) -> Path:
    return Path(project_dir) / CAPTIONS_SRT


def captions_ass_path(project_dir: Path) -> Path:
    return Path(project_dir) / CAPTIONS_ASS


def load_caption_settings() -> CaptionSettings:
    video = load_config().get("video") or {}
    raw = video.get("captions") or {}
    width, height = _parse_resolution(str(video.get("resolution", "1920x1080")))
    return CaptionSettings(
        max_chars_per_line=int(raw.get("max_chars_per_line", _DEFAULTS["max_chars_per_line"])),
        max_lines=int(raw.get("max_lines", _DEFAULTS["max_lines"])),
        max_cps=float(raw.get("max_cps", _DEFAULTS["max_cps"])),
        min_cue_seconds=float(raw.get("min_cue_seconds", _DEFAULTS["min_cue_seconds"])),
        gap_merge_seconds=float(
            raw.get("gap_merge_seconds", _DEFAULTS["gap_merge_seconds"])
        ),
        font_name=str(raw.get("font_name", _DEFAULTS["font_name"])),
        font_size=int(raw.get("font_size", _DEFAULTS["font_size"])),
        margin_v=int(raw.get("margin_v", _DEFAULTS["margin_v"])),
        play_res_x=width,
        play_res_y=height,
        enabled=bool(raw.get("enabled", True)),
        burn=bool(raw.get("burn", True)),
    )


def _parse_resolution(res: str) -> tuple[int, int]:
    w, h = res.lower().split("x")
    return int(w), int(h)


def _word_display(w: ScriptWordTiming) -> str:
    surface = (w.surface or "").strip()
    return surface if surface else w.word


def _join_words(words: list[ScriptWordTiming]) -> str:
    return " ".join(_word_display(w) for w in words if _word_display(w))


def _wrap_text(text: str, max_chars: int, max_lines: int) -> str:
    """Hard-wrap to at most max_lines, preferring spaces. Uses \\N between lines."""
    text = " ".join(text.split())
    if not text:
        return ""
    if max_lines <= 1 or len(text) <= max_chars:
        return text

    # Greedy first line ≤ max_chars; remainder is second line (may exceed — caller
    # should have split earlier via CPL/CPS governors).
    if " " not in text:
        return text[:max_chars] + "\\N" + text[max_chars:] if len(text) > max_chars else text

    words = text.split(" ")
    line1: list[str] = []
    rest: list[str] = []
    for i, word in enumerate(words):
        candidate = " ".join(line1 + [word])
        if line1 and len(candidate) > max_chars:
            rest = words[i:]
            break
        line1.append(word)
    else:
        return text

    if not line1:
        # First word alone longer than max_chars — force split.
        w0 = words[0]
        return w0[:max_chars] + "\\N" + " ".join([w0[max_chars:]] + words[1:])

    line2 = " ".join(rest)
    if max_lines >= 2:
        return " ".join(line1) + "\\N" + line2
    return " ".join(line1 + rest)


def _plain_len(text: str) -> int:
    return len(text.replace("\\N", " "))


def _cue_ok(
    words: list[ScriptWordTiming],
    settings: CaptionSettings,
) -> bool:
    if not words:
        return False
    text = _join_words(words)
    if not text:
        return False
    # Atomic single-token cues always OK — cannot split further even if CPS is hot.
    if len(words) == 1:
        return True
    start = words[0].start
    end = max(words[-1].end, start)
    duration = max(end - start, 1e-6)
    wrapped = _wrap_text(text, settings.max_chars_per_line, settings.max_lines)
    lines = wrapped.split("\\N")
    if len(lines) > settings.max_lines:
        return False
    if any(len(line) > settings.max_chars_per_line for line in lines):
        # Allow a single over-long token line (unavoidable); reject multi-word overflow.
        if any(" " in line and len(line) > settings.max_chars_per_line for line in lines):
            return False
    if _plain_len(wrapped) / duration > settings.max_cps:
        return False
    return True


def build_cues(
    aligned: AlignedTiming,
    settings: CaptionSettings | None = None,
) -> list[CaptionCue]:
    """Chunk aligned words into caption cues using CPL / CPS / min-duration."""
    settings = settings or load_caption_settings()
    words = list(aligned.words)
    if not words:
        raise RuntimeError(
            "aligned_timing.json has no words — run align before generate-captions."
        )

    # First pass: greedy grow within sentence, then CPL/CPS limits.
    raw_groups: list[list[ScriptWordTiming]] = []
    i = 0
    n = len(words)
    while i < n:
        group = [words[i]]
        i += 1
        while i < n:
            candidate = group + [words[i]]
            # Prefer not to cross sentence boundaries once we have content.
            if (
                group
                and words[i].sentence_id != group[0].sentence_id
                and _cue_ok(group, settings)
            ):
                break
            if not _cue_ok(candidate, settings):
                break
            group = candidate
            i += 1
        raw_groups.append(group)

    # Merge trailing fragments shorter than min_cue_seconds into previous.
    merged: list[list[ScriptWordTiming]] = []
    for group in raw_groups:
        dur = max(group[-1].end - group[0].start, 0.0)
        if (
            merged
            and dur < settings.min_cue_seconds
            and group[0].sentence_id == merged[-1][0].sentence_id
        ):
            trial = merged[-1] + group
            # Only merge if the combined cue still roughly respects CPL (2 lines).
            text = _join_words(trial)
            wrapped = _wrap_text(
                text, settings.max_chars_per_line, settings.max_lines
            )
            lines = wrapped.split("\\N")
            if (
                len(lines) <= settings.max_lines
                and all(
                    len(line) <= settings.max_chars_per_line or " " not in line
                    for line in lines
                )
            ):
                merged[-1] = trial
                continue
        merged.append(group)

    cues: list[CaptionCue] = []
    for group in merged:
        text = _join_words(group)
        if not text:
            continue
        wrapped = _wrap_text(text, settings.max_chars_per_line, settings.max_lines)
        start = float(group[0].start)
        end = float(group[-1].end)
        if end <= start:
            end = start + settings.min_cue_seconds
        cues.append(CaptionCue(start=start, end=end, text=wrapped))

    return _apply_gap_policy(cues, settings)


def _apply_gap_policy(
    cues: list[CaptionCue],
    settings: CaptionSettings,
) -> list[CaptionCue]:
    """Extend short gaps; leave pauses ≥ gap_merge_seconds; never overlap."""
    if not cues:
        return []
    out: list[CaptionCue] = []
    for i, cue in enumerate(cues):
        start = cue.start
        end = cue.end
        if i + 1 < len(cues):
            nxt = cues[i + 1].start
            gap = nxt - end
            if 0 < gap < settings.gap_merge_seconds:
                end = nxt
            elif gap <= 0:
                # Overlap / touching — clamp end just before next (1ms).
                end = max(start + 0.001, nxt)
        if out and start < out[-1].end:
            start = out[-1].end
        if end <= start:
            end = start + 0.001
        out.append(CaptionCue(start=start, end=end, text=cue.text))
    return out


def format_srt_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    ms_total = int(round(seconds * 1000.0))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_ass_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    cs_total = int(round(seconds * 100.0))  # centiseconds
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _srt_text(text: str) -> str:
    return text.replace("\\N", "\n")


def _ass_escape(text: str) -> str:
    # Keep \\N as line break; escape braces that would start override tags.
    return text.replace("{", "(").replace("}", ")")


def render_srt(cues: list[CaptionCue]) -> str:
    blocks: list[str] = []
    for i, cue in enumerate(cues, start=1):
        blocks.append(
            f"{i}\n"
            f"{format_srt_timestamp(cue.start)} --> {format_srt_timestamp(cue.end)}\n"
            f"{_srt_text(cue.text)}\n"
        )
    return "\n".join(blocks).rstrip() + "\n"


def render_ass(cues: list[CaptionCue], settings: CaptionSettings) -> str:
    # ASS colour is &HAABBGGRR — white primary, black outline.
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {settings.play_res_x}\n"
        f"PlayResY: {settings.play_res_y}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{settings.font_name},{settings.font_size},"
        "&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        f"0,0,0,0,100,100,0,0,1,3,1,2,40,40,{settings.margin_v},1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n"
    )
    lines = [
        "Dialogue: 0,"
        f"{format_ass_timestamp(cue.start)},{format_ass_timestamp(cue.end)},"
        f"Default,,0,0,0,,{_ass_escape(cue.text)}"
        for cue in cues
    ]
    return header + "\n".join(lines) + "\n"


def load_aligned_timing(project_dir: Path) -> AlignedTiming:
    path = Path(project_dir) / ALIGNED_TIMING_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: content-machine align {project_dir}"
        )
    aligned = AlignedTiming.model_validate_json(path.read_text(encoding="utf-8"))
    if not aligned.words:
        raise RuntimeError(
            f"{path} has no word timings. Re-run align before generate-captions."
        )
    return aligned


def build_captions(
    project_dir: Path,
    *,
    settings: CaptionSettings | None = None,
) -> CaptionsArtifacts:
    """Write captions.srt and captions.ass from aligned_timing.json."""
    project_dir = Path(project_dir)
    settings = settings or load_caption_settings()
    aligned = load_aligned_timing(project_dir)
    cues = build_cues(aligned, settings)

    srt_path = captions_srt_path(project_dir)
    ass_path = captions_ass_path(project_dir)
    srt_path.write_text(render_srt(cues), encoding="utf-8")
    ass_path.write_text(render_ass(cues, settings), encoding="utf-8")
    print(
        f"Wrote captions → {srt_path.name}, {ass_path.name} ({len(cues)} cues)",
        flush=True,
    )
    return CaptionsArtifacts(
        srt_path=srt_path, ass_path=ass_path, cue_count=len(cues)
    )


def captions_config_snapshot() -> dict[str, Any]:
    s = load_caption_settings()
    return {
        "enabled": s.enabled,
        "burn": s.burn,
        "max_chars_per_line": s.max_chars_per_line,
        "max_lines": s.max_lines,
        "max_cps": s.max_cps,
        "min_cue_seconds": s.min_cue_seconds,
        "gap_merge_seconds": s.gap_merge_seconds,
    }
