"""Stitch scored cues into a soundtrack and duck it under the narration.

Output is ``{project}/soundtrack.flac`` — narration plus ducked music, extended
by the outro tail. ``assemble_video`` uses it in place of the raw narration when
it exists, so the mixing lives here rather than in the assembler.

Ducking uses ``sidechaincompress`` keyed off the narration: the voice pushes the
music down whenever there is speech and it swells back in the gaps. A flat quiet
bed is the fallback, but it sounds dead in pauses and still smears words, because
speech and music share the same frequency range.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from content_machine.audio_utils import find_ffmpeg, get_audio_duration
from content_machine.config import load_config
from content_machine.models import MusicPlan
from content_machine.music_client import cue_audio_path
from content_machine.progress import current_reporter

SOUNDTRACK_NAME = "soundtrack.flac"

# Crossfade between adjacent cues. Long enough to hide the join, short enough
# not to blur two moods together.
_CROSSFADE_SECONDS = 3.0


def soundtrack_path(project_dir: Path) -> Path:
    return Path(project_dir) / SOUNDTRACK_NAME


def _cfg() -> dict:
    return load_config().get("music") or {}


def outro_seconds(plan: MusicPlan) -> float:
    return plan.outro.duration if plan.outro else 0.0


def _run(args: list[str]) -> None:
    ffmpeg = find_ffmpeg()
    cmd = [ffmpeg, *args[1:]] if args[0] == "ffmpeg" else args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr or result.stdout}")


def _trim_to(src: Path, dest: Path, seconds: float) -> Path:
    """Trim (or loop-extend) one cue to exactly ``seconds``.

    Cues routinely come back shorter than requested — the duration is a container
    the model fills as it likes — so a short cue is looped with a crossfade rather
    than leaving a hole.
    """
    have = get_audio_duration(src)
    if have >= seconds - 0.05:
        _run(["ffmpeg", "-y", "-i", str(src), "-t", f"{seconds:.3f}", str(dest)])
        return dest

    # aloop on the decoded stream, then cut to length. Crossfading a loop point
    # avoids the click a hard wrap would leave.
    reps = int(seconds / max(have, 0.1)) + 2
    _run([
        "ffmpeg", "-y", "-stream_loop", str(reps), "-i", str(src),
        "-af", "afade=t=in:st=0:d=0.05",
        "-t", f"{seconds:.3f}", str(dest),
    ])
    return dest


def build_music_bed(project_dir: Path, plan: MusicPlan, dest: Path) -> Path:
    """Concatenate narration cues into one continuous bed with crossfades."""
    reporter = current_reporter()
    work = Path(project_dir) / "music" / "_work"
    work.mkdir(parents=True, exist_ok=True)

    trimmed: list[Path] = []
    for cue in plan.cues:
        src = cue_audio_path(project_dir, cue.index)
        if not src.exists():
            raise FileNotFoundError(f"Missing rendered cue: {src}")
        # Overlap by the crossfade so the join does not shorten the timeline.
        want = cue.duration + (_CROSSFADE_SECONDS if cue is not plan.cues[-1] else 0.0)
        trimmed.append(_trim_to(src, work / f"trim_{cue.index:03d}.flac", want))

    if len(trimmed) == 1:
        _run(["ffmpeg", "-y", "-i", str(trimmed[0]), str(dest)])
        return dest

    # Chain acrossfade pairwise; shared key/tempo across cues is what makes
    # these joins sound intentional rather than like a cut.
    current = trimmed[0]
    for i, nxt in enumerate(trimmed[1:], start=1):
        out = work / f"mix_{i:03d}.flac"
        _run([
            "ffmpeg", "-y", "-i", str(current), "-i", str(nxt),
            "-filter_complex",
            f"[0][1]acrossfade=d={_CROSSFADE_SECONDS}:c1=tri:c2=tri",
            str(out),
        ])
        current = out
    _run(["ffmpeg", "-y", "-i", str(current), str(dest)])
    reporter.log(f"    bed: {len(trimmed)} cues crossfaded → {get_audio_duration(dest):.1f}s")
    return dest


def build_soundtrack(
    project_dir: Path,
    plan: MusicPlan | None = None,
    force: bool = False,
) -> Path:
    """Narration + ducked music + outro tail → soundtrack.flac."""
    from content_machine.music_planner import load_music_plan
    from content_machine.video_assembler import _find_audio

    project_dir = Path(project_dir)
    plan = plan or load_music_plan(project_dir)
    dest = soundtrack_path(project_dir)
    narration = _find_audio(project_dir)

    if dest.exists() and not force:
        current_reporter().log(f"  Soundtrack exists — skipping ({dest.name}).")
        return dest

    reporter = current_reporter()
    cfg = _cfg()
    bed_gain = float(cfg.get("bed_gain_db", -20.0))
    duck = bool(cfg.get("duck", True))
    narration_seconds = get_audio_duration(narration)
    tail = outro_seconds(plan)

    work = project_dir / "music" / "_work"
    work.mkdir(parents=True, exist_ok=True)
    bed = build_music_bed(project_dir, plan, work / "bed.flac")

    outro_src = cue_audio_path(project_dir, plan.outro.index) if plan.outro else None
    if outro_src and not outro_src.exists():
        raise FileNotFoundError(f"Missing rendered outro: {outro_src}")

    reporter.log(
        f"  Mixing soundtrack: {narration_seconds:.0f}s narration "
        f"+ {tail:.0f}s outro, bed {bed_gain:+.0f} dB, "
        f"{'sidechain ducking' if duck else 'flat bed'}"
    )

    # Body = narration length only. The outro is concatenated afterwards, so the
    # final soundtrack runs narration + tail exactly once.
    if duck:
        # sidechaincompress: the narration copy [sc] pushes the bed down whenever
        # there is speech, and it recovers in the gaps.
        filt = (
            f"[1:a]volume={bed_gain}dB,apad[bed];"
            f"[0:a]asplit=2[voice_out][sc];"
            f"[bed][sc]sidechaincompress="
            f"threshold=0.03:ratio=8:attack=20:release=400:makeup=1[ducked];"
            f"[voice_out][ducked]amix=inputs=2:duration=first:normalize=0[mix]"
        )
    else:
        filt = (
            f"[1:a]volume={bed_gain}dB,apad[bed];"
            f"[0:a][bed]amix=inputs=2:duration=first:normalize=0[mix]"
        )

    body = work / "body.flac"
    _run([
        "ffmpeg", "-y", "-i", str(narration), "-i", str(bed),
        "-filter_complex", filt, "-map", "[mix]",
        "-t", f"{narration_seconds:.3f}", str(body),
    ])

    if outro_src is None:
        body.replace(dest)
    else:
        # The outro plays over the end card, after narration — it is not ducked.
        outro = _trim_to(outro_src, work / "outro.flac", tail)
        _run([
            "ffmpeg", "-y", "-i", str(body), "-i", str(outro),
            "-filter_complex",
            f"[1]afade=t=in:st=0:d=1.5,afade=t=out:st={max(0.0, tail - 2.0):.2f}:d=2[o];"
            f"[0][o]concat=n=2:v=0:a=1[out]",
            "-map", "[out]", str(dest),
        ])

    reporter.log(f"  Soundtrack → {dest.name} ({get_audio_duration(dest):.1f}s)")
    return dest
