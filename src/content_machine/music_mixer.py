"""Stitch scored cues into a soundtrack and duck it under the narration.

Output is ``{project}/soundtrack.flac`` — narration plus ducked music (plus the
generated clips' own foley, when there is any), extended by the outro tail.
``assemble_video`` uses it in place of the raw narration when it exists, so the
mixing lives here rather than in the assembler.

Ducking uses ``sidechaincompress`` keyed off the narration: the voice pushes the
music down whenever there is speech and it swells back in the gaps. A flat quiet
bed is the fallback, but it sounds dead in pauses and still smears words, because
speech and music share the same frequency range.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from content_machine import paths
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
    return paths.soundtrack(project_dir)


def _cfg() -> dict:
    return load_config().get("music") or {}


def outro_seconds(plan: MusicPlan) -> float:
    """The scored tail after the narration — zero when nothing will show it.

    The outro exists to play under the end card. A profile without one has
    nothing to put on screen for those seconds, and the assembler covers the
    gap by holding the last scene: `tpad=stop_mode=clone` freezes its final
    frame. On a 40 second vertical short that produced twelve seconds of still
    picture after the story had ended, under music still playing — which reads
    exactly as the video running on after everything else finished, because it
    is.

    So the tail is a property of both the plan and the shape being rendered.
    """
    from content_machine.profiles import active_profile

    if not active_profile().end_card:
        return 0.0
    return plan.outro.duration if plan.outro else 0.0


def _beats_with_dialogue(project_dir: Path, plan) -> set[int]:
    """Beats the script gives a character line, cue or no cue.

    Read from the dialogue spans rather than from the lip-sync cues, so a beat
    that failed to build a cue is still known to be a talking shot.
    """
    try:
        from content_machine.lipsync import dialogue_spans, spans_for_beat
    except ImportError:  # pragma: no cover - lipsync is optional
        return set()
    try:
        spans = [
            s for s in dialogue_spans(project_dir)
            if not s.speaker.lower().startswith("narrator")
        ]
    except (FileNotFoundError, ValueError):
        return set()
    if not spans:
        return set()
    found: set[int] = set()
    for beat in plan.beats:
        here = [
            s for s in spans_for_beat(beat, spans)
            if not s.speaker.lower().startswith("narrator")
        ]
        if here:
            found.add(beat.scene_id)
    return found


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
    work = paths.build_dir(project_dir) / "_work"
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


def sfx_enabled() -> bool:
    return bool(_cfg().get("sfx_enabled", True))


def sfx_bed_path(project_dir: Path) -> Path:
    return paths.sfx_bed(project_dir)


def build_sfx_bed(
    project_dir: Path,
    dest: Path,
    *,
    duration: float,
) -> Path | None:
    """Lay every generated clip's foley on the timeline at its own cut-in.

    The model samples audio jointly with the picture, so a clip's sound is already
    sub-frame accurate against its own frames — all this has to do is place each
    clip's track at the beat's start and leave it there. That accuracy is why
    there is no SFX library in this pipeline.

    Returns None when there is nothing to place (no motion plan, no clips, or
    clips that came back silent), so the caller mixes exactly as it did before.
    """
    from content_machine.audio_utils import extract_audio_track
    from content_machine.video_client import clip_path

    try:
        from content_machine.motion_planner import load_motion_plan

        plan = load_motion_plan(project_dir)
    except (FileNotFoundError, ValueError):
        return None

    # A lip-synced clip's audio is mostly the narration line it was matched to,
    # and that line is already on the timeline. Laying it under itself is an
    # echo, so those clips are left out — losing their foley, which is the
    # cheaper of the two mistakes.
    spoken: set[int] = set()
    try:
        from content_machine.lipsync import beat_has_voice

        spoken = {b.scene_id for b in plan.beats if beat_has_voice(project_dir, b.scene_id)}
    except ImportError:  # pragma: no cover - lipsync is optional
        pass

    # Any beat the script gives a character line, whether or not a lip-sync cue
    # was built for it. Exclusion used to follow the cue alone, so a beat whose
    # speaker failed to match its blocking got no reference audio, the model
    # invented its own delivery, and that invented voice went into the bed under
    # the narrator saying the same words. The script is the authority on who
    # speaks; the cue is only how we told the model about it.
    scripted = _beats_with_dialogue(project_dir, plan)

    work = dest.parent
    work.mkdir(parents=True, exist_ok=True)
    tracks: list[tuple[float, Path]] = []
    silent = 0
    talky = 0
    for beat in plan.beats:
        if beat.scene_id in spoken or beat.scene_id in scripted:
            if beat.scene_id not in spoken:
                talky += 1
            continue
        clip = clip_path(project_dir, beat.scene_id)
        if not clip.exists() or clip.stat().st_size == 0:
            continue
        track = extract_audio_track(clip, work / f"sfx_{beat.scene_id:04d}.flac")
        if track is None:
            silent += 1
            continue
        tracks.append((float(beat.start), track))

    reporter = current_reporter()
    if not tracks:
        return None
    if silent:
        reporter.log(f"    {silent} clip(s) came back with no audio track — skipped.")
    if spoken:
        reporter.log(
            f"    {len(spoken)} lip-synced clip(s) excluded — their audio is the "
            "narration line, which is already on the timeline."
        )
    if talky:
        reporter.log(
            f"    {talky} clip(s) excluded for carrying scripted dialogue without "
            "a lip-sync cue — whatever they say is the model's invention."
        )

    inputs: list[str] = []
    chains: list[str] = []
    labels: list[str] = []
    for i, (start, track) in enumerate(tracks):
        inputs += ["-i", str(track)]
        delay_ms = max(0, int(round(start * 1000)))
        # adelay wants one value per channel; ``all=1`` covers whatever it has.
        chains.append(f"[{i}:a]aresample=48000,adelay={delay_ms}:all=1[s{i}]")
        labels.append(f"[s{i}]")
    chains.append(
        f"{''.join(labels)}amix=inputs={len(tracks)}:"
        f"duration=longest:normalize=0[sfx]"
    )
    _run([
        "ffmpeg", "-y", *inputs,
        "-filter_complex", ";".join(chains),
        "-map", "[sfx]",
        "-t", f"{max(0.1, duration):.3f}", str(dest),
    ])
    reporter.log(f"    foley: {len(tracks)} clip tracks placed → {dest.name}")
    return dest


def build_soundtrack(
    project_dir: Path,
    plan: MusicPlan | None = None,
    force: bool = False,
) -> Path:
    """Narration + ducked music + clip foley + outro tail → soundtrack.flac."""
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
    sfx_gain = float(cfg.get("sfx_gain_db", -8.0))
    duck = bool(cfg.get("duck", True))
    narration_seconds = get_audio_duration(narration)
    tail = outro_seconds(plan)

    work = paths.build_dir(project_dir) / "_work"
    work.mkdir(parents=True, exist_ok=True)
    bed = build_music_bed(project_dir, plan, work / "bed.flac")
    sfx = (
        build_sfx_bed(project_dir, sfx_bed_path(project_dir), duration=narration_seconds)
        if sfx_enabled()
        else None
    )

    outro_src = cue_audio_path(project_dir, plan.outro.index) if plan.outro else None
    if outro_src and not outro_src.exists():
        raise FileNotFoundError(f"Missing rendered outro: {outro_src}")

    reporter.log(
        f"  Mixing soundtrack: {narration_seconds:.0f}s narration "
        f"+ {tail:.0f}s outro, bed {bed_gain:+.0f} dB"
        + (f", foley {sfx_gain:+.0f} dB" if sfx else "")
        + f", {'sidechain ducking' if duck else 'flat bed'}"
    )

    # Music and foley are summed into one bed BEFORE the sidechain, so the
    # narration ducks both with a single compressor — the clips' baked-in audio
    # becomes a track you can level, which is the whole objection to it.
    if sfx:
        pre = (
            f"[1:a]volume={bed_gain}dB[music];"
            f"[2:a]volume={sfx_gain}dB[foley];"
            f"[music][foley]amix=inputs=2:duration=longest:normalize=0,apad[bed];"
        )
    else:
        pre = f"[1:a]volume={bed_gain}dB,apad[bed];"

    # Body = narration length only. The outro is concatenated afterwards, so the
    # final soundtrack runs narration + tail exactly once.
    if duck:
        # sidechaincompress: the narration copy [sc] pushes the bed down whenever
        # there is speech, and it recovers in the gaps.
        filt = (
            f"{pre}"
            f"[0:a]asplit=2[voice_out][sc];"
            f"[bed][sc]sidechaincompress="
            f"threshold=0.03:ratio=8:attack=20:release=400:makeup=1[ducked];"
            f"[voice_out][ducked]amix=inputs=2:duration=first:normalize=0[mix]"
        )
    else:
        filt = f"{pre}[0:a][bed]amix=inputs=2:duration=first:normalize=0[mix]"

    body = work / "body.flac"
    _run([
        "ffmpeg", "-y", "-i", str(narration), "-i", str(bed),
        *(["-i", str(sfx)] if sfx else []),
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
