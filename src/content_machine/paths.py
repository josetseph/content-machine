"""Every path inside a project, in one place.

Nothing else in the codebase joins a project directory to a filename. That rule
is the whole point: paths were being built inline in two dozen modules, which is
how a project ends up with thirty-six entries at its root, plans scattered among
outputs, and scratch files that nobody dares delete because it is not obvious
which of them are load-bearing.

The layout groups by *role*, not by which stage produced a file:

    script.txt  style_brief.txt   what you actually edit
    plan/       everything planned — editable, cheap to rebuild
    audio/      narration and the timing derived from it
    render/     generated media, expensive, profile-scoped where it matters
    build/      assembly working files
    out/        deliverables only
    .cache/     ComfyUI scratch and cut voice tracks — disposable
    logs/

Two things are deliberate. **Profile scoping happens in one place**: under
``render/`` and ``build/``, rather than the old mix where images and clips
scoped themselves internally while captions and the soundtrack did not — which
meant a shorts run quietly overwrote the landscape captions. And **``.cache/``
is disposable by construction**, so "can I delete this?" has an answer that does
not require reading the pipeline.

Plates sit at ``render/plates/`` rather than under a profile: a plate answers who
a character is, not how a shot is framed, so one serves every profile.
"""

from __future__ import annotations

from pathlib import Path

# --- roots -----------------------------------------------------------------


def project(project_dir: Path | str) -> Path:
    return Path(project_dir)


def _profile_name(profile: str | None = None) -> str:
    if profile:
        return profile
    from content_machine.profiles import active_profile

    return active_profile().name


# --- inputs ----------------------------------------------------------------


def script(p: Path | str) -> Path:
    """The narration source. The one file a project cannot do without."""
    return project(p) / "script.txt"


def style_brief(p: Path | str) -> Path:
    return project(p) / "style_brief.txt"


def profile_file(p: Path | str) -> Path:
    """Which output shape this project was last bound to."""
    return project(p) / "profile.txt"


# --- plan ------------------------------------------------------------------


def plan_dir(p: Path | str) -> Path:
    return project(p) / "plan"


# plan/ is grouped by the stage that writes each file. Flat, it was eleven loose
# files in which the narrative spine, the shot list, the soundtrack cue sheet and
# the YouTube metadata all looked alike — and the two you actually hand-edit
# (style, characters) sat in the middle of nine you never touch. Those two stay
# at the top for that reason; everything read by one stage lives under it.


def story_dir(p: Path | str) -> Path:
    """The narrative spine: what happens, who says it, and when."""
    return plan_dir(p) / "story"


def shots_dir(p: Path | str) -> Path:
    """How the spine is filmed."""
    return plan_dir(p) / "shots"


def sound_dir(p: Path | str) -> Path:
    """What is heard under it."""
    return plan_dir(p) / "sound"


def publish_dir(p: Path | str) -> Path:
    """What YouTube is told. Nothing downstream of the render reads these."""
    return plan_dir(p) / "publish"


def style(p: Path | str) -> Path:
    return plan_dir(p) / "style.yaml"


def story_bible(p: Path | str) -> Path:
    return story_dir(p) / "bible.json"


def scenes(p: Path | str) -> Path:
    return story_dir(p) / "scenes.json"


def dialogue(p: Path | str) -> Path:
    return story_dir(p) / "dialogue.json"


def cues(p: Path | str) -> Path:
    return story_dir(p) / "cues.json"


def motion_plan(p: Path | str) -> Path:
    return shots_dir(p) / "motion.json"


def motion_plan_partial(p: Path | str) -> Path:
    return shots_dir(p) / "motion.partial.json"


def music_plan(p: Path | str) -> Path:
    return sound_dir(p) / "music.json"


def thumbnail_plan(p: Path | str, profile: str | None = None) -> Path:
    """Per profile, unlike the story plans.

    A scene plan is one description rendered at whatever shape is asked for. A
    thumbnail is not: its composition, and the corner its lettering sits in, are
    chosen for one frame. The shorts plan said "vertical 9:16" in its own text,
    so rendering it at 1920x1080 would compose for a frame that is not there.
    """
    return publish_dir(p) / f"thumbnail.{_profile_name(profile)}.json"


def title_json(p: Path | str) -> Path:
    return publish_dir(p) / "title.json"


def title_text(p: Path | str) -> Path:
    return publish_dir(p) / "title.txt"


def description_json(p: Path | str) -> Path:
    return publish_dir(p) / "description.json"


def description_text(p: Path | str) -> Path:
    return publish_dir(p) / "description.txt"


def characters_dir(p: Path | str) -> Path:
    return plan_dir(p) / "characters"


def character(p: Path | str, slug: str) -> Path:
    return characters_dir(p) / f"{slug}.yaml"


def image_manifest(p: Path | str, motion_mode: str) -> Path:
    return shots_dir(p) / "images" / f"{motion_mode}.json"


# --- audio -----------------------------------------------------------------


def audio_dir(p: Path | str) -> Path:
    return project(p) / "audio"


def narration(p: Path | str) -> Path:
    return audio_dir(p) / "narration.mp3"


def turns(p: Path | str) -> Path:
    """Exact per-turn boundaries, written when the narration was synthesised."""
    return audio_dir(p) / "turns.json"


def aligned(p: Path | str) -> Path:
    return audio_dir(p) / "aligned.json"


def whisper_raw(p: Path | str) -> Path:
    return audio_dir(p) / "whisper_raw.json"


def spoken_script(p: Path | str) -> Path:
    """Punctuation-restored script, as it was actually spoken."""
    return audio_dir(p) / "spoken.txt"


def voices_dir(p: Path | str) -> Path:
    return audio_dir(p) / "voices"


def booknlp_dir(p: Path | str) -> Path:
    return audio_dir(p) / "booknlp"


# --- render ----------------------------------------------------------------


def render_dir(p: Path | str) -> Path:
    return project(p) / "render"


def plates_dir(p: Path | str) -> Path:
    """Character plates: identity, not composition, so not profile-scoped."""
    return render_dir(p) / "plates"


def plate(p: Path | str, slug: str) -> Path:
    return plates_dir(p) / f"{slug}.png"


def plates_manifest(p: Path | str) -> Path:
    return plates_dir(p) / "plates.json"


def music_dir(p: Path | str) -> Path:
    """Scored cues. Not profile-scoped: the same score serves both shapes."""
    return render_dir(p) / "music"


def profile_render_dir(p: Path | str, profile: str | None = None) -> Path:
    return render_dir(p) / _profile_name(profile)


def images_dir(p: Path | str, profile: str | None = None) -> Path:
    return profile_render_dir(p, profile) / "images"


def clips_dir(p: Path | str, profile: str | None = None) -> Path:
    return profile_render_dir(p, profile) / "clips"


def clip(p: Path | str, scene_id: int, profile: str | None = None) -> Path:
    return clips_dir(p, profile) / f"clip_{int(scene_id):04d}.mp4"


def clip_meta(p: Path | str, scene_id: int, profile: str | None = None) -> Path:
    return clips_dir(p, profile) / f"clip_{int(scene_id):04d}.meta"


def thumbnail(p: Path | str, profile: str | None = None) -> Path:
    return profile_render_dir(p, profile) / "thumbnail.png"


def thumbnail_raw(p: Path | str, profile: str | None = None) -> Path:
    return profile_render_dir(p, profile) / "thumbnail_raw.png"


# --- build -----------------------------------------------------------------


def build_dir(p: Path | str, profile: str | None = None) -> Path:
    return project(p) / "build" / _profile_name(profile)


def segments_dir(p: Path | str, profile: str | None = None) -> Path:
    """Per-beat encoded segments, concatenated into the finished video."""
    return build_dir(p, profile) / "segments"


def captions_srt(p: Path | str, profile: str | None = None) -> Path:
    return build_dir(p, profile) / "captions.srt"


def captions_ass(p: Path | str, profile: str | None = None) -> Path:
    return build_dir(p, profile) / "captions.ass"


def captions_overlay_dir(p: Path | str, profile: str | None = None) -> Path:
    return build_dir(p, profile) / "captions_overlay"


def soundtrack(p: Path | str, profile: str | None = None) -> Path:
    return build_dir(p, profile) / "soundtrack.flac"


def sfx_bed(p: Path | str, profile: str | None = None) -> Path:
    return build_dir(p, profile) / "sfx_bed.flac"


# --- out -------------------------------------------------------------------


def out_dir(p: Path | str) -> Path:
    return project(p) / "out"


def video(p: Path | str, profile: str | None = None) -> Path:
    """The deliverable. Named by profile so both shapes coexist."""
    return out_dir(p) / f"{_profile_name(profile)}.mp4"


def upload_result(p: Path | str) -> Path:
    return out_dir(p) / "upload.json"


# --- cache (disposable) ----------------------------------------------------


def cache_dir(p: Path | str) -> Path:
    """Everything here can be deleted at any time and will be rebuilt.

    That guarantee is the reason it is one directory rather than several: the
    old layout scattered ComfyUI scratch across comfy/, clips/ and lipsync/, and
    "is this safe to remove?" needed a reading of the pipeline to answer.
    """
    return project(p) / ".cache"


def conditionings_dir(p: Path | str) -> Path:
    return cache_dir(p) / "conditionings"


def latents_dir(p: Path | str) -> Path:
    return cache_dir(p) / "latents"


def motion_cache_dir(p: Path | str, profile: str | None = None) -> Path:
    """Conditionings for clips — profile-scoped, since render size is signed."""
    return cache_dir(p) / "motion" / _profile_name(profile)


def lipsync_dir(p: Path | str) -> Path:
    return cache_dir(p) / "lipsync"


def voice_track(p: Path | str, scene_id: int, handle: str = "") -> Path:
    stem = f"voice_{int(scene_id):04d}"
    if handle:
        stem = f"{stem}_{handle.lower()}"
    return lipsync_dir(p) / f"{stem}.wav"


# --- logs ------------------------------------------------------------------


def logs_dir(p: Path | str) -> Path:
    return project(p) / "logs"


def benchmark_results(p: Path | str) -> Path:
    return logs_dir(p) / "benchmark_results.json"


# --- migration -------------------------------------------------------------
#
# The old layout put thirty-six entries at a project's root. Moving is cheap and
# reversible; leaving both layouts readable forever is not, because every path
# would need two answers and the second one would rot.

def _profiles() -> list[str]:
    from content_machine.profiles import list_profiles

    return [p.name for p in list_profiles()]


def _recorded_profile(root: Path) -> str:
    """The profile this project was bound to, from profile.txt. "" if unset."""
    try:
        name = profile_file(root).read_text().strip().lower()
    except OSError:
        return ""
    return name if name in _profiles() else ""


def migration_moves(p: Path | str) -> list[tuple[Path, Path]]:
    """(source, destination) for everything an old project has in the old place.

    Computed rather than applied, so the move can be shown before it happens and
    tested without touching a disk.
    """
    root = project(p)
    moves: list[tuple[Path, Path]] = [
        (root / "style.yaml", style(root)),
        (root / "story_bible.json", story_bible(root)),
        (root / "scene_manifest.json", scenes(root)),
        (root / "motion_plan.json", motion_plan(root)),
        (root / "motion_plan.partial.json", motion_plan_partial(root)),
        (root / "music_plan.json", music_plan(root)),
        (root / "thumbnail_plan.json", thumbnail_plan(root)),
        (root / "dialogue_script.json", dialogue(root)),
        (root / "cue_plan.json", cues(root)),
        (root / "title.json", title_json(root)),
        (root / "title.txt", title_text(root)),
        (root / "description.json", description_json(root)),
        (root / "description.txt", description_text(root)),
        (root / "audio.mp3", narration(root)),
        (root / "turns.json", turns(root)),
        (root / "aligned_timing.json", aligned(root)),
        (root / "whisper_raw.json", whisper_raw(root)),
        (root / "script.spoken.txt", spoken_script(root)),
        (root / "voices", voices_dir(root)),
        (root / "booknlp", booknlp_dir(root)),
        (root / "characters" / "plates", plates_dir(root)),
        (root / "music", music_dir(root)),
        (root / "youtube_upload.json", upload_result(root)),
        (root / "comfy" / "conditionings", conditionings_dir(root)),
        (root / "comfy" / "latents", latents_dir(root)),
        (root / "comfy" / "lipsync", lipsync_dir(root)),
    ]
    # characters/*.yaml move, but characters/plates/ is handled above and must
    # not be dragged along with them.
    old_chars = root / "characters"
    if old_chars.is_dir():
        for item in sorted(old_chars.glob("*.yaml")):
            moves.append((item, character(root, item.stem)))

    for name in _profiles():
        moves += [
            (root / "images" / name, images_dir(root, name)),
            (root / "motion" / name, clips_dir(root, name)),
            (root / "comfy" / "motion" / name, motion_cache_dir(root, name)),
            (root / "thumbnails" / name / "thumbnail.png", thumbnail(root, name)),
            (root / "thumbnails" / name / "thumbnail_raw.png", thumbnail_raw(root, name)),
        ]

    # Unscoped leftovers from before profiles existed, and single-profile
    # artifacts that never carried a name. The project records the shape it was
    # bound to, and that is the only thing that knows which profile these belong
    # to — guessing the first configured profile files a shorts deliverable
    # under landscape/, where nothing will look for it.
    default = _recorded_profile(root) or (_profiles()[0] if _profiles() else "landscape")
    moves += [
        (root / "images", images_dir(root, default)),
        (root / "motion", clips_dir(root, default)),
        (root / "clips", segments_dir(root, default)),
        (root / "captions.srt", captions_srt(root, default)),
        (root / "captions.ass", captions_ass(root, default)),
        (root / "captions_overlay", captions_overlay_dir(root, default)),
        (root / "soundtrack.flac", soundtrack(root, default)),
        (root / "sfx_bed.flac", sfx_bed(root, default)),
        (root / "thumbnails" / "thumbnail.png", thumbnail(root, default)),
        (root / "thumbnails" / "thumbnail_raw.png", thumbnail_raw(root, default)),
        (root / "output.mp4", video(root, default)),
        (root / "image_manifests", shots_dir(root) / "images"),
        (root / "benchmark_results.json", benchmark_results(root)),
    ]

    # plan/ was flat: eleven files in which the story, the shot list, the cue
    # sheet and the YouTube metadata were indistinguishable. Grouping them by
    # the stage that writes them is the second move, so a project migrated
    # before this still lands in the right place.
    plan = plan_dir(root)
    moves += [
        (plan / "story_bible.json", story_bible(root)),
        (plan / "scenes.json", scenes(root)),
        (plan / "dialogue.json", dialogue(root)),
        (plan / "cues.json", cues(root)),
        (plan / "motion.json", motion_plan(root)),
        (plan / "motion.partial.json", motion_plan_partial(root)),
        (plan / "music.json", music_plan(root)),
        (plan / "thumbnail.json", thumbnail_plan(root)),
        (plan / "title.json", title_json(root)),
        (plan / "title.txt", title_text(root)),
        (plan / "description.json", description_json(root)),
        (plan / "description.txt", description_text(root)),
        (plan / "images", shots_dir(root) / "images"),
    ]
    return [(src, dest) for src, dest in moves if src.exists() and src != dest]


def migrate(p: Path | str, dry_run: bool = False) -> list[tuple[Path, Path]]:
    """Move an old project into the current layout. Returns what moved.

    Never overwrites: a destination that already exists means the project is
    part-migrated, and the safe reading is that the new file is the good one.
    """
    import shutil

    root = project(p)
    done: list[tuple[Path, Path]] = []
    for src, dest in migration_moves(root):
        if dest.exists() or not src.exists():
            continue
        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
        done.append((src, dest))

    if not dry_run:
        # Directories the moves emptied out.
        for name in ("comfy", "characters", "images", "motion", "thumbnails",
                     "image_manifests"):
            stale = root / name
            if stale.is_dir() and not any(stale.iterdir()):
                stale.rmdir()
    return done


def ensure_project(p: Path | str) -> Path:
    """Create the directory skeleton. Idempotent, and cheap enough to call often.

    The old layout was flat, so writers could assume their destination existed.
    This one has directories, and making every writer remember to create its own
    is the kind of rule that holds until the one path nobody tested. So the
    skeleton is made once, at the top of any command that touches a project.
    """
    root = project(p)
    for d in (plan_dir(root), story_dir(root), shots_dir(root), sound_dir(root),
              publish_dir(root), shots_dir(root) / "images", characters_dir(root),
              audio_dir(root), voices_dir(root), render_dir(root), plates_dir(root),
              music_dir(root), out_dir(root), cache_dir(root), logs_dir(root)):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except FileExistsError:
            pass
    for name in _profiles() or ["landscape"]:
        images_dir(root, name).mkdir(parents=True, exist_ok=True)
        clips_dir(root, name).mkdir(parents=True, exist_ok=True)
        build_dir(root, name).mkdir(parents=True, exist_ok=True)
    return root
