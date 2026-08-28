"""Output profiles — one pipeline, two shapes of video.

A profile is the small set of things that differ between a 16:9 upload and a
9:16 Short: resolution and aspect, how long the video is meant to run, caption
size, whether an end card plays over the outro, and the upload metadata. Both
are first-class and chosen per run, so neither is the afterthought.

Everything else is shared. The mechanism is deliberately a *config overlay*
rather than a parameter threaded through every module: ``load_config()`` merges
the active profile into ``video`` (and ``thumbnail``) before returning, so
callers that already read config — captions, assembler, thumbnail, upload —
pick the profile up without knowing profiles exist.

The active profile is, in order of precedence:

1. an explicit override for this process (``bind_project_profile(..., name)``,
   i.e. ``--profile`` on the CLI). Only an explicit choice is written to the
   project, so later stages of the same project agree without the flag;
2. ``profile.txt`` in the project directory;
3. ``video.profile`` in config/default.yaml.

The one thing a profile cannot fix by itself is composition: a 16:9 frame
cropped to 9:16 loses its subject. ``framing`` carries a clause that is
appended to every still prompt, so a vertical run asks for a vertical
composition instead of cropping a horizontal one.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROFILE_FILE = "profile.txt"

# Set by bind_project_profile(); None means "use video.profile from config".
_active_name: str | None = None


@dataclass(frozen=True)
class VideoProfile:
    name: str
    label: str
    aspect: str
    width: int
    height: int
    # Stills are rendered smaller than the timeline and scaled at assembly —
    # the still backends are tuned for ~1 MP.
    still_width: int
    still_height: int
    # LTX generates at half this and upsamples ×2, so both must divide by 64.
    motion_width: int
    motion_height: int
    # MiniMax reference-to-video renders at its own size: a different engine on
    # a different latent grid (32, not 64), and in practice a different quality
    # point — 1024x576 was chosen by eye against 832x480 and 1280x704.
    ref_width: int
    ref_height: int
    target_seconds: float
    end_card: bool
    framing: str
    upload: dict[str, Any] = field(default_factory=dict)

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def ref_resolution(self) -> str:
        return f"{self.ref_width}x{self.ref_height}"

    @property
    def vertical(self) -> bool:
        return self.height > self.width


def _parse_resolution(value: Any, *, what: str) -> tuple[int, int]:
    try:
        w, h = str(value).lower().split("x")
        return int(w), int(h)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid {what} {value!r}; expected e.g. 1920x1080.") from exc


def _raw_profiles(cfg: dict[str, Any]) -> dict[str, Any]:
    video = cfg.get("video") or {}
    profiles = video.get("profiles") or {}
    if not isinstance(profiles, dict) or not profiles:
        raise RuntimeError(
            "config/default.yaml has no video.profiles. Define at least one "
            "(e.g. landscape) — the pipeline renders through a profile."
        )
    return profiles


def _default_name(cfg: dict[str, Any]) -> str:
    video = cfg.get("video") or {}
    name = str(video.get("profile") or "").strip()
    if name:
        return name
    return next(iter(_raw_profiles(cfg)))


def profile_from_config(cfg: dict[str, Any], name: str | None = None) -> VideoProfile:
    """Build a profile from an *unoverlaid* config dict (no load_config call)."""
    profiles = _raw_profiles(cfg)
    name = (name or _default_name(cfg)).strip()
    raw = profiles.get(name)
    if raw is None:
        known = ", ".join(sorted(profiles))
        raise RuntimeError(f"Unknown video profile {name!r}. Available: {known}.")

    width, height = _parse_resolution(raw.get("resolution"), what="profile resolution")
    still_w, still_h = _parse_resolution(
        raw.get("still_resolution", raw.get("resolution")), what="still_resolution"
    )
    motion_w, motion_h = _parse_resolution(
        raw.get("motion_resolution", raw.get("resolution")), what="motion_resolution"
    )
    for value, label in ((motion_w, "width"), (motion_h, "height")):
        if value % 64:
            raise RuntimeError(
                f"Profile {name!r} motion_resolution {label} {value} is not a "
                "multiple of 64. LTX samples the first pass at half size and "
                "upsamples ×2, so both dimensions must divide by 64."
            )
    ref_w, ref_h = _parse_resolution(
        raw.get("ref_resolution", raw.get("motion_resolution", raw.get("resolution"))),
        what="ref_resolution",
    )
    for value, label in ((ref_w, "width"), (ref_h, "height")):
        if value % 32:
            raise RuntimeError(
                f"Profile {name!r} ref_resolution {label} {value} is not a "
                "multiple of 32. MiniMax rejects anything off that grid — "
                "1280x720 is the classic near-miss, since 720/32 is 22.5."
            )
    return VideoProfile(
        name=name,
        label=str(raw.get("label") or name),
        aspect=str(raw.get("aspect") or f"{width}:{height}"),
        width=width,
        height=height,
        still_width=still_w,
        still_height=still_h,
        motion_width=motion_w,
        motion_height=motion_h,
        ref_width=ref_w,
        ref_height=ref_h,
        target_seconds=float(raw.get("target_seconds", 0.0) or 0.0),
        end_card=bool(raw.get("end_card", True)),
        framing=" ".join(str(raw.get("framing") or "").split()).strip(),
        upload=dict(raw.get("upload") or {}),
    )


def apply_profile_overlay(cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge the active profile into ``video`` / ``thumbnail`` in place.

    Called from ``load_config()``. Everything downstream reads ordinary config
    keys and never learns that a profile chose them.
    """
    profiles = (cfg.get("video") or {}).get("profiles")
    if not profiles:
        return cfg
    profile = profile_from_config(cfg, _active_name)
    raw = profiles[profile.name]

    video = cfg.setdefault("video", {})
    video["profile"] = profile.name
    video["resolution"] = profile.resolution
    video["aspect"] = profile.aspect

    captions = video.setdefault("captions", {})
    for key, value in (raw.get("captions") or {}).items():
        captions[key] = value

    for key, value in (raw.get("thumbnail") or {}).items():
        cfg.setdefault("thumbnail", {})[key] = value
    return cfg


def active_profile() -> VideoProfile:
    """The profile the current process is rendering through."""
    from content_machine.config import load_raw_config

    return profile_from_config(load_raw_config(), _active_name)


def list_profiles() -> list[VideoProfile]:
    from content_machine.config import load_raw_config

    cfg = load_raw_config()
    return [profile_from_config(cfg, name) for name in _raw_profiles(cfg)]


def set_active_profile(name: str | None) -> VideoProfile:
    """Point this process at a profile (validates the name)."""
    global _active_name
    from content_machine.config import load_raw_config

    profile = profile_from_config(load_raw_config(), name)
    _active_name = profile.name
    return profile


def project_profile_path(project_dir: Path) -> Path:
    return Path(project_dir) / PROFILE_FILE


def read_project_profile(project_dir: Path) -> str | None:
    path = project_profile_path(project_dir)
    if not path.is_file():
        return None
    return path.read_text().strip() or None


def bind_project_profile(
    project_dir: Path | None,
    override: str | None = None,
) -> VideoProfile:
    """Resolve and activate the profile for one command.

    ``override`` (``--profile``) wins and is persisted to ``profile.txt``, so a
    project keeps rendering the same shape across later stages without repeating
    the flag. Without an override the project's own choice is used, then the
    config default.
    """
    stored = read_project_profile(project_dir) if project_dir is not None else None
    profile = set_active_profile(override or stored)
    # Only an explicit choice is persisted. Writing the config default here
    # would pin every project the first time any read-only command touched it,
    # and changing video.profile later would then quietly do nothing.
    if override and project_dir is not None and stored != profile.name:
        try:
            project_profile_path(project_dir).write_text(f"{profile.name}\n")
        except OSError:
            # A read-only or missing project dir must not break a command that
            # only needed to know the aspect ratio.
            pass
    return profile


def scoped_artifact_dir(
    base: Path,
    *,
    legacy_patterns: tuple[str, ...] = (),
    legacy_dir: Path | None = None,
) -> Path:
    """A per-profile subdirectory of ``base``, migrating a flat layout once.

    Artifacts whose *pixels* depend on the profile — stills, clips, thumbnails —
    cannot share a path across profiles. Every skip-if-exists check in the
    pipeline is by filename, so a 9:16 run would find the 16:9 stills already
    there, skip them, and feed centre-cropped first frames into hours of clips.
    Nothing would report an error.

    Artifacts that do NOT depend on the profile (audio, alignment, the scene and
    motion plans) stay shared — a second profile reuses all of that untouched.

    Files from before this layout are moved into the profile the project
    recorded in ``profile.txt`` (or the config default), which is what they were
    rendered as.
    """
    scoped = base / active_profile().name
    if legacy_patterns:
        _migrate_flat_layout(base, scoped, legacy_patterns, legacy_dir or base)
    return scoped


def _migrate_flat_layout(
    base: Path,
    scoped: Path,
    patterns: tuple[str, ...],
    legacy_dir: Path,
) -> None:
    if scoped.exists() or not legacy_dir.is_dir():
        return
    # ``base`` is always <project>/<kind>, so its parent is the project.
    from content_machine.config import load_raw_config

    owner = read_project_profile(base.parent) or _default_name(load_raw_config())
    if owner != active_profile().name:
        # These files were rendered as some other shape; leave them for it.
        return
    stray = [p for pattern in patterns for p in sorted(legacy_dir.glob(pattern)) if p.is_file()]
    if not stray:
        return
    scoped.mkdir(parents=True, exist_ok=True)
    for path in stray:
        path.rename(scoped / path.name)


def format_listing() -> str:
    """Human-readable table for ``content-machine list-profiles``."""
    rows = list_profiles()
    active = active_profile().name
    width = max(len(p.name) for p in rows)
    lines = []
    for p in rows:
        mark = "*" if p.name == active else " "
        target = f"{p.target_seconds / 60:.0f} min" if p.target_seconds else "any length"
        lines.append(
            f" {mark} {p.name:<{width}}  {p.resolution:>9}  {p.aspect:>5}  "
            f"target {target:<9}  {'end card' if p.end_card else 'no end card':<11}  {p.label}"
        )
    lines.append("")
    lines.append(
        "* = active. Choose per run with --profile; the choice is stored in the "
        "project's profile.txt."
    )
    return "\n".join(lines)


def profile_snapshot() -> dict[str, Any]:
    """Small dict for logs / manifests, recording what a run rendered as."""
    p = active_profile()
    return copy.deepcopy(
        {
            "profile": p.name,
            "resolution": p.resolution,
            "aspect": p.aspect,
            "motion_resolution": f"{p.motion_width}x{p.motion_height}",
        }
    )
