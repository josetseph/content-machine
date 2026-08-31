from __future__ import annotations

import re

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from content_machine import paths
from content_machine.config import load_config, resolve_path
from content_machine.description_planner import description_path, description_json_path
from content_machine.progress import current_reporter
from content_machine.thumbnail_generator import thumbnail_image_path
from content_machine.title_planner import title_path

# Upload + custom thumbnail. Public publish only (no privacy override).
YOUTUBE_UPLOAD_SCOPES = ("https://www.googleapis.com/auth/youtube.upload",)

UPLOAD_RESULT_PATH = "youtube_upload.json"


@dataclass(frozen=True)
class YoutubeUploadPayload:
    video_path: Path
    title: str
    description: str
    thumbnail_path: Path
    tags: list[str]


@dataclass(frozen=True)
class YoutubeUploadResult:
    video_id: str
    url: str
    title: str
    privacy_status: str = "public"


def secrets_dir() -> Path:
    cfg = load_config().get("youtube") or {}
    raw = cfg.get("secrets_dir") or "secrets"
    return resolve_path(str(raw))


def client_secret_path() -> Path:
    """Resolve OAuth desktop client JSON under secrets/."""
    cfg = load_config().get("youtube") or {}
    configured = cfg.get("client_secret")
    if configured:
        path = resolve_path(str(configured))
        if not path.exists():
            raise FileNotFoundError(
                f"Missing YouTube OAuth client secret: {path}. "
                "Download the Desktop OAuth client JSON from Google Cloud Console."
            )
        return path

    root = secrets_dir()
    preferred = root / "client_secret.json"
    if preferred.exists():
        return preferred
    matches = sorted(root.glob("client_secret*.json"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Missing YouTube OAuth client secret under {root}/. "
        "Save the Desktop client JSON as secrets/client_secret.json "
        "(Google Cloud Console → Credentials → OAuth 2.0 Client ID → Desktop app)."
    )


def token_path() -> Path:
    cfg = load_config().get("youtube") or {}
    raw = cfg.get("token") or "secrets/youtube_token.json"
    return resolve_path(str(raw))


def upload_result_path(project_dir: Path) -> Path:
    return paths.upload_result(project_dir)


def _require_youtube_libs() -> None:
    try:
        import google.auth  # noqa: F401
        import google_auth_oauthlib  # noqa: F401
        import googleapiclient  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "YouTube upload dependencies missing. Install with:\n"
            "  pip install -e '.[youtube]'"
        ) from exc


def get_youtube_credentials(*, force_reauth: bool = False) -> Any:
    """Load or refresh OAuth credentials; opens a browser on first login."""
    _require_youtube_libs()
    from google.auth.exceptions import RefreshError
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    secret = client_secret_path()
    token = token_path()
    token.parent.mkdir(parents=True, exist_ok=True)

    creds: Credentials | None = None
    if token.exists() and not force_reauth:
        try:
            creds = Credentials.from_authorized_user_file(
                str(token), list(YOUTUBE_UPLOAD_SCOPES)
            )
        except (ValueError, json.JSONDecodeError) as exc:
            print(
                f"Stored YouTube token is unusable ({exc}); signing in again…",
                flush=True,
            )
            creds = None

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError as exc:
            print(
                f"YouTube token refresh failed ({exc}). "
                "Opening browser to sign in again "
                "(or run: content-machine upload \"$PROJECT\" --reauth)…",
                flush=True,
            )
            creds = None

    if not (creds and creds.valid):
        flow = InstalledAppFlow.from_client_secrets_file(
            str(secret), list(YOUTUBE_UPLOAD_SCOPES)
        )
        print(
            "Opening browser for YouTube OAuth. "
            "Sign in with the channel account…",
            flush=True,
        )
        creds = flow.run_local_server(port=0)

    token.write_text(creds.to_json())
    print(f"Saved YouTube token → {token}", flush=True)
    return creds


def build_youtube_service(creds: Any | None = None) -> Any:
    _require_youtube_libs()
    from googleapiclient.discovery import build

    credentials = creds or get_youtube_credentials()
    return build("youtube", "v3", credentials=credentials, cache_discovery=False)


def _tags_from_project(project_dir: Path) -> list[str]:
    path = description_json_path(project_dir)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    raw = data.get("hashtags") or []
    tags: list[str] = []
    seen: set[str] = set()
    for item in raw:
        tag = str(item).lstrip("#").strip()
        if not tag:
            continue
        key = tag.casefold()
        if key in seen:
            continue
        seen.add(key)
        tags.append(tag)
        if len(tags) >= 15:
            break
    return tags


def collect_upload_payload(
    project_dir: Path,
    *,
    output_name: str | None = None,
) -> YoutubeUploadPayload:
    """Validate assemble + publish artifacts before contacting YouTube."""
    video = (project_dir / output_name) if output_name else paths.video(project_dir)
    title_file = title_path(project_dir)
    desc_file = description_path(project_dir)
    thumb = thumbnail_image_path(project_dir)

    missing = [str(p) for p in (video, title_file, desc_file, thumb) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Upload requires assembled video + publish pack. Missing:\n  - "
            + "\n  - ".join(missing)
            + "\nRun assemble / plan-title / plan-description / generate-thumbnail first."
        )

    title = title_file.read_text().strip()
    description = desc_file.read_text().strip()
    if not title:
        raise RuntimeError(f"{title_file} is empty.")
    if len(title) > 100:
        raise RuntimeError(f"YouTube title exceeds 100 characters ({len(title)}).")
    if not description:
        raise RuntimeError(f"{desc_file} is empty.")

    return YoutubeUploadPayload(
        video_path=video,
        title=_apply_title_suffix(title),
        description=_apply_profile_hashtags(description),
        thumbnail_path=thumb,
        tags=_tags_from_project(project_dir),
    )


def _apply_profile_hashtags(description: str) -> str:
    """Add the profile's own hashtags to the description, if not already there.

    #Shorts used to be appended to the title. YouTube decides what is a Short
    from the aspect ratio and length, not from a word in the title, so the
    suffix only spent 8 of the 100 characters a title gets and pushed the hook
    further from the left edge where it is read. The description already ends
    in a hashtag line; that is where a hashtag belongs.
    """
    from content_machine.profiles import active_profile

    tags = active_profile().upload.get("hashtags") or []
    if not tags:
        return description
    # Matched as whole tags, not as substrings: this description already ends
    # in "#shortstories", which contains "#shorts", so a substring test decided
    # the tag was present and silently added nothing.
    present = {t.lower() for t in re.findall(r"#\w+", description)}
    wanted = [f"#{t.lstrip('#')}" for t in tags]
    missing = [t for t in wanted if t.lower() not in present]
    if not missing:
        return description

    lines = description.rstrip().splitlines()
    # Append to the trailing hashtag line when there is one, so the tags stay
    # together instead of accumulating one line each.
    if lines and lines[-1].lstrip().startswith("#"):
        lines[-1] = f"{lines[-1].rstrip()} {' '.join(missing)}"
        return "\n".join(lines)
    return "\n".join(lines + ["", " ".join(missing)])


def _category_id() -> str:
    """Category for this upload — the profile may override the youtube default."""
    from content_machine.profiles import active_profile

    cfg = load_config().get("youtube") or {}
    profile_cat = active_profile().upload.get("category_id")
    return str(profile_cat or cfg.get("category_id") or "22")


def _apply_title_suffix(title: str) -> str:
    """Append the profile's title suffix (e.g. ' #Shorts'), inside YouTube's 100."""
    from content_machine.profiles import active_profile

    suffix = str(active_profile().upload.get("title_suffix") or "")
    if not suffix or title.strip().endswith(suffix.strip()):
        return title
    if len(title) + len(suffix) > 100:
        raise RuntimeError(
            f"Title plus profile suffix {suffix!r} exceeds 100 characters "
            f"({len(title) + len(suffix)}). Shorten the title in title.txt."
        )
    return f"{title}{suffix}"


def _media_file_upload(path: Path, *, mimetype: str, resumable: bool = False) -> Any:
    _require_youtube_libs()
    from googleapiclient.http import MediaFileUpload

    kwargs: dict[str, Any] = {"mimetype": mimetype, "resumable": resumable}
    if resumable:
        kwargs["chunksize"] = 8 * 1024 * 1024
    return MediaFileUpload(str(path), **kwargs)


def upload_project(
    project_dir: Path,
    *,
    output_name: str | None = None,
    force_reauth: bool = False,
) -> YoutubeUploadResult:
    """Upload output.mp4 as a public YouTube video and set the custom thumbnail."""
    prior = upload_result_path(project_dir)
    if prior.exists():
        recorded = json.loads(prior.read_text())
        print(
            f"Skipping upload: already uploaded as {recorded.get('url')} "
            f"(delete {prior} to upload again).",
            flush=True,
        )
        return YoutubeUploadResult(
            video_id=str(recorded.get("video_id", "")),
            url=str(recorded.get("url", "")),
            title=str(recorded.get("title", "")),
            privacy_status=str(recorded.get("privacy_status", "public")),
        )

    payload = collect_upload_payload(project_dir, output_name=output_name)
    creds = get_youtube_credentials(force_reauth=force_reauth)
    youtube = build_youtube_service(creds)

    body: dict[str, Any] = {
        "snippet": {
            "title": payload.title,
            "description": payload.description,
            "categoryId": _category_id(),
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }
    if payload.tags:
        body["snippet"]["tags"] = payload.tags

    reporter = current_reporter()
    reporter.log(
        f"Uploading PUBLIC video ({payload.video_path.name}, "
        f"{payload.video_path.stat().st_size / (1024 * 1024):.1f} MiB)…"
    )
    media = _media_file_upload(
        payload.video_path, mimetype="video/mp4", resumable=True
    )
    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )
    response: dict[str, Any] | None = None
    with reporter.task("YouTube upload", total=100):
        while response is None:
            status, response = request.next_chunk()
            if status:
                pct = int(status.progress() * 100)
                reporter.update(completed=pct, description=f"YouTube upload · {pct}%")

    if not response or not response.get("id"):
        raise RuntimeError(f"YouTube upload failed (empty response): {response!r}")

    video_id = str(response["id"])
    url = f"https://www.youtube.com/watch?v={video_id}"
    reporter.log(f"Uploaded → {url}")

    result = YoutubeUploadResult(
        video_id=video_id,
        url=url,
        title=payload.title,
        privacy_status="public",
    )
    # Persist immediately: the video is live now, and losing the record would
    # make a re-run insert a duplicate public video.
    record = {
        "video_id": result.video_id,
        "url": result.url,
        "title": result.title,
        "privacy_status": result.privacy_status,
        "video_path": str(payload.video_path),
        "thumbnail_path": str(payload.thumbnail_path),
        "thumbnail_set": False,
    }
    out = upload_result_path(project_dir)
    out.write_text(json.dumps(record, indent=2) + "\n")
    reporter.log(f"Wrote {out}")

    reporter.log(f"Setting thumbnail from {payload.thumbnail_path.name}…")
    try:
        thumb_media = _media_file_upload(payload.thumbnail_path, mimetype="image/png")
        youtube.thumbnails().set(videoId=video_id, media_body=thumb_media).execute()
    except Exception as exc:
        reporter.log(
            f"WARNING: thumbnail upload failed ({exc}). Video is live at {url}; "
            "set the thumbnail manually in YouTube Studio."
        )
    else:
        reporter.log("Thumbnail set.")
        record["thumbnail_set"] = True
        out.write_text(json.dumps(record, indent=2) + "\n")

    return result
