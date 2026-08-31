import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from content_machine import paths
from content_machine.youtube_upload import (
    collect_upload_payload,
    upload_project,
)


def _write_publish_pack(project: Path) -> None:
    (paths.video(project)).write_bytes(b"fake-mp4")
    (paths.title_text(project)).write_text("A Catchy Fable Title\n")
    (paths.description_text(project)).write_text("Hook.\n\nBody.\n\n#fables\n")
    (paths.description_json(project)).write_text(
        json.dumps(
            {
                "description": "Hook.\n\nBody.",
                "hashtags": ["fables", "HareAndTortoise", "#fables"],
            }
        )
    )
    paths.thumbnail(project).parent.mkdir(parents=True, exist_ok=True)
    paths.thumbnail(project).write_bytes(b"png")


def test_collect_upload_payload_ok(tmp_path: Path) -> None:
    paths.ensure_project(tmp_path)
    _write_publish_pack(tmp_path)
    payload = collect_upload_payload(tmp_path)
    assert payload.title == "A Catchy Fable Title"
    assert "Hook." in payload.description
    assert payload.tags == ["fables", "HareAndTortoise"]
    assert payload.video_path.name == "landscape.mp4"
    assert payload.thumbnail_path.name == "thumbnail.png"


def test_collect_upload_payload_missing_files(tmp_path: Path) -> None:
    paths.ensure_project(tmp_path)
    with pytest.raises(FileNotFoundError, match="Missing"):
        collect_upload_payload(tmp_path)


def test_collect_upload_payload_empty_title(tmp_path: Path) -> None:
    paths.ensure_project(tmp_path)
    _write_publish_pack(tmp_path)
    (paths.title_text(tmp_path)).write_text("   \n")
    with pytest.raises(RuntimeError, match="empty"):
        collect_upload_payload(tmp_path)


def test_upload_project_sets_public_and_thumbnail(tmp_path: Path) -> None:
    paths.ensure_project(tmp_path)
    _write_publish_pack(tmp_path)

    mock_request = MagicMock()
    mock_request.next_chunk.side_effect = [
        (MagicMock(progress=lambda: 0.5), None),
        (None, {"id": "abc123"}),
    ]
    mock_youtube = MagicMock()
    mock_youtube.videos.return_value.insert.return_value = mock_request
    mock_youtube.thumbnails.return_value.set.return_value.execute.return_value = {}

    with (
        patch(
            "content_machine.youtube_upload.get_youtube_credentials",
            return_value=MagicMock(),
        ),
        patch(
            "content_machine.youtube_upload.build_youtube_service",
            return_value=mock_youtube,
        ),
        patch(
            "content_machine.youtube_upload._media_file_upload",
            return_value=MagicMock(),
        ),
    ):
        result = upload_project(tmp_path)

    assert result.video_id == "abc123"
    assert result.url == "https://www.youtube.com/watch?v=abc123"
    assert result.privacy_status == "public"

    insert_kwargs = mock_youtube.videos.return_value.insert.call_args.kwargs
    assert insert_kwargs["body"]["status"]["privacyStatus"] == "public"
    assert insert_kwargs["body"]["snippet"]["title"] == "A Catchy Fable Title"
    assert insert_kwargs["body"]["snippet"]["tags"] == ["fables", "HareAndTortoise"]

    thumb_kwargs = mock_youtube.thumbnails.return_value.set.call_args.kwargs
    assert thumb_kwargs["videoId"] == "abc123"

    saved = json.loads((paths.upload_result(tmp_path)).read_text())
    assert saved["video_id"] == "abc123"
    assert saved["url"] == result.url


def test_cli_registers_upload() -> None:
    from content_machine.cli import main

    assert "upload" in {cmd.name for cmd in main.commands.values()}


def test_shorts_does_not_put_the_hashtag_in_the_title():
    """YouTube decides what is a Short from aspect and length, not from a word
    in the title. The suffix spent 8 of the 100 characters a title gets and
    pushed the hook away from the left edge, where it is read."""
    from content_machine import profiles
    from content_machine.youtube_upload import _apply_title_suffix

    try:
        profiles.set_active_profile("shorts")
        title = "A Stork Begged for Mercy. The Farmer Said No."
        assert _apply_title_suffix(title) == title
        assert "#Shorts" not in _apply_title_suffix(title)
    finally:
        profiles.set_active_profile(None)


def test_the_hashtag_goes_on_the_description_instead():
    from content_machine import profiles
    from content_machine.youtube_upload import _apply_profile_hashtags

    # #shortstories contains "#shorts": a substring test calls the tag present
    # and adds nothing, which is exactly what happened on the real description.
    desc = "A stork pleads.\n\n0:00 intro\n\n#fables #wisdom #shortstories"
    try:
        profiles.set_active_profile("shorts")
        out = _apply_profile_hashtags(desc)
        assert out.splitlines()[-1] == "#fables #wisdom #shortstories #Shorts"
        assert _apply_profile_hashtags(out) == out, "must not stack on re-runs"
        profiles.set_active_profile("landscape")
        assert _apply_profile_hashtags(desc) == desc, "landscape adds nothing"
    finally:
        profiles.set_active_profile(None)


def test_a_description_with_no_hashtag_line_gets_one():
    from content_machine import profiles
    from content_machine.youtube_upload import _apply_profile_hashtags

    try:
        profiles.set_active_profile("shorts")
        out = _apply_profile_hashtags("Just prose, no tags.")
        assert out.splitlines()[-1] == "#Shorts"
    finally:
        profiles.set_active_profile(None)


def test_upload_takes_a_profile_so_the_pieces_cannot_disagree():
    """It was the only stage without one, while the thumbnail, category and
    hashtags all follow the active profile — so --output out/shorts.mp4 would
    upload the shorts video with the landscape thumbnail."""
    import inspect

    from content_machine import cli

    assert "profile" in inspect.signature(cli.upload.callback).parameters or any(
        p.name == "profile" for p in cli.upload.params
    ), "upload must accept --profile"
