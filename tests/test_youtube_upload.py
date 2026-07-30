import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from content_machine.youtube_upload import (
    collect_upload_payload,
    upload_project,
)


def _write_publish_pack(project: Path) -> None:
    (project / "output.mp4").write_bytes(b"fake-mp4")
    (project / "title.txt").write_text("A Catchy Fable Title\n")
    (project / "description.txt").write_text("Hook.\n\nBody.\n\n#fables\n")
    (project / "description.json").write_text(
        json.dumps(
            {
                "description": "Hook.\n\nBody.",
                "hashtags": ["fables", "HareAndTortoise", "#fables"],
            }
        )
    )
    (project / "thumbnail.png").write_bytes(b"png")


def test_collect_upload_payload_ok(tmp_path: Path) -> None:
    _write_publish_pack(tmp_path)
    payload = collect_upload_payload(tmp_path)
    assert payload.title == "A Catchy Fable Title"
    assert "Hook." in payload.description
    assert payload.tags == ["fables", "HareAndTortoise"]
    assert payload.video_path.name == "output.mp4"
    assert payload.thumbnail_path.name == "thumbnail.png"


def test_collect_upload_payload_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing"):
        collect_upload_payload(tmp_path)


def test_collect_upload_payload_empty_title(tmp_path: Path) -> None:
    _write_publish_pack(tmp_path)
    (tmp_path / "title.txt").write_text("   \n")
    with pytest.raises(RuntimeError, match="empty"):
        collect_upload_payload(tmp_path)


def test_upload_project_sets_public_and_thumbnail(tmp_path: Path) -> None:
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

    saved = json.loads((tmp_path / "youtube_upload.json").read_text())
    assert saved["video_id"] == "abc123"
    assert saved["url"] == result.url


def test_cli_registers_upload() -> None:
    from content_machine.cli import main

    assert "upload" in {cmd.name for cmd in main.commands.values()}
