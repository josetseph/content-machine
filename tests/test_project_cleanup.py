from pathlib import Path

from content_machine.project_cleanup import KEEP_DIRS, KEEP_FILES, cleanup_project


def test_cleanup_project_keeps_sources_removes_artifacts(tmp_path: Path) -> None:
    (tmp_path / "script.txt").write_text("once upon a time")
    (tmp_path / "style.yaml").write_text("name: x\n")
    (tmp_path / "style_brief.txt").write_text("anime")
    (tmp_path / "profile.txt").write_text("shorts\n")
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "voice_ref.wav").write_bytes(b"wav")
    (voices / "cast.yaml").write_text("Narrator:\n  gender: male\n  sample: male/a.mp3\n")

    (tmp_path / "voice.yaml").write_text("instruct: warm\n")
    (tmp_path / "voice_brief.txt").write_text("warm narrator")
    (tmp_path / "audio.mp3").write_bytes(b"audio")
    (tmp_path / "output.mp4").write_bytes(b"video")
    (tmp_path / "aligned_timing.json").write_text("{}")
    (tmp_path / "scene_manifest.json").write_text("{}")
    (tmp_path / "thumbnail.png").write_bytes(b"png")
    (tmp_path / "youtube_upload.json").write_text("{}")
    (tmp_path / ".DS_Store").write_bytes(b"ds")
    (tmp_path / "characters").mkdir()
    (tmp_path / "characters" / "fox.yaml").write_text("name: Fox\n")
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "scene_000.png").write_bytes(b"img")
    (tmp_path / "logs").mkdir()
    (tmp_path / "clips").mkdir()
    (tmp_path / "image_manifests").mkdir()

    removed = cleanup_project(tmp_path)

    assert set(removed) >= {
        "audio.mp3",
        "output.mp4",
        "aligned_timing.json",
        "scene_manifest.json",
        "thumbnail.png",
        "youtube_upload.json",
        "characters",
        "images",
        "logs",
        "clips",
        "image_manifests",
        ".DS_Store",
        "voice.yaml",
        "voice_brief.txt",
        "voices",
    }
    remaining = {p.name for p in tmp_path.iterdir()}
    assert remaining == KEEP_FILES | KEEP_DIRS
    assert not voices.exists()
    # The chosen output shape survives a cleanup — it is a decision, not output.
    assert (tmp_path / "profile.txt").read_text().strip() == "shorts"


def test_cleanup_project_is_idempotent(tmp_path: Path) -> None:
    (tmp_path / "script.txt").write_text("x")
    (tmp_path / "style_brief.txt").write_text("y")
    assert cleanup_project(tmp_path) == []
    assert cleanup_project(tmp_path) == []
