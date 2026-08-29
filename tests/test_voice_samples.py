from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from content_machine import paths
from content_machine.voice_samples import (
    cast_path,
    ensure_voice_sample_cast,
    list_samples_by_gender,
    load_cast,
    materialize_speaker_sample,
    read_pool_transcript,
    sample_rel_path,
)


def _make_pool(root: Path) -> Path:
    pool = root / "voice samples"
    (pool / "male").mkdir(parents=True)
    (pool / "female").mkdir(parents=True)
    (paths.script(pool)).write_text(
        "In a quiet village the sky brushed the fields.\n",
        encoding="utf-8",
    )
    (pool / "male" / "brian.mp3").write_bytes(b"male-brian")
    (pool / "male" / "adam.mp3").write_bytes(b"male-adam")
    (pool / "female" / "jessa.mp3").write_bytes(b"female-jessa")
    (pool / "female" / "ana.mp3").write_bytes(b"female-ana")
    # Loose root file + non-audio must be ignored.
    (pool / "orphan.mp3").write_bytes(b"orphan")
    (pool / "male" / "notes.txt").write_text("ignore", encoding="utf-8")
    return pool


def test_list_samples_by_gender_ignores_root_and_non_audio(tmp_path: Path):
    paths.ensure_project(tmp_path)
    pool = _make_pool(tmp_path)
    by_gender = list_samples_by_gender(pool)
    assert {p.name for p in by_gender["male"]} == {"adam.mp3", "brian.mp3"}
    assert {p.name for p in by_gender["female"]} == {"ana.mp3", "jessa.mp3"}


def test_read_pool_transcript(tmp_path: Path):
    paths.ensure_project(tmp_path)
    pool = _make_pool(tmp_path)
    assert "quiet village" in read_pool_transcript(pool)


def test_ensure_cast_keeps_user_supplied_voice_ref(tmp_path: Path):
    paths.ensure_project(tmp_path)
    """A voices/voice_ref.* not recorded in cast.yaml is pinned, never clobbered."""
    pool = _make_pool(tmp_path)
    project = tmp_path / "proj"
    (paths.voices_dir(project)).mkdir(parents=True)
    (paths.voices_dir(project) / "voice_ref.wav").write_bytes(b"user-narrator")
    (paths.voices_dir(project) / "voice_ref.txt").write_text("my own words\n", encoding="utf-8")

    ensure_voice_sample_cast(
        project,
        ["Narrator"],
        "Just narration.",
        pool_dir=pool,
        genders={"Narrator": "male"},
    )

    assert (paths.voices_dir(project) / "voice_ref.wav").read_bytes() == b"user-narrator"
    assert (paths.voices_dir(project) / "voice_ref.txt").read_text(
        encoding="utf-8"
    ) == "my own words\n"
    assert "Narrator" not in load_cast(project)


def test_ensure_cast_pinned_narrator_needs_no_pool(tmp_path: Path):
    paths.ensure_project(tmp_path)
    project = tmp_path / "proj"
    (paths.voices_dir(project)).mkdir(parents=True)
    (paths.voices_dir(project) / "voice_ref.wav").write_bytes(b"user-narrator")
    (paths.voices_dir(project) / "voice_ref.txt").write_text("words\n", encoding="utf-8")

    # Empty pool must not matter when every speaker is pinned.
    empty_pool = tmp_path / "empty-pool"
    empty_pool.mkdir()
    ensure_voice_sample_cast(
        project, ["Narrator"], "Just narration.", pool_dir=empty_pool
    )


def test_materialize_skips_unchanged_sample(tmp_path: Path):
    paths.ensure_project(tmp_path)
    pool = _make_pool(tmp_path)
    project = tmp_path / "proj"
    project.mkdir()
    dest = materialize_speaker_sample(
        project, "Mia", pool=pool, sample_rel="female/ana.mp3", transcript="words"
    )
    converted = dest.parent / "voice_ref.converted.wav"
    converted.write_bytes(b"cached-conversion")
    # Re-materializing the same sample keeps the ffmpeg conversion cache.
    materialize_speaker_sample(
        project, "Mia", pool=pool, sample_rel="female/ana.mp3", transcript="words"
    )
    assert converted.read_bytes() == b"cached-conversion"


def test_ensure_cast_assigns_unique_same_gender(tmp_path: Path, monkeypatch):
    paths.ensure_project(tmp_path)
    pool = _make_pool(tmp_path)
    project = tmp_path / "proj"
    project.mkdir()
    script = "Mia said hello. Fox answered."

    def _choice(seq):
        by_name = {p.name: p for p in seq}
        if "brian.mp3" in by_name:
            return by_name["brian.mp3"]
        if "jessa.mp3" in by_name:
            return by_name["jessa.mp3"]
        return seq[0]

    monkeypatch.setattr(
        "content_machine.voice_samples.random.choice",
        _choice,
    )

    ensure_voice_sample_cast(
        project,
        ["Narrator", "Mia"],
        script,
        pool_dir=pool,
        genders={"Narrator": "male", "Mia": "female"},
    )

    cast = load_cast(project)
    assert cast["Narrator"]["gender"] == "male"
    assert cast["Narrator"]["sample"] == "male/brian.mp3"
    assert cast["Mia"]["gender"] == "female"
    assert cast["Mia"]["sample"] == "female/jessa.mp3"
    assert cast["Narrator"]["sample"] != cast["Mia"]["sample"]

    narr_ref = paths.voices_dir(project) / "voice_ref.mp3"
    mia_ref = paths.voices_dir(project) / "mia" / "voice_ref.mp3"
    assert narr_ref.read_bytes() == b"male-brian"
    assert mia_ref.read_bytes() == b"female-jessa"
    assert "quiet village" in (paths.voices_dir(project) / "voice_ref.txt").read_text(
        encoding="utf-8"
    )
    assert "quiet village" in (paths.voices_dir(project) / "mia" / "voice_ref.txt").read_text(
        encoding="utf-8"
    )


def test_ensure_cast_persists_and_reuses(tmp_path: Path, monkeypatch):
    paths.ensure_project(tmp_path)
    pool = _make_pool(tmp_path)
    project = tmp_path / "proj"
    project.mkdir()
    script = "Story text."

    call_count = {"n": 0}

    def _choice(seq):
        call_count["n"] += 1
        return seq[0]

    monkeypatch.setattr(
        "content_machine.voice_samples.random.choice", _choice
    )

    ensure_voice_sample_cast(
        project,
        ["Narrator"],
        script,
        pool_dir=pool,
        genders={"Narrator": "male"},
    )
    first = load_cast(project)["Narrator"]["sample"]
    assert call_count["n"] == 1

    ensure_voice_sample_cast(
        project,
        ["Narrator"],
        script,
        pool_dir=pool,
        genders={"Narrator": "female"},  # ignored while cast valid
    )
    second = load_cast(project)["Narrator"]["sample"]
    assert second == first
    assert call_count["n"] == 1


def test_new_speaker_gets_unused_same_gender(tmp_path: Path, monkeypatch):
    paths.ensure_project(tmp_path)
    pool = _make_pool(tmp_path)
    project = tmp_path / "proj"
    project.mkdir()
    script = "A story."

    # First assign Narrator → brian (first male alphabetically via choice seq[0]
    # after we control order).
    monkeypatch.setattr(
        "content_machine.voice_samples.random.choice",
        lambda seq: seq[0],
    )
    ensure_voice_sample_cast(
        project,
        ["Narrator"],
        script,
        pool_dir=pool,
        genders={"Narrator": "male"},
    )
    used = load_cast(project)["Narrator"]["sample"]

    ensure_voice_sample_cast(
        project,
        ["Narrator", "Fox"],
        script,
        pool_dir=pool,
        genders={"Fox": "male"},
    )
    cast = load_cast(project)
    assert cast["Narrator"]["sample"] == used
    assert cast["Fox"]["sample"] != used
    assert cast["Fox"]["sample"].startswith("male/")


def test_gender_bucket_exhausted_errors(tmp_path: Path, monkeypatch):
    paths.ensure_project(tmp_path)
    pool = _make_pool(tmp_path)
    # Only one female sample.
    for p in (pool / "female").iterdir():
        if p.name != "jessa.mp3":
            p.unlink()
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.setattr(
        "content_machine.voice_samples.random.choice",
        lambda seq: seq[0],
    )
    with pytest.raises(RuntimeError, match="Not enough female"):
        ensure_voice_sample_cast(
            project,
            ["Narrator", "Mia"],
            "script",
            pool_dir=pool,
            genders={"Narrator": "female", "Mia": "female"},
        )


def test_empty_pool_raises(tmp_path: Path):
    paths.ensure_project(tmp_path)
    pool = tmp_path / "empty_pool"
    pool.mkdir()
    (paths.script(pool)).write_text("hi\n", encoding="utf-8")
    project = tmp_path / "proj"
    project.mkdir()
    with pytest.raises(RuntimeError, match="empty or missing"):
        ensure_voice_sample_cast(
            project, ["Narrator"], "script", pool_dir=pool, genders={}
        )
    assert not cast_path(project).exists()


def test_materialize_and_sample_rel(tmp_path: Path):
    paths.ensure_project(tmp_path)
    pool = _make_pool(tmp_path)
    project = tmp_path / "proj"
    project.mkdir()
    src = pool / "female" / "ana.mp3"
    rel = sample_rel_path(pool, src)
    assert rel == "female/ana.mp3"
    dest = materialize_speaker_sample(
        project,
        "Ana",
        pool=pool,
        sample_rel=rel,
        transcript="hello transcript",
    )
    assert dest.name == "voice_ref.mp3"
    assert dest.read_bytes() == b"female-ana"
    assert (paths.voices_dir(project) / "ana" / "voice_ref.txt").read_text(
        encoding="utf-8"
    ).startswith("hello transcript")


def test_force_reassign_rerolls(tmp_path: Path, monkeypatch):
    paths.ensure_project(tmp_path)
    pool = _make_pool(tmp_path)
    project = tmp_path / "proj"
    project.mkdir()
    seq = {"i": 0}

    def _choice(choices):
        # Alternate first/second male when possible.
        idx = seq["i"] % len(choices)
        seq["i"] += 1
        return choices[idx]

    monkeypatch.setattr(
        "content_machine.voice_samples.random.choice", _choice
    )
    ensure_voice_sample_cast(
        project,
        ["Narrator"],
        "s",
        pool_dir=pool,
        genders={"Narrator": "male"},
    )
    first = load_cast(project)["Narrator"]["sample"]
    ensure_voice_sample_cast(
        project,
        ["Narrator"],
        "s",
        force_reassign=True,
        pool_dir=pool,
        genders={"Narrator": "male"},
    )
    second = load_cast(project)["Narrator"]["sample"]
    assert first != second
    assert first in {"male/adam.mp3", "male/brian.mp3"}
    assert second in {"male/adam.mp3", "male/brian.mp3"}
    assert cast_path(project).is_file()
    data = yaml.safe_load(cast_path(project).read_text(encoding="utf-8"))
    assert "Narrator" in data
