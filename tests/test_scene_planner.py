from content_machine.characters import characters_in_text
from content_machine.models import Scene, SceneManifest, SentenceTiming
from content_machine.scene_planner import (
    _repair_sentence_coverage,
    _resolve_scene,
    _validate_groups,
    _validate_scenes,
)


def test_characters_in_text_no_default_when_unmentioned():
    known = {
        "Fairies": {"name": "Fairies"},
        "Farmer Mybrow": {"name": "Farmer Mybrow"},
    }
    assert characters_in_text("He wished to grow corn and yams.", known) == []


def test_characters_in_text_finds_named_character():
    known = {
        "Fairies": {"name": "Fairies"},
        "Farmer Mybrow": {"name": "Farmer Mybrow"},
    }
    assert characters_in_text("Farmer Mybrow looked for land.", known) == ["Farmer Mybrow"]


def test_validate_scenes_rejects_verbatim_narration():
    scenes = [
        Scene(
            id=0,
            start=0.0,
            end=1.0,
            narration="He wished to grow corn.",
            cue_text="He wished",
            sentence_ids=[0],
            positive_prompt="He wished to grow corn.",
        ),
        Scene(
            id=1,
            start=1.0,
            end=2.0,
            narration="He found a forest.",
            cue_text="He found",
            sentence_ids=[1],
            positive_prompt="Wide shot of a forest edge. Soft daylight. 16:9. Cartoon style. Constraints: path only.",
        ),
    ]
    try:
        _validate_scenes(scenes)
        assert False, "expected validation failure"
    except RuntimeError as exc:
        assert "copied narration" in str(exc)


def test_validate_groups_requires_full_coverage():
    try:
        _validate_groups([[0, 1]], [0, 1, 2])
    except RuntimeError as exc:
        assert "missed" in str(exc)
    else:
        assert False, "expected missing id error"


def test_validate_groups_rejects_duplicate_ids():
    try:
        _validate_groups([[0, 1], [1, 2]], [0, 1, 2])
    except RuntimeError as exc:
        assert "more than once" in str(exc)
    else:
        assert False, "expected duplicate id error"


def test_repair_sentence_coverage_raises_on_gaps():
    sentences = [
        SentenceTiming(id=0, text="a", start=0.0, end=1.0),
        SentenceTiming(id=1, text="b", start=1.0, end=2.0),
        SentenceTiming(id=2, text="c", start=2.0, end=3.0),
    ]
    scenes = [
        Scene(
            id=0,
            start=0.0,
            end=1.0,
            narration="a",
            sentence_ids=[0],
            action="visual a",
            positive_prompt="visual a",
            cue_text="a",
        ),
        Scene(
            id=1,
            start=2.0,
            end=3.0,
            narration="c",
            sentence_ids=[2],
            action="visual c",
            positive_prompt="visual c",
            cue_text="c",
        ),
    ]
    try:
        _repair_sentence_coverage(scenes, sentences, {})
        assert False, "expected missing id error"
    except RuntimeError as exc:
        assert "missed sentence ids" in str(exc)


def test_resolve_scene_by_index_filename_and_id():
    manifest = SceneManifest(
        scenes=[
            Scene(
                id=0,
                start=0.0,
                end=1.0,
                narration="a",
                sentence_ids=[0],
                positive_prompt="p0",
                cue_text="a",
            ),
            Scene(
                id=8,
                start=8.0,
                end=9.0,
                narration="h",
                sentence_ids=[8],
                positive_prompt="p8",
                cue_text="h",
            ),
        ]
    )
    assert _resolve_scene(manifest, "#1").id == 0
    assert _resolve_scene(manifest, "2").id == 8
    assert _resolve_scene(manifest, "scene_008").id == 8
    assert _resolve_scene(manifest, "scene_8").id == 8
    try:
        _resolve_scene(manifest, "scene_99")
        assert False, "expected missing id"
    except ValueError as exc:
        assert "99" in str(exc)
