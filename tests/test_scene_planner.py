from content_machine import paths
from content_machine.characters import characters_in_text
from content_machine.models import Scene, SceneManifest, SentenceTiming
from content_machine.scene_planner import (
    _assemble_scene,
    _chunk_script_text,
    _chunk_sentences_for_cues,
    _cue_chunk_user_payload,
    _detail_payload,
    _extract_scene_detail,
    _generate_story_bible,
    _normalize_story_bible,
    _parse_cues,
    _prompt_fits_context,
    _repair_sentence_coverage,
    _resolve_scene,
    _validate_groups,
    _validate_scenes,
    _validate_story_bible,
    _windowed_scene_map,
    load_story_bible,
    plan_story_bible,
)


def test_assemble_scene_keeps_character_tokens():
    detail = {
        "characters": ["Hare"],
        "positive_prompt": "1. Subject: Character A: [hare], standing.",
    }
    project_chars = {"Hare": {"name": "Hare", "description": "white fur"}}
    characters = {"Hare": "white fur"}
    scene = _assemble_scene(
        detail,
        project_chars,
        characters,
        index=0,
        cue_text="cue",
        narration="narration",
        start=0.0,
        end=1.0,
        sentence_ids=[0],
    )
    assert "[hare]" in scene.positive_prompt
    assert "white fur" not in scene.positive_prompt


def test_assemble_scene_strips_llm_inlined_sheets_to_tokens():
    detail = {
        "characters": ["Hare"],
        "positive_prompt": "1. Subject: Character A: Hare (white fur), standing.",
    }
    project_chars = {"Hare": {"name": "Hare", "description": "white fur"}}
    characters = {"Hare": "white fur"}
    scene = _assemble_scene(
        detail,
        project_chars,
        characters,
        index=0,
        cue_text="cue",
        narration="narration",
        start=0.0,
        end=1.0,
        sentence_ids=[0],
    )
    assert "[hare]" in scene.positive_prompt.lower()
    assert "white fur" not in scene.positive_prompt


def test_extract_scene_detail_accepts_wrapped_and_flat():
    wrapped = {
        "scene": {
            "characters": ["Fox"],
            "positive_prompt": "1. Subject: Character A: [fox]",
        }
    }
    flat = {
        "characters": ["Fox"],
        "positive_prompt": "1. Subject: Character A: [fox]",
    }
    assert _extract_scene_detail(wrapped)["positive_prompt"].startswith("1. Subject")
    assert _extract_scene_detail(flat)["positive_prompt"].startswith("1. Subject")
    assert _extract_scene_detail({}) == {}
    assert _extract_scene_detail(None) == {}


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


def test_chunk_sentences_for_cues_respects_char_budget():
    sentences = [
        SentenceTiming(id=i, text=("word " * 20).strip(), start=float(i), end=float(i) + 0.9)
        for i in range(40)
    ]
    chunks = _chunk_sentences_for_cues(sentences, max_chars=500)
    assert len(chunks) >= 2
    assert sum(len(c) for c in chunks) == 40
    for chunk in chunks:
        size = sum(
            len(f"[{s.start:.1f}-{s.end:.1f}s] {s.text.strip()}") + 1 for s in chunk
        )
        # First sentence in a chunk may alone exceed max_chars; others must fit.
        if len(chunk) > 1:
            assert size <= 500 + 80  # small slack for the last accepted line


def test_parse_cues_accepts_string_or_object():
    assert _parse_cues({"cues": ["Hello world", {"cue_text": "the Fox"}]}) == [
        "Hello world",
        "the Fox",
    ]


def test_parse_cues_accepts_bare_list_from_truncated_wrapper():
    """When outer {"cues":...} is truncated, json repair may yield the inner list."""
    assert _parse_cues(
        [
            {"cue_text": "I am Chiedza.", "visual": "ignore me"},
            {"cue_text": "Baba raised me alone"},
        ]
    ) == ["I am Chiedza.", "Baba raised me alone"]


def test_parse_json_repairs_truncated_cues_object():
    from content_machine.llm_client import _parse_json

    # Missing final } after the cues array (seen with Gemma mid-stream cutoff).
    raw = (
        '```json\n{"cues": [{"cue_text": "I am Chiedza."}, '
        '{"cue_text": "finish my chores."}]\n```'
    )
    parsed = _parse_json(raw)
    assert isinstance(parsed, dict)
    assert _parse_cues(parsed) == ["I am Chiedza.", "finish my chores."]


def test_windowed_scene_map_keeps_neighbors():
    scene_map = [{"index": i, "cue_text": str(i)} for i in range(10)]
    window = _windowed_scene_map(scene_map, 5, radius=2)
    assert [s["index"] for s in window] == [3, 4, 5, 6, 7]
    assert [s["index"] for s in _windowed_scene_map(scene_map, 0, radius=2)] == [0, 1, 2]


def _sample_bible() -> dict:
    return {
        "acts": [{"name": "Open", "summary": "Village morning", "approx_start_sec": 0, "approx_end_sec": 60}],
        "character_entrances": [{"name": "Hare", "around": "opening", "note": "first"}],
        "locations": [{"name": "village", "visual": "dusty path"}],
        "emotional_arc": ["hope"],
        "visual_motifs": ["dust light"],
        "cut_guidance": ["Cut on entrances"],
    }


def test_normalize_and_validate_story_bible():
    raw = {"acts": [], "character_entrances": [], "locations": []}
    norm = _normalize_story_bible(raw)
    assert norm["emotional_arc"] == []
    assert norm["visual_motifs"] == []
    assert norm["cut_guidance"] == []
    # Generation normalizes like the cached-load path: missing keys become
    # empty lists instead of a hard failure…
    partial = _validate_story_bible({"acts": [{"name": "Open"}]})
    assert partial["acts"] and partial["cut_guidance"] == []
    # …but a bible with no usable content at all is rejected.
    try:
        _validate_story_bible({"acts": []})
        assert False, "expected no-content rejection"
    except RuntimeError as exc:
        assert "no usable content" in str(exc)


def test_plan_story_bible_cache_hit(tmp_path, monkeypatch):
    paths.ensure_project(tmp_path)
    bible = _sample_bible()
    (paths.story_bible(tmp_path)).write_text(__import__("json").dumps(bible))
    called: list[bool] = []

    def boom(*_a, **_k):
        called.append(True)
        raise AssertionError("LLM should not run on cache hit")

    monkeypatch.setattr(
        "content_machine.scene_planner._generate_story_bible", boom
    )
    sentences = [SentenceTiming(id=0, text="Hello world.", start=0.0, end=1.0)]
    out = plan_story_bible(
        tmp_path,
        sentences=sentences,
        characters={"Hare": "fur"},
        style="ink",
        force=False,
    )
    assert out["acts"][0]["name"] == "Open"
    assert called == []
    assert load_story_bible(tmp_path) is not None


def test_plan_story_bible_force_rebuilds(tmp_path, monkeypatch):
    paths.ensure_project(tmp_path)
    old = _sample_bible()
    (paths.story_bible(tmp_path)).write_text(__import__("json").dumps(old))
    fresh = dict(old)
    fresh["acts"] = [{"name": "New", "summary": "x", "approx_start_sec": 0, "approx_end_sec": 1}]

    monkeypatch.setattr(
        "content_machine.scene_planner._generate_story_bible",
        lambda **_k: fresh,
    )
    out = plan_story_bible(
        tmp_path,
        sentences=[SentenceTiming(id=0, text="Hi.", start=0.0, end=1.0)],
        characters={},
        style="ink",
        force=True,
    )
    assert out["acts"][0]["name"] == "New"
    assert load_story_bible(tmp_path)["acts"][0]["name"] == "New"


def test_generate_story_bible_chunks_when_context_tiny(monkeypatch):
    calls: list[str] = []

    class FakeClient:
        def complete_json(self, system, user, retries=2, max_tokens=None):
            calls.append(system[:40])
            data = __import__("json").loads(user)
            if "partial_bibles" in data:
                return _sample_bible()
            return _sample_bible()

    monkeypatch.setattr("content_machine.scene_planner.LLMClient", FakeClient)
    script = ("Sentence one is here. " * 80).strip()
    bible = _generate_story_bible(
        script=script,
        characters={"Hare": "fur"},
        style="ink",
        n_ctx=1200,
        script_chunk_chars=400,
    )
    assert bible["visual_motifs"]
    assert len(calls) >= 2  # partials + merge (or multiple partials)


def test_chunk_script_text_splits_long_script():
    script = "Alpha. Bravo. Charlie. Delta. Echo. Foxtrot."
    chunks = _chunk_script_text(script, max_chars=20)
    assert len(chunks) >= 2
    assert "".join(c.replace(" ", "") for c in chunks) == script.replace(" ", "")


def test_prompt_fits_context_heuristic():
    assert _prompt_fits_context("sys", "user", n_ctx=16384)
    assert not _prompt_fits_context("x" * 50000, "y" * 50000, n_ctx=16384)


def test_cue_payload_includes_story_bible():
    chunk = [
        SentenceTiming(id=0, text="Hello world tonight.", start=0.0, end=1.0),
        SentenceTiming(id=1, text="The fox ran.", start=1.0, end=2.0),
    ]
    bible = _sample_bible()
    payload = _cue_chunk_user_payload(
        chunk=chunk,
        chunk_i=0,
        chunk_count=1,
        characters={"Fox": "red"},
        style="ink",
        audio_duration=10.0,
        chunk_max=3,
        max_hold_sec=7.0,
        story_bible=bible,
        previous_cues=None,
    )
    assert payload["story_bible"] is bible
    assert "timed_lines" in payload


def test_detail_payload_includes_story_bible():
    bible = _sample_bible()
    payload = _detail_payload(
        style_data={"style_prompt": "ink wash", "director_defaults": ""},
        characters={"Fox": "red fur"},
        scene_map=[
            {"index": 0, "cue_text": "Hello", "narration": "Hello world", "start": 0, "end": 1}
        ],
        story_bible=bible,
        index=0,
        total=1,
        cue_text="Hello",
        narration="Hello world",
        start=0.0,
        end=1.0,
        sentence_ids=[0],
    )
    assert payload["story_bible"] is bible
    assert "scene_map_window" in payload
    assert "full_script" not in payload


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


def _beat(i: int, cue: str, start: float, end: float) -> dict:
    return {
        "index": i,
        "cue_text": cue,
        "narration": f"narration {i}",
        "sentence_ids": [i],
        "start": start,
        "end": end,
        "word_index": i * 3,
    }


def _partial_scene(i: int, cue: str, start: float, end: float) -> Scene:
    return Scene(
        id=i,
        start=start,
        end=end,
        narration=f"narration {i}",
        cue_text=cue,
        sentence_ids=[i],
        positive_prompt=f"prompt {i}",
    )


def test_detail_scenes_rejects_partial_diverging_from_beats(tmp_path, monkeypatch):
    paths.ensure_project(tmp_path)
    """Stale partial scenes checkpointed against an older cue plan must be
    re-detailed, not silently stitched into the new manifest."""
    from content_machine.scene_planner import _detail_scenes, _save_partial_scenes

    beat_specs = [_beat(0, "new cue zero", 0.0, 3.0), _beat(1, "new cue one", 3.0, 6.0)]
    _save_partial_scenes(
        tmp_path,
        [
            _partial_scene(0, "old cue zero", 0.0, 4.0),
            _partial_scene(1, "old cue one", 4.0, 8.0),
        ],
    )
    detailed: list[int] = []

    def fake_detail(**kwargs):
        detailed.append(kwargs["index"])
        return _partial_scene(
            kwargs["index"], kwargs["cue_text"], kwargs["start"], kwargs["end"]
        )

    monkeypatch.setattr(
        "content_machine.scene_planner._detail_one_scene", fake_detail
    )
    scenes = _detail_scenes(
        beat_specs,
        {"style_prompt": "ink"},
        {},
        {},
        story_bible=_sample_bible(),
        project_dir=tmp_path,
        force=False,
    )
    assert detailed == [0, 1]  # both re-detailed, nothing stale reused
    assert [s.cue_text for s in scenes] == ["new cue zero", "new cue one"]


def test_detail_scenes_resumes_matching_partial(tmp_path, monkeypatch):
    paths.ensure_project(tmp_path)
    from content_machine.scene_planner import _detail_scenes, _save_partial_scenes

    beat_specs = [_beat(0, "cue zero", 0.0, 3.0), _beat(1, "cue one", 3.0, 6.0)]
    _save_partial_scenes(tmp_path, [_partial_scene(0, "cue zero", 0.0, 3.0)])
    detailed: list[int] = []

    def fake_detail(**kwargs):
        detailed.append(kwargs["index"])
        return _partial_scene(
            kwargs["index"], kwargs["cue_text"], kwargs["start"], kwargs["end"]
        )

    monkeypatch.setattr(
        "content_machine.scene_planner._detail_one_scene", fake_detail
    )
    scenes = _detail_scenes(
        beat_specs,
        {"style_prompt": "ink"},
        {},
        {},
        story_bible=_sample_bible(),
        project_dir=tmp_path,
        force=False,
    )
    assert detailed == [1]  # scene 0 came from the matching partial
    assert len(scenes) == 2


def test_cue_plan_cache_invalidated_by_fingerprint(tmp_path):
    paths.ensure_project(tmp_path)
    from content_machine.scene_planner import (
        _load_cue_plan,
        _save_cue_plan,
    )

    beats = [_beat(0, "cue zero", 0.0, 3.0)]
    _save_cue_plan(tmp_path, beats, fingerprint="align-hash-a:auto")
    assert _load_cue_plan(tmp_path, fingerprint="align-hash-a:auto") is not None
    # Different alignment or max_scenes → stale, must replan.
    assert _load_cue_plan(tmp_path, fingerprint="align-hash-b:auto") is None
    assert _load_cue_plan(tmp_path, fingerprint="align-hash-a:5") is None


def test_drop_unresolvable_cues_keeps_order_and_warns():
    from content_machine.models import ScriptWordTiming
    from content_machine.scene_planner import _drop_unresolvable_cues

    words = [
        ScriptWordTiming(
            index=i, word=w, start=i * 0.5, end=i * 0.5 + 0.4, sentence_id=0, surface=w
        )
        for i, w in enumerate(["the", "fox", "ran", "far", "away", "home"])
    ]
    kept = _drop_unresolvable_cues(
        ["the fox", "not in script", "far away"], words
    )
    assert kept == ["the fox", "far away"]
