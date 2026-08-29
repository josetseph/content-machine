from __future__ import annotations

import json
from pathlib import Path

import pytest

from content_machine import paths
from content_machine.dialogue_planner import (
    NARRATOR_SPEAKER,
    apply_structural_continuation,
    find_quote_spans,
    infer_speakers_llm,
    match_known_character,
    merge_seed_speakers,
    narrator_only_turns,
    normalize_script_tokens,
    plan_dialogue_from_quotes,
    script_has_quoted_dialogue,
    unify_speakers_to_known,
    validate_dialogue_turns,
)
from content_machine.speaker_voices import (
    is_narrator,
    resolve_speaker_voice,
    speaker_ref_dir,
    unique_speakers,
)
from content_machine.voice_client import QwenTtsClient


def test_normalize_script_tokens_ignores_punctuation():
    assert normalize_script_tokens("Hello, world!") == ["hello", "world"]
    assert normalize_script_tokens('He said: "Hi."') == ["he", "said", "hi"]


def test_validate_dialogue_turns_accepts_exact_slices():
    script = 'Once upon a time. "Hello," said Fox. The end.'
    turns = [
        {"speaker": "Narrator", "text": "Once upon a time. "},
        {"speaker": "Fox", "text": '"Hello,"'},
        {"speaker": "Narrator", "text": " said Fox. The end."},
    ]
    cleaned = validate_dialogue_turns(script, turns)
    assert cleaned[1]["speaker"] == "Fox"
    assert "".join(t["text"] for t in cleaned) == script


def test_validate_dialogue_turns_rejects_paraphrase():
    script = "Once upon a time the fox ran."
    turns = [
        {"speaker": "Narrator", "text": "Long ago a fox ran."},
    ]
    with pytest.raises(RuntimeError, match="token mismatch"):
        validate_dialogue_turns(script, turns)


def test_validate_dialogue_turns_requires_narrator():
    with pytest.raises(RuntimeError, match="Narrator"):
        validate_dialogue_turns(
            "Hi there friend",
            [{"speaker": "Fox", "text": "Hi there friend"}],
        )


def test_narrator_only_turns():
    script = "Just prose with no quotes."
    turns = narrator_only_turns(script)
    assert turns == [{"speaker": NARRATOR_SPEAKER, "text": script}]
    validate_dialogue_turns(script, turns)


def test_find_quote_spans_curly_and_straight():
    script = (
        "Intro. ‘Hello,’ said Mia. "
        'Then Bob said, "Hi there." The end.'
    )
    spans = find_quote_spans(script)
    assert len(spans) == 2
    assert spans[0].text.startswith("‘")
    assert spans[1].text.startswith('"')
    assert script_has_quoted_dialogue(script)
    assert not script_has_quoted_dialogue("No quotes here.")


def test_find_quote_spans_curly_apostrophe_mid_word():
    script = "‘Don’t worry, it’s fine,’ said the fox. Calm returned."
    spans = find_quote_spans(script)
    assert len(spans) == 1
    assert spans[0].text == "‘Don’t worry, it’s fine,’"


def test_find_quote_spans_unclosed_stops_at_paragraph_not_next_quote():
    """Missing closer must not swallow the next paragraph's dialogue opener."""
    script = (
        'She said, "Do it quickly, before the second wife comes.\n\n'
        'But despite that, whispers grew. "Infertile," they said.\n\n'
        '"Barren."\n\n'
        "The end."
    )
    spans = find_quote_spans(script)
    texts = [s.text for s in spans]
    assert texts == [
        '"Do it quickly, before the second wife comes.',
        '"Infertile,"',
        '"Barren."',
    ]
    assert not any(t.strip('"').strip() == "" for t in texts)


def test_find_quote_spans_drops_empty_interior():
    script = 'Lead-in "" between empties "ok" done.'
    # Only the real quote should survive (empty "" dropped).
    spans = find_quote_spans(script)
    assert [s.text for s in spans] == ['"ok"']


def test_match_known_character_token_overlap_not_role_maps():
    known = ["Captain Ruiz", "Dr. Okonkwo", "AI Core"]
    assert match_known_character("Captain Ruiz", known) == "Captain Ruiz"
    assert match_known_character("Ruiz", known) == "Captain Ruiz"
    assert match_known_character("Dr Okonkwo", known) == "Dr. Okonkwo"
    # No fairy-tale aliasing: "prince" must not invent Princess/Prince.
    assert match_known_character("Prince", known) is None


def test_match_known_character_plurals_and_articles():
    known = ["The Maid", "The Prince (Wolf)", "Princess Yaa"]
    assert match_known_character("One Of The Maids", known) == "The Maid"
    assert match_known_character("the maid", known) == "The Maid"
    assert match_known_character("Prince", known) == "The Prince (Wolf)"
    assert match_known_character("Princess", known) == "Princess Yaa"


def test_merge_seed_prefers_known_over_raw_seed():
    known = ["The Maid", "The Prince (Wolf)"]
    # Seed is free-form; LLM fill resolves to known — prefer known fill.
    assert merge_seed_speakers(
        ["One Of The Maids", ""],
        ["The Maid", "The Prince (Wolf)"],
        known,
    ) == ["The Maid", "The Prince (Wolf)"]


def test_unify_speakers_lexical_then_llm(monkeypatch):
    known = ["The Maid", "The Prince (Wolf)", "Princess Yaa"]
    speakers = ["One Of The Maids", "Her New Husband", "Princess Yaa"]

    def fake_aliases(unknown, known_chars, *, max_attempts=2):
        assert "Her New Husband" in unknown
        assert "One Of The Maids" not in unknown  # lexical already matched
        return {"Her New Husband": "The Prince (Wolf)"}

    monkeypatch.setattr(
        "content_machine.dialogue_planner.infer_speaker_aliases_llm",
        fake_aliases,
    )
    out = unify_speakers_to_known(speakers, known, use_llm=True)
    assert out == ["The Maid", "The Prince (Wolf)", "Princess Yaa"]


def test_structural_continuation_same_paragraph_only():
    script = (
        "Intro.\n\n"
        "‘First,’ she said, ‘and second.’\n\n"
        "‘Different paragraph,’ said Bob."
    )
    spans = find_quote_spans(script)
    assert len(spans) == 3
    filled = apply_structural_continuation(
        script, spans, ["Mia", "", "Bob"]
    )
    assert filled == ["Mia", "Mia", "Bob"]


def test_plan_dialogue_from_quotes_exact_and_multi_speaker_modern():
    script = (
        "Maya checked the clock.\n\n"
        "‘Are you ready?’ asked Maya.\n\n"
        "‘Almost,’ said Jordan.\n\n"
        "They left."
    )
    turns = plan_dialogue_from_quotes(
        script,
        known=["Maya", "Jordan"],
        speakers=["Maya", "Jordan"],
        use_llm=False,
    )
    assert "".join(t["text"] for t in turns) == script
    speakers = [t["speaker"] for t in turns if t["speaker"] != NARRATOR_SPEAKER]
    assert speakers == ["Maya", "Jordan"]


def test_plan_dialogue_from_quotes_scifi_with_mocked_llm(monkeypatch):
    script = (
        "On the bridge of the Orion, alarms pulsed.\n\n"
        "‘Seal the bay,’ ordered Captain Ruiz.\n\n"
        "‘Already done,’ replied Dr. Okonkwo, "
        "‘but the core is still unstable.’\n\n"
        "The AI Core chimed. ‘Recommend evacuation.’"
    )
    spans = find_quote_spans(script)
    assert len(spans) == 4

    def fake_llm(script_text, quote_spans, *, known, seed_speakers=None, max_attempts=3):
        assert known == ["AI Core", "Captain Ruiz", "Dr. Okonkwo"]
        assert len(quote_spans) == 4
        return ["Captain Ruiz", "Dr. Okonkwo", "Dr. Okonkwo", "AI Core"]

    monkeypatch.setattr(
        "content_machine.dialogue_planner.infer_speakers_llm",
        fake_llm,
    )
    turns = plan_dialogue_from_quotes(
        script,
        known=["AI Core", "Captain Ruiz", "Dr. Okonkwo"],
        use_llm=True,
    )
    assert "".join(t["text"] for t in turns) == script
    spoken = [t["speaker"] for t in turns if t["speaker"] != NARRATOR_SPEAKER]
    assert spoken == ["Captain Ruiz", "Dr. Okonkwo", "Dr. Okonkwo", "AI Core"]


def test_plan_dialogue_requires_speakers_or_llm():
    script = 'He said, "Hello there."'
    with pytest.raises(RuntimeError, match="requires speaker names"):
        plan_dialogue_from_quotes(script, use_llm=False)


def test_infer_speakers_llm_retries_then_raises(monkeypatch):
    script = 'Sam said, "Go." Then Lee said, "Stay."'
    spans = find_quote_spans(script)
    assert len(spans) == 2

    calls = {"n": 0}

    class FakeClient:
        def require_configured_model(self):
            return None

        def complete_json(self, system, user):
            calls["n"] += 1
            # Wrong length every time.
            return {"speakers": ["Sam"]}

    monkeypatch.setattr(
        "content_machine.dialogue_planner.LLMClient",
        FakeClient,
    )
    with pytest.raises(RuntimeError, match="failed after 2"):
        infer_speakers_llm(script, spans, known=["Sam", "Lee"], max_attempts=2)
    assert calls["n"] == 2


def test_infer_speakers_llm_accepts_valid_payload(monkeypatch):
    script = 'Sam said, "Go." Then Lee said, "Stay."'
    spans = find_quote_spans(script)

    class FakeClient:
        def require_configured_model(self):
            return None

        def complete_json(self, system, user):
            return {"speakers": ["Sam", "Lee"]}

    monkeypatch.setattr(
        "content_machine.dialogue_planner.LLMClient",
        FakeClient,
    )
    names = infer_speakers_llm(script, spans, known=["Sam", "Lee"])
    assert names == ["Sam", "Lee"]


def test_infer_speakers_llm_accepts_index_map_for_gaps(monkeypatch):
    script = 'Sam said, "Go." Then Lee said, "Stay." Then Sam, "Again."'
    spans = find_quote_spans(script)
    assert len(spans) == 3

    class FakeClient:
        def require_configured_model(self):
            return None

        def complete_json(self, system, user):
            payload = json.loads(user)
            assert payload["quotes_needing_speakers"][0]["index"] == 1
            return {"speakers": {"1": "Lee"}}

    monkeypatch.setattr(
        "content_machine.dialogue_planner.LLMClient",
        FakeClient,
    )
    names = infer_speakers_llm(
        script,
        spans,
        known=["Sam", "Lee"],
        seed_speakers=["Sam", "", "Sam"],
    )
    assert names == ["Sam", "Lee", "Sam"]


def test_infer_speakers_llm_tolerates_off_by_one_array(monkeypatch):
    script = 'Sam said, "Go." Then Lee said, "Stay."'
    spans = find_quote_spans(script)

    class FakeClient:
        def require_configured_model(self):
            return None

        def complete_json(self, system, user):
            return {"speakers": ["Sam", "Lee", "Extra"]}

    monkeypatch.setattr(
        "content_machine.dialogue_planner.LLMClient",
        FakeClient,
    )
    names = infer_speakers_llm(script, spans, known=["Sam", "Lee"])
    assert names == ["Sam", "Lee"]


def test_speaker_ref_dir_narrator_vs_character(tmp_path: Path):
    paths.ensure_project(tmp_path)
    assert speaker_ref_dir(tmp_path, "Narrator") == paths.voices_dir(tmp_path)
    assert speaker_ref_dir(tmp_path, "Ananse") == paths.voices_dir(tmp_path) / "ananse"
    assert is_narrator("Narrator")
    assert not is_narrator("Ananse")


def test_unique_speakers_preserves_order():
    turns = [
        {"speaker": "Narrator", "text": "a"},
        {"speaker": "Fox", "text": "b"},
        {"speaker": "Narrator", "text": "c"},
        {"speaker": "fox", "text": "d"},
    ]
    assert unique_speakers(turns) == ["Narrator", "Fox"]


def test_resolve_speaker_requires_voice_ref(tmp_path: Path):
    paths.ensure_project(tmp_path)
    with pytest.raises(RuntimeError, match="No voice_ref"):
        resolve_speaker_voice(tmp_path, "Fox")


def test_resolve_speaker_with_ref(tmp_path: Path):
    paths.ensure_project(tmp_path)
    slug_dir = paths.voices_dir(tmp_path) / "fox"
    slug_dir.mkdir(parents=True, exist_ok=True)
    (slug_dir / "voice_ref.wav").write_bytes(b"RIFF")
    (slug_dir / "voice_ref.txt").write_text("Hello sample.\n", encoding="utf-8")

    sv = resolve_speaker_voice(tmp_path, "Fox", seed_override=7)
    assert sv.ref_cache_dir == slug_dir
    assert sv.seed == 7
    assert sv.language == "English"


def test_generate_voice_turns_switches_refs(tmp_path: Path, monkeypatch):
    paths.ensure_project(tmp_path)
    narr = paths.voices_dir(tmp_path)
    fox = paths.voices_dir(tmp_path) / "fox"
    narr.mkdir(parents=True, exist_ok=True)
    fox.mkdir(parents=True, exist_ok=True)
    (narr / "voice_ref.wav").write_bytes(b"RIFF")
    (narr / "voice_ref.txt").write_text("Narrator sample.\n", encoding="utf-8")
    (fox / "voice_ref.wav").write_bytes(b"RIFF")
    (fox / "voice_ref.txt").write_text("Fox sample.\n", encoding="utf-8")

    dest = paths.narration(tmp_path)
    client = QwenTtsClient()

    prompts_created: list[str] = []
    clone_calls: list[str] = []

    class FakeClone:
        def create_voice_clone_prompt(self, **kwargs):
            prompts_created.append(str(kwargs.get("ref_audio")))
            return {"prompt": len(prompts_created)}

        def generate_voice_clone(self, **kwargs):
            text = kwargs.get("text")
            if isinstance(text, list):
                clone_calls.extend(text)
                wavs = [__import__("numpy").zeros(100, dtype="float32") for _ in text]
            else:
                clone_calls.append(str(text))
                wavs = [__import__("numpy").zeros(100, dtype="float32")]
            return wavs, 24000

    monkeypatch.setattr(client, "base_model_path", lambda: Path("/fake/base"))
    monkeypatch.setattr(client, "_load", lambda path: FakeClone())

    def fake_write(wav, sr, dest_path):
        dest_path.write_bytes(b"mp3")
        return dest_path

    monkeypatch.setattr(
        "content_machine.voice_client._write_audio",
        fake_write,
    )
    monkeypatch.setattr(
        "content_machine.voice_client._unload_model",
        lambda model: None,
    )

    path, elapsed = client.generate_voice_turns(
        turns=[
            {
                "speaker": "Narrator",
                "text": "Once upon a time.",
                "ref_cache_dir": narr,
                "language": "English",
                "seed": 1,
            },
            {
                "speaker": "Fox",
                "text": "Hello there.",
                "ref_cache_dir": fox,
                "language": "English",
                "seed": 2,
            },
        ],
        dest=dest,
        force=True,
    )
    assert path == dest
    assert dest.exists()
    assert len(prompts_created) == 2
    assert clone_calls == ["Once upon a time.", "Hello there."]
    assert elapsed >= 0


def test_find_quote_spans_space_before_closer_stays_closed():
    """A closing `"` after a space (`"Wait — " he said`) must close the quote —
    misreading it as an opener sent narration to a character voice in TTS."""
    spans = find_quote_spans(
        '"Wait — " he said, and the room went quiet.\n\nMore narration follows.'
    )
    assert [s.text for s in spans] == ['"Wait — "']

    spans2 = find_quote_spans('She sighed, "Well… " and walked away. More narration.')
    assert [s.text for s in spans2] == ['"Well… "']
