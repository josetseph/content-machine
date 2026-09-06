from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from content_machine import paths
from content_machine.punctuate import (
    _is_external_path,
    _peel_quotes,
    normalize_punct_label,
    overlap_chunks,
    prediction_to_text,
    preprocess_words,
    punctuate_text,
    restore_plain_segment,
)
from content_machine.speaker_voices import SpeakerVoice


def _comma_after(target: str):
    def restore(words: list[str]) -> list[list[object]]:
        tagged = []
        for w in words:
            label = "," if w.lower().strip("\"'") == target.lower() else "0"
            tagged.append([w, label, 1.0])
        return tagged

    return restore


def test_preprocess_keeps_numbers_and_apostrophes():
    words = preprocess_words("Ananse's 1,000 birds. Hello, world!")
    assert words == ["Ananse's", "1,000", "birds", "Hello", "world"]


def test_preprocess_strips_dashes_to_spaces():
    words = preprocess_words("Wait — he said")
    assert words == ["Wait", "he", "said"]


def test_prediction_to_text_appends_marks():
    tagged = [["Hello", "0", 1.0], ["world", ".", 1.0], ["How", "0", 1.0], ["are", "?"]]
    assert prediction_to_text(tagged) == "Hello world. How are?"


def test_normalize_punct_label_strips_prefixes():
    assert normalize_punct_label("LABEL_0") == "0"
    assert normalize_punct_label("B-.") == "."
    assert normalize_punct_label(",") == ","


def test_overlap_chunks_steps_by_n_minus_stride():
    words = [str(i) for i in range(10)]
    chunks = overlap_chunks(words, 6, 2)
    assert chunks[0] == ["0", "1", "2", "3", "4", "5"]
    assert chunks[1] == ["4", "5", "6", "7", "8", "9"]


def test_peel_quotes_straight_and_curly():
    assert _peel_quotes('"Hello there."') == ('"', '"', "Hello there.")
    assert _peel_quotes("“Hi”") == ("“", "”", "Hi")


def test_punctuate_text_adds_commas_inside_quotes():
    text = 'He said "hello there friend" and left.'
    out = punctuate_text(text, restore_words=_comma_after("there"))
    assert '"hello there, friend"' in out
    assert "said" in out
    from content_machine.dialogue_planner import normalize_script_tokens

    assert normalize_script_tokens(text) == normalize_script_tokens(out)


def test_punctuate_text_keeps_paragraph_breaks():
    text = (
        "Once upon a time in a happy village there was plenty of food water peace\n\n"
        "Next the birds flew far away looking for leftover grain in the fields today"
    )
    out = punctuate_text(text, restore_words=_comma_after("time"))
    assert "\n\n" in out
    assert "time," in out.split("\n\n")[0]


def test_skips_already_punctuated_prose():
    text = (
        "Once upon a time, in a village, there was food. "
        "Then the rain stopped. A drought began."
    )
    out = punctuate_text(text, restore_words=_comma_after("time"))
    assert out == text


def test_restores_run_on_without_periods():
    text = (
        "Once upon a time in a happy village there was plenty of food "
        "water peace and friendship and then the rain stopped"
    )
    out = punctuate_text(text, restore_words=_comma_after("time"))
    assert "time," in out
    from content_machine.dialogue_planner import normalize_script_tokens

    assert normalize_script_tokens(text) == normalize_script_tokens(out)


def test_restore_falls_back_when_words_change():
    def bad(words: list[str]) -> list[list[object]]:
        return [["nope", "0", 1.0]]

    original = (
        "Once upon a time in a happy village there was plenty of food "
        "water peace and friendship"
    )
    assert restore_plain_segment(original, bad) == original


def test_is_external_path_requires_volumes():
    assert _is_external_path(Path("/Volumes/NAS/Projects/models/fullstop"))
    assert not _is_external_path(Path("/Users/josetseph/.cache/huggingface"))
    assert not _is_external_path(Path.home() / ".cache" / "huggingface")


def test_ensure_rejects_home_cache(monkeypatch, tmp_path: Path):
    paths.ensure_project(tmp_path)
    from content_machine import punctuate as punct_mod

    monkeypatch.setattr(punct_mod, "punctuation_model_path", lambda: tmp_path / "model")
    with pytest.raises(RuntimeError, match="external drive"):
        punct_mod.ensure_punctuation_model()


def test_generate_voice_punctuates_turns_before_tts(tmp_path: Path):
    paths.ensure_project(tmp_path)
    from content_machine.pipeline import generate_voice_for_project

    (paths.script(tmp_path)).write_text("Hello world how are you\n")
    captured: dict = {}

    def fake_punctuate(texts: list[str]) -> list[str]:
        captured["in"] = list(texts)
        return ["Hello, world. How are you?"]

    class FakeClient:
        def require_base_model_path(self) -> Path:
            return tmp_path / "tts"

        def health_check(self) -> bool:
            return True

        def generate_voice_turns(self, *, turns, dest, force):
            captured["tts"] = turns
            dest.write_bytes(b"mp3")
            return dest, 0.1

    voice = SpeakerVoice(
        speaker="Narrator",
        ref_cache_dir=paths.voices_dir(tmp_path),
        language="English",
        seed=1,
    )

    with (
        patch("content_machine.pipeline.existing_audio", return_value=None),
        patch(
            "content_machine.dialogue_planner.ensure_dialogue_script",
            return_value={
                "turns": [{"speaker": "Narrator", "text": "Hello world how are you"}]
            },
        ),
        patch("content_machine.voice_samples.ensure_voice_sample_cast"),
        patch(
            "content_machine.speaker_voices.resolve_speaker_voice",
            return_value=voice,
        ),
        patch("content_machine.pipeline.unload_llm_models"),
        patch("content_machine.punctuate.punctuation_enabled", return_value=True),
        patch("content_machine.punctuate.punctuate_turns", side_effect=fake_punctuate),
        patch("content_machine.pipeline.QwenTtsClient", FakeClient),
    ):
        path = generate_voice_for_project(tmp_path, force=True)

    assert path == paths.narration(tmp_path)
    assert captured["in"] == ["Hello world how are you"]
    assert captured["tts"][0]["text"] == "Hello, world. How are you?"


def test_generate_voice_skips_punctuation_when_disabled(tmp_path: Path):
    paths.ensure_project(tmp_path)
    from content_machine.pipeline import generate_voice_for_project

    (paths.script(tmp_path)).write_text("Hello world how are you\n")
    captured: dict = {}

    class FakeClient:
        def require_base_model_path(self) -> Path:
            return tmp_path / "tts"

        def health_check(self) -> bool:
            return True

        def generate_voice_turns(self, *, turns, dest, force):
            captured["tts"] = turns
            dest.write_bytes(b"mp3")
            return dest, 0.1

    voice = SpeakerVoice(
        speaker="Narrator",
        ref_cache_dir=paths.voices_dir(tmp_path),
        language="English",
        seed=1,
    )

    with (
        patch("content_machine.pipeline.existing_audio", return_value=None),
        patch(
            "content_machine.dialogue_planner.ensure_dialogue_script",
            return_value={
                "turns": [{"speaker": "Narrator", "text": "Hello world how are you"}]
            },
        ),
        patch("content_machine.voice_samples.ensure_voice_sample_cast"),
        patch(
            "content_machine.speaker_voices.resolve_speaker_voice",
            return_value=voice,
        ),
        patch("content_machine.pipeline.unload_llm_models"),
        patch("content_machine.punctuate.punctuation_enabled", return_value=False),
        patch(
            "content_machine.punctuate.punctuate_turns",
            side_effect=AssertionError("should not punctuate"),
        ),
        patch("content_machine.pipeline.QwenTtsClient", FakeClient),
    ):
        generate_voice_for_project(tmp_path, force=True)

    assert captured["tts"][0]["text"] == "Hello world how are you"


# --- attribution tags the old pattern let through -------------------------


class TestWiderAttributionTags:
    """The first pattern allowed exactly one word after the speech verb.

    So "he pleaded." was caught and "said his companion." was not, and a run
    whose script attributed with two words spoke every tag aloud — the exact
    behaviour dropping tags exists to remove. Both of this script's tags got
    through: "said his companion." and "replied the other angrily."
    """

    def test_a_two_word_speaker_is_still_a_tag(self):
        from content_machine.spoken import is_dialogue_tag

        assert is_dialogue_tag("said his companion.")
        assert is_dialogue_tag("replied the other.")

    def test_a_manner_adverb_does_not_hide_the_tag(self):
        from content_machine.spoken import is_dialogue_tag

        assert is_dialogue_tag("replied the other angrily.")
        assert is_dialogue_tag("he added quietly.")

    def test_a_tag_standing_as_its_own_sentence_may_be_capitalised(self):
        from content_machine.spoken import is_dialogue_tag

        assert is_dialogue_tag("Said the Fox.")

    def test_the_shapes_that_already_worked_still_do(self):
        from content_machine.spoken import is_dialogue_tag

        for tag in ("he pleaded.", "answered the Farmer.", "she whispered.",
                    "the stork answered.", "said Aesop."):
            assert is_dialogue_tag(tag), tag

    def test_narration_that_merely_contains_a_speech_verb_survives(self):
        """The widening must not start eating the story. Case carries this: a
        bare lowercase word after the verb is not a speaker, so "he said
        nothing" stays narration while "said his companion" does not."""
        from content_machine.spoken import is_dialogue_tag

        for line in (
            "he said nothing.",
            "They said their goodbyes and walked on.",
            "The farmer said the harvest would fail.",
            "Just then they heard a shout of.",
            "and looking around, saw a mob of people armed with clubs.",
        ):
            assert not is_dialogue_tag(line), line

    def test_the_whole_script_that_exposed_this_comes_out_clean(self):
        from content_machine.spoken import build_spoken_units, spoken_text

        turns = [
            {"speaker": "Narrator", "text": "Two men were traveling together."},
            {"speaker": "The Greedy", "text": '"How lucky I am!"'},
            {"speaker": "The Principled", "text": '"Do not say: I have found a purse."'},
            {"speaker": "Narrator", "text": "said his companion."},
            {"speaker": "The Principled", "text": '"Say rather we have found a purse."'},
            {"speaker": "The Greedy", "text": '"No no."'},
            {"speaker": "Narrator", "text": "replied the other angrily."},
            {"speaker": "The Greedy", "text": '"I found it and I am going to keep it."'},
        ]
        text = spoken_text(build_spoken_units(turns))

        assert "said his companion" not in text
        assert "replied the other angrily" not in text
        assert "Two men were traveling together." in text
        assert "I found it and I am going to keep it." in text


class TestFragmentsThatRunIntoTheNextTurn:
    """Each turn is punctuated alone, which closes half-sentences.

    'Just then they heard a shout of "Stop, thief!"' splits into a narrator
    turn and a character turn. FullStop sees the narrator's half by itself,
    treats it as a whole sentence, and closes it — so the narration read
    "Just then they heard a shout of." aloud, stop and all.
    """

    def test_a_turn_ending_on_a_preposition_is_reopened(self):
        from content_machine.punctuate import unterminate_fragments

        out = unterminate_fragments(
            ["Just then they heard a shout of.", '"Stop, thief!"']
        )

        assert out[0] == "Just then they heard a shout of"

    def test_a_turn_that_is_a_real_sentence_keeps_its_stop(self):
        from content_machine.punctuate import unterminate_fragments

        out = unterminate_fragments(["He walked home.", "She followed."])

        assert out == ["He walked home.", "She followed."]

    def test_the_last_turn_is_never_reopened(self):
        """Nothing follows it, so it is not running into anything."""
        from content_machine.punctuate import unterminate_fragments

        assert unterminate_fragments(["and then there was."]) == ["and then there was."]

    def test_a_dangling_article_or_conjunction_counts_too(self):
        from content_machine.punctuate import unterminate_fragments

        assert unterminate_fragments(["he said the.", "x"])[0] == "he said the"
        assert unterminate_fragments(["they laughed and.", "x"])[0] == "they laughed and"

    def test_a_content_word_ending_is_left_alone(self):
        """'saw a mob.' ends on a noun and is a finished clause."""
        from content_machine.punctuate import unterminate_fragments

        out = unterminate_fragments(["and looking around, saw a mob.", "x"])

        assert out[0] == "and looking around, saw a mob."

    def test_empty_and_single_turn_inputs_do_not_raise(self):
        from content_machine.punctuate import unterminate_fragments

        assert unterminate_fragments([]) == []
        assert unterminate_fragments([""]) == [""]


class TestCommaLeftBehindByADroppedTag:
    """A quotation that was going to be attributed ends on a comma.

    '"We are lost if they find the purse on us," said his companion.' — the
    comma is there because the tag completes the sentence. Drop the tag and the
    comma holds open a sentence nothing finishes.

    When the next line is the SAME speaker the runs merge and the join repairs
    it. When it is a different speaker there is no merge, so nothing did, and
    the line was read with a trailing rising comma instead of landing.
    """

    def test_a_speaker_change_after_a_dropped_tag_closes_the_line(self):
        from content_machine.spoken import build_spoken_units

        units = build_spoken_units([
            {"speaker": "Greedy", "text": '"We are lost if they find it on us,"'},
            {"speaker": "Narrator", "text": "said his companion."},
            {"speaker": "Principled", "text": '"No, no."'},
        ])

        assert units[0]["text"].endswith('us."')
        assert "us,\"" not in units[0]["text"]

    def test_a_script_ending_on_an_attribution_still_closes(self):
        from content_machine.spoken import build_spoken_units

        units = build_spoken_units([
            {"speaker": "Greedy", "text": '"I found it,"'},
            {"speaker": "Narrator", "text": "he replied angrily."},
        ])

        assert units[-1]["text"].endswith('it."')

    def test_a_comma_not_left_by_a_tag_is_untouched(self):
        """Only a dropped attribution licenses rewriting someone's punctuation."""
        from content_machine.spoken import build_spoken_units

        units = build_spoken_units([
            {"speaker": "Greedy", "text": '"Wait, listen,"'},
            {"speaker": "Principled", "text": '"No."'},
        ])

        assert units[0]["text"].endswith('listen,"')

    def test_the_same_speaker_case_still_merges_as_before(self):
        from content_machine.spoken import build_spoken_units, spoken_text

        text = spoken_text(build_spoken_units([
            {"speaker": "P", "text": '"Do not say I have found a purse,"'},
            {"speaker": "Narrator", "text": "said his companion."},
            {"speaker": "P", "text": '"Say rather we have found a purse."'},
        ]))

        assert "said his companion" not in text
        assert "purse. Say rather" in text
