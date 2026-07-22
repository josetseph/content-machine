import pytest

from content_machine.llm_instructions import load_voice_guide, voice_guide_path
from content_machine.voice_planner import _assemble_voice, _slugify, _validate_voice


def test_slugify_voice_name():
    assert _slugify("Warm Storyteller") == "warm_storyteller"


def test_voice_guide_file_exists_and_loads():
    assert voice_guide_path().exists()
    guide = load_voice_guide()
    assert "Seven dimensions" in guide or "Gender" in guide
    assert "WHO" in guide or "Who" in guide


def test_assemble_voice_from_llm_payload():
    raw = {
        "name": "warm_storyteller",
        "instruct": (
            "A warm middle-aged male narrator, medium-low pitch, moderate deliberate pace, "
            "calm and reassuring, rich and mellow, suitable for YouTube illustrated-story narration."
        ),
        "language": "English",
    }
    voice = _assemble_voice(raw, "Warm calm storyteller")
    assert voice["expanded_from_brief"] is True
    assert voice["voice_brief"] == "Warm calm storyteller"
    assert voice["name"] == "warm_storyteller"
    assert "warm" in voice["instruct"].lower()
    assert voice["language"] == "English"
    assert int(voice["seed"]) > 0
    _validate_voice(voice)


def test_validate_voice_accepts_structured_format():
    _validate_voice(
        {
            "instruct": (
                "Gender: female. Age: mid-thirties. Pitch: medium-warm. Pace: moderate. "
                "Emotion: calm, gentle. Characteristics: smooth, breathy. "
                "Use case: YouTube narration."
            ),
            "language": "English",
            "seed": 1,
        }
    )


def test_validate_voice_rejects_empty_instruct():
    with pytest.raises(RuntimeError, match="empty instruct"):
        _validate_voice({"instruct": "", "language": "English", "seed": 1})


def test_validate_voice_rejects_short_instruct():
    with pytest.raises(RuntimeError, match="too short"):
        _validate_voice({"instruct": "warm voice", "language": "English", "seed": 1})


def test_validate_voice_rejects_celebrity():
    with pytest.raises(RuntimeError, match="celebrities"):
        _validate_voice(
            {
                "instruct": (
                    "A warm middle-aged male narrator who sounds like a famous celebrity actor, "
                    "moderate pace, suitable for YouTube narration."
                ),
                "language": "English",
                "seed": 1,
            }
        )


def test_validate_voice_rejects_missing_use_case():
    with pytest.raises(RuntimeError, match="use case"):
        _validate_voice(
            {
                "instruct": (
                    "A warm middle-aged male narrator, medium-low pitch, moderate pace, "
                    "calm and rich and mellow tone overall."
                ),
                "language": "English",
                "seed": 1,
            }
        )


def test_validate_voice_defaults_language_required():
    with pytest.raises(RuntimeError, match="empty language"):
        _validate_voice(
            {
                "instruct": (
                    "A warm middle-aged male narrator, medium pitch, moderate pace, "
                    "calm delivery, suitable for YouTube narration."
                ),
                "language": "",
                "seed": 1,
            }
        )
