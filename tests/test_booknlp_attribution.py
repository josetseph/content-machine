from __future__ import annotations

import os
from pathlib import Path

import pytest

from content_machine import paths
from content_machine.booknlp_attribution import (
    BookNLPQuote,
    align_speakers_to_spans,
    apply_nas_model_env,
    build_booknlp_params,
    build_byte_to_char_map,
    byte_span_to_char_span,
    load_speakers_from_artifacts,
    parse_entities_display_names,
    parse_quotes_file,
    parse_tokens_file,
    require_booknlp,
    run_booknlp_process,
    span_iou,
    title_case_name,
)
from content_machine.dialogue_planner import (
    NARRATOR_SPEAKER,
    find_quote_spans,
    merge_seed_speakers,
    plan_dialogue_from_quotes,
)


def test_byte_to_char_map_handles_curly_quotes():
    script = "Hi ‘there’."
    mapping = build_byte_to_char_map(script)
    encoded = script.encode("utf-8")
    assert len(mapping) == len(encoded) + 1
    # Opening curly quote is 3 UTF-8 bytes → same char index.
    curly_char = script.index("‘")
    curly_byte = script.encode("utf-8").find("‘".encode("utf-8"))
    assert mapping[curly_byte] == curly_char
    assert mapping[curly_byte + 2] == curly_char


def test_byte_span_to_char_span():
    script = "A “B” C"
    mapping = build_byte_to_char_map(script)
    # Find the quoted B including curly quotes in char space.
    start_char = script.index("“")
    end_char = script.index("”") + 1
    raw = script.encode("utf-8")
    # Approximate: locate bytes for those chars via map inverse.
    b0 = next(i for i, c in enumerate(mapping[:-1]) if c == start_char)
    b1 = next(i for i, c in enumerate(mapping[:-1]) if c == end_char - 1)
    # BookNLP byte_offset is exclusive-ish end of last token char bytes.
    b1_end = b1
    while b1_end < len(raw) and mapping[b1_end] == end_char - 1:
        b1_end += 1
    cs, ce = byte_span_to_char_span(b0, b1_end, mapping)
    assert script[cs:ce] == "“B”"


def test_span_iou_and_align():
    assert span_iou(0, 10, 2, 8) == pytest.approx(0.6)
    assert span_iou(0, 5, 5, 10) == 0.0

    class Span:
        def __init__(self, start, end):
            self.start = start
            self.end = end

    spans = [Span(0, 10), Span(20, 30)]
    bnlp = [
        BookNLPQuote(1, 9, 2, "Maya", "Maya"),
        BookNLPQuote(21, 29, 3, "Jordan", "Jordan"),
    ]
    assert align_speakers_to_spans(spans, bnlp) == ["Maya", "Jordan"]


def test_title_case_name_filters_pronouns():
    assert title_case_name("the captain") == "Captain"
    assert title_case_name("she") == ""
    assert title_case_name("[narrator]") == ""


def _write_fixture_artifacts(artifact_dir: Path, script: str) -> None:
    """Minimal BookNLP-like TSVs covering two curly-quoted spans."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    raw = script.encode("utf-8")
    # Tokenize roughly by whitespace for fixture purposes.
    # Build real byte spans for the two quote regions from find_quote_spans.
    spans = find_quote_spans(script)
    assert len(spans) == 2

    def char_to_bytes(start: int, end: int) -> tuple[int, int]:
        prefix = script[:start].encode("utf-8")
        chunk = script[start:end].encode("utf-8")
        return len(prefix), len(prefix) + len(chunk)

    q0 = char_to_bytes(spans[0].start, spans[0].end)
    q1 = char_to_bytes(spans[1].start, spans[1].end)

    tokens = [
        "paragraph_ID\tsentence_ID\ttoken_ID_within_sentence\ttoken_ID_within_document\tword\tlemma\tbyte_onset\tbyte_offset\tPOS_tag\tfine_POS_tag\tdependency_relation\tsyntactic_head_ID\tevent",
        f"0\t0\t0\t0\tQ0\tQ0\t{q0[0]}\t{q0[1]}\tNOUN\tNN\tnsubj\t0\tO",
        f"0\t0\t1\t1\tQ1\tQ1\t{q1[0]}\t{q1[1]}\tNOUN\tNN\tnsubj\t1\tO",
        "0\t0\t2\t2\tMaya\tMaya\t0\t4\tPROPN\tNNP\tnsubj\t2\tO",
        "0\t0\t3\t3\tJordan\tJordan\t5\t11\tPROPN\tNNP\tnsubj\t3\tO",
    ]
    (artifact_dir / "script.tokens").write_text("\n".join(tokens) + "\n", encoding="utf-8")

    quotes = [
        "quote_start\tquote_end\tmention_start\tmention_end\tmention_phrase\tchar_id\tquote",
        "0\t0\t2\t2\tMaya\t7\tHello",
        "1\t1\t3\t3\tJordan\t8\tHi",
    ]
    (artifact_dir / "script.quotes").write_text("\n".join(quotes) + "\n", encoding="utf-8")

    entities = [
        "COREF\tstart_token\tend_token\tprop\tcat\ttext",
        "7\t2\t2\tPROP\tPER\tMaya",
        "8\t3\t3\tPROP\tPER\tJordan",
    ]
    (artifact_dir / "script.entities").write_text(
        "\n".join(entities) + "\n", encoding="utf-8"
    )
    assert raw  # silence unused if script empty edge


def test_load_speakers_from_artifacts(tmp_path: Path):
    paths.ensure_project(tmp_path)
    script = (
        "Maya checked the clock.\n\n"
        "‘Are you ready?’ asked Maya.\n\n"
        "‘Almost,’ said Jordan.\n\n"
        "They left."
    )
    artifact_dir = tmp_path / "booknlp"
    _write_fixture_artifacts(artifact_dir, script)
    spans = find_quote_spans(script)
    names = load_speakers_from_artifacts(script, spans, artifact_dir)
    assert names == ["Maya", "Jordan"]


def test_parse_tokens_and_entities(tmp_path: Path):
    paths.ensure_project(tmp_path)
    script = "A said, ‘Hi.’ B said, ‘Yo.’"
    artifact_dir = tmp_path / "booknlp"
    _write_fixture_artifacts(artifact_dir, script)
    tokens = parse_tokens_file(artifact_dir / "script.tokens")
    assert 0 in tokens and 1 in tokens
    names = parse_entities_display_names(artifact_dir / "script.entities")
    assert names[7] == "Maya"
    assert names[8] == "Jordan"
    byte_to_char = build_byte_to_char_map(script)
    quotes = parse_quotes_file(
        artifact_dir / "script.quotes", tokens, byte_to_char, names
    )
    assert len(quotes) == 2
    assert quotes[0].display_name == "Maya"


def test_require_booknlp_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("booknlp"):
            raise ImportError("no booknlp")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="ModernBookNLP is not installed"):
        require_booknlp()


def test_build_booknlp_params_joint_defaults(monkeypatch, tmp_path: Path):
    paths.ensure_project(tmp_path)
    monkeypatch.setattr(
        "content_machine.booknlp_attribution.dialogue_config",
        lambda: {
            "booknlp_model": "big",
            "booknlp_pipeline": "entity,quote,coref",
            "booknlp_modern_qa": True,
            "booknlp_direct_qa": False,
            "booknlp_model_path": str(tmp_path / "booknlp"),
        },
    )
    params = build_booknlp_params()
    assert params["model"] == "big"
    assert params["modern_qa"] is True
    assert params["direct_qa"] is False
    assert params["model_path"] == str(tmp_path / "booknlp")


def test_apply_nas_model_env_patches_modern_qa(monkeypatch, tmp_path: Path):
    paths.ensure_project(tmp_path)
    weights = tmp_path / "booknlp"
    hf = tmp_path / "hf"
    monkeypatch.setattr(
        "content_machine.booknlp_attribution.booknlp_hf_home",
        lambda: hf,
    )

    class FakeModernQA:
        MODEL_PATH = "/tmp/wrong"

    import sys
    import types

    pkg = types.ModuleType("booknlp")
    eng = types.ModuleType("booknlp.english")
    modern = types.ModuleType("booknlp.english.modern_qa")
    modern.MODEL_PATH = "/tmp/wrong"
    sys.modules["booknlp"] = pkg
    sys.modules["booknlp.english"] = eng
    sys.modules["booknlp.english.modern_qa"] = modern

    got = apply_nas_model_env(weights)
    assert got == weights
    assert modern.MODEL_PATH == str(weights)
    assert os.environ["HF_HOME"] == str(hf)
    assert weights.is_dir()
    assert hf.is_dir()


def test_run_booknlp_process_passes_modern_qa(monkeypatch, tmp_path: Path):
    artifact_dir = tmp_path / "booknlp"
    script_path = artifact_dir / "script.txt"
    artifact_dir.mkdir()
    script_path.write_text('She said, "Hi."\n', encoding="utf-8")

    captured: dict = {}

    class FakeNLP:
        def __init__(self, language, params):
            captured["language"] = language
            captured["params"] = dict(params)
            captured["cwd"] = Path.cwd()

        def process(self, input_file, output_folder, book_id):
            captured["book_id"] = book_id
            assert (Path.cwd() / "examples").is_dir()

    monkeypatch.setattr(
        "content_machine.booknlp_attribution.require_booknlp",
        lambda: FakeNLP,
    )
    monkeypatch.setattr(
        "content_machine.booknlp_attribution.apply_nas_model_env",
        lambda model_path=None: Path(model_path or tmp_path / "weights"),
    )
    monkeypatch.setattr(
        "content_machine.booknlp_attribution.dialogue_config",
        lambda: {
            "booknlp_model": "big",
            "booknlp_pipeline": "entity,quote,coref",
            "booknlp_modern_qa": True,
            "booknlp_direct_qa": False,
            "booknlp_model_path": str(tmp_path / "weights"),
            "booknlp_unload_after": False,
        },
    )
    monkeypatch.setattr(
        "content_machine.booknlp_attribution.booknlp_model_path",
        lambda: tmp_path / "weights",
    )

    run_booknlp_process(script_path, artifact_dir, book_id="script")
    assert captured["language"] == "en"
    assert captured["params"]["modern_qa"] is True
    assert captured["params"]["direct_qa"] is False
    assert captured["params"]["model"] == "big"
    assert captured["book_id"] == "script"
    assert captured["cwd"] == artifact_dir.resolve()


def test_merge_seed_speakers():
    assert merge_seed_speakers(["Maya", ""], ["X", "Jordan"]) == ["Maya", "Jordan"]


def test_plan_dialogue_booknlp_then_llm_gap(monkeypatch, tmp_path: Path):
    paths.ensure_project(tmp_path)
    script = (
        "On the bridge.\n\n"
        "‘Seal the bay,’ ordered Captain Ruiz.\n\n"
        "‘Already done,’ replied Dr. Okonkwo.\n\n"
        "The end."
    )
    spans = find_quote_spans(script)
    assert len(spans) == 2

    def fake_booknlp(script_text, quote_spans, project_dir, *, force=False):
        assert len(quote_spans) == 2
        return ["Captain Ruiz", ""]  # leave one for LLM

    llm_calls = {"n": 0}

    def fake_llm(script_text, quote_spans, *, known, seed_speakers=None, max_attempts=3):
        llm_calls["n"] += 1
        assert seed_speakers == ["Captain Ruiz", ""]
        return ["Captain Ruiz", "Dr. Okonkwo"]

    monkeypatch.setattr(
        "content_machine.booknlp_attribution.infer_speakers_booknlp",
        fake_booknlp,
    )
    monkeypatch.setattr(
        "content_machine.booknlp_attribution.booknlp_enabled",
        lambda: True,
    )
    monkeypatch.setattr(
        "content_machine.dialogue_planner.infer_speakers_llm",
        fake_llm,
    )

    turns = plan_dialogue_from_quotes(
        script,
        known=["Captain Ruiz", "Dr. Okonkwo"],
        use_llm=True,
        use_booknlp=True,
        project_dir=tmp_path,
    )
    assert "".join(t["text"] for t in turns) == script
    spoken = [t["speaker"] for t in turns if t["speaker"] != NARRATOR_SPEAKER]
    assert spoken == ["Captain Ruiz", "Dr. Okonkwo"]
    assert llm_calls["n"] == 1


def test_plan_dialogue_booknlp_complete_skips_llm(monkeypatch, tmp_path: Path):
    paths.ensure_project(tmp_path)
    script = 'Maya said, "Go." Jordan said, "Stay."'
    llm_calls = {"n": 0}

    monkeypatch.setattr(
        "content_machine.booknlp_attribution.infer_speakers_booknlp",
        lambda *a, **k: ["Maya", "Jordan"],
    )
    monkeypatch.setattr(
        "content_machine.booknlp_attribution.booknlp_enabled",
        lambda: True,
    )

    def fake_llm(*a, **k):
        llm_calls["n"] += 1
        raise AssertionError("LLM should not run")

    monkeypatch.setattr(
        "content_machine.dialogue_planner.infer_speakers_llm",
        fake_llm,
    )
    turns = plan_dialogue_from_quotes(
        script,
        known=["Maya", "Jordan"],
        use_llm=True,
        use_booknlp=True,
        project_dir=tmp_path,
    )
    assert "".join(t["text"] for t in turns) == script
    assert llm_calls["n"] == 0
