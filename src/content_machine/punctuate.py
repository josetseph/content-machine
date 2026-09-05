"""Restore pause punctuation for TTS without rewriting words.

Uses the small FullStop token-classifier (NAS-local), not the 12B story LLM.
It can only attach ``. , ? - :`` after existing tokens, so dialogue slices,
Whisper alignment, and captions stay valid.

``script.txt`` is left untouched; generate-voice punctuates each dialogue turn
immediately before Qwen clone.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from content_machine.config import load_config
from content_machine.dialogue_planner import (
    _QUOTE_PAIRS,
    _quote_interior,
    find_quote_spans,
    normalize_script_tokens,
)
from content_machine.memory import release_accelerator_memory
from content_machine.progress import current_reporter

RestoreWords = Callable[[list[str]], list[list[Any]]]

DEFAULT_MODEL_ID = "oliverguhr/fullstop-punctuation-multilang-large"
DEFAULT_MODEL_PATH = "/Volumes/NAS/Projects/models/fullstop-punctuation-multilang-large"
DEFAULT_HF_HOME = "/Volumes/NAS/Projects/models/huggingface"
DEFAULT_CHUNK_WORDS = 230
_OVERLAP_WORDS = 5

# Strip sentence punct but keep commas inside numbers (1,000) and apostrophes.
_STRIP_PUNCT_RE = re.compile(r"(?<!\d)[.,;:!?…]+(?!\d)")
_PARA_SPLIT_RE = re.compile(r"(\n[ \t]*\n+)")
_DASH_RE = re.compile(r"[—–]+")

_INSTALL_HINT = (
    "TTS punctuation needs transformers. Install: pip install -e '.[tts]'"
)
_NAS_HINT = (
    "Punctuation model must live on the external drive. "
    "Mount /Volumes/NAS and set punctuation.model_path "
    "(default /Volumes/NAS/Projects/models/fullstop-punctuation-multilang-large)."
)


def punctuation_config() -> dict[str, Any]:
    return dict(load_config().get("punctuation") or {})


def punctuation_enabled() -> bool:
    cfg = punctuation_config()
    if "enabled" not in cfg:
        return True
    return bool(cfg.get("enabled"))


def punctuation_model_path() -> Path:
    raw = str(punctuation_config().get("model_path") or "").strip()
    return Path(raw).expanduser() if raw else Path(DEFAULT_MODEL_PATH)


def punctuation_model_id() -> str:
    return str(punctuation_config().get("model_id") or DEFAULT_MODEL_ID).strip()


def punctuation_hf_home() -> Path:
    cfg = punctuation_config()
    raw = str(cfg.get("hf_home") or "").strip()
    if raw:
        return Path(raw).expanduser()
    dialogue = dict(load_config().get("dialogue") or {})
    shared = str(dialogue.get("hf_home") or "").strip()
    if shared:
        return Path(shared).expanduser()
    return Path(DEFAULT_HF_HOME)


def punctuation_chunk_words() -> int:
    raw = punctuation_config().get("chunk_words", DEFAULT_CHUNK_WORDS)
    try:
        n = int(raw)
    except (TypeError, ValueError):
        n = DEFAULT_CHUNK_WORDS
    return max(32, n)


def apply_nas_cache_env(hf_home: Path | None = None) -> Path:
    """Force Hugging Face caches onto the NAS — never ~/.cache/huggingface."""
    home = Path(hf_home) if hf_home is not None else punctuation_hf_home()
    if not _is_external_path(home):
        raise RuntimeError(
            f"punctuation.hf_home must be on the external drive, not {home}. {_NAS_HINT}"
        )
    home.mkdir(parents=True, exist_ok=True)
    hub = home / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(home)
    os.environ["HF_HUB_CACHE"] = str(hub)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub)
    return home


def _is_external_path(path: Path) -> bool:
    resolved = str(path.expanduser().resolve()) if path.exists() else str(path.expanduser())
    return resolved.startswith("/Volumes/") or resolved.startswith("/mnt/")


def model_is_ready(model_dir: Path) -> bool:
    return (Path(model_dir) / "config.json").is_file()


def ensure_punctuation_model() -> Path:
    """Return the NAS model folder, downloading into it when missing."""
    dest = punctuation_model_path()
    if not _is_external_path(dest):
        raise RuntimeError(
            f"punctuation.model_path must be on the external drive, not {dest}. {_NAS_HINT}"
        )
    if not dest.parent.exists():
        raise RuntimeError(
            f"NAS models folder is not mounted ({dest.parent}). {_NAS_HINT}"
        )
    apply_nas_cache_env()
    if model_is_ready(dest):
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    repo_id = punctuation_model_id()
    current_reporter().log(f"Downloading {repo_id} → {dest} (NAS)…")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(_INSTALL_HINT) from exc

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        cache_dir=str(punctuation_hf_home() / "hub"),
        ignore_patterns=["onnx/**", "pytorch_model.bin"],
    )
    if not model_is_ready(dest):
        raise RuntimeError(
            f"Download finished but {dest}/config.json is missing. {_NAS_HINT}"
        )
    return dest


def preprocess_words(text: str) -> list[str]:
    """Strip pause punctuation, keep words / apostrophes / numeric commas."""
    text = _DASH_RE.sub(" ", str(text))
    text = _STRIP_PUNCT_RE.sub("", text)
    return [w for w in text.split() if w]


def overlap_chunks(words: list[str], n: int, stride: int = 0) -> list[list[str]]:
    if n <= 0:
        raise ValueError("chunk size must be positive")
    step = max(1, n - stride)
    return [words[i : i + n] for i in range(0, len(words), step)]


def normalize_punct_label(entity: str) -> str:
    raw = str(entity or "0")
    if raw.startswith("LABEL_"):
        raw = raw[6:]
    if raw[:2] in {"B-", "I-", "S-", "E-"} and len(raw) > 2:
        raw = raw[2:]
    if raw in {"0", "O", "o", ""}:
        return "0"
    if raw in ".,?-:":
        return raw
    return "0"


def prediction_to_text(tagged: list[list[Any]]) -> str:
    parts: list[str] = []
    for row in tagged:
        word = str(row[0])
        label = normalize_punct_label(row[1] if len(row) > 1 else "0")
        if label == "0":
            parts.append(word + " ")
        else:
            parts.append(word + label + " ")
    return "".join(parts).strip()


def predict_word_labels(
    pipe: Any,
    words: list[str],
    chunk_size: int = DEFAULT_CHUNK_WORDS,
) -> list[list[Any]]:
    """Label each word, chunking long lists the way FullStop's package does."""
    if not words:
        return []
    overlap = _OVERLAP_WORDS if len(words) > chunk_size else 0
    batches = overlap_chunks(words, chunk_size, overlap)
    if batches and overlap and len(batches[-1]) <= overlap:
        batches.pop()
    if not batches:
        batches = [words]
        overlap = 0

    tagged: list[list[Any]] = []
    for batch_i, batch in enumerate(batches):
        batch_overlap = 0 if batch_i == len(batches) - 1 else overlap
        tagged.extend(_predict_batch(pipe, batch, batch_overlap, chunk_size))

    if len(tagged) != len(words):
        # Overlap math went sideways — retry as one-shot smaller windows, no overlap.
        tagged = []
        for i in range(0, len(words), chunk_size):
            tagged.extend(_predict_batch(pipe, words[i : i + chunk_size], 0, chunk_size))
    if len(tagged) != len(words):
        raise RuntimeError(
            f"Punctuation label count {len(tagged)} != word count {len(words)}."
        )
    return tagged


def _predict_batch(
    pipe: Any,
    batch: list[str],
    overlap: int,
    chunk_size: int,
) -> list[list[Any]]:
    text = " ".join(batch)
    try:
        result = pipe(text)
    except Exception:
        if chunk_size <= 32 or len(batch) <= 32:
            raise
        mid = max(1, len(batch) // 2)
        left = _predict_batch(pipe, batch[:mid], 0, mid)
        right = _predict_batch(pipe, batch[mid:], 0, len(batch) - mid)
        return left + right

    if not result:
        return [[w, "0", 1.0] for w in batch[: len(batch) - overlap]]

    last_end = int(result[-1]["end"])
    if last_end != len(text) and chunk_size > 32 and len(batch) > 32:
        mid = max(1, len(batch) // 2)
        return _predict_batch(pipe, batch[:mid], 0, mid) + _predict_batch(
            pipe, batch[mid:], 0, len(batch) - mid
        )

    tagged: list[list[Any]] = []
    char_index = 0
    result_index = 0
    keep = batch[: len(batch) - overlap] if overlap else batch
    for word in keep:
        char_index += len(word) + 1
        label = "0"
        score = 1.0
        while result_index < len(result) and char_index > int(result[result_index]["end"]):
            label = result[result_index]["entity"]
            score = float(result[result_index].get("score") or 1.0)
            result_index += 1
        tagged.append([word, label, score])
    return tagged


def _split_margin(text: str) -> tuple[str, str, str]:
    body = text.strip()
    if not body:
        return text, "", ""
    start = len(text) - len(text.lstrip())
    end = start + len(text.strip())
    return text[:start], text[start:end], text[end:]


def _peel_quotes(span_text: str) -> tuple[str, str, str]:
    for opener, closer in _QUOTE_PAIRS:
        if not span_text.startswith(opener):
            continue
        inner = _quote_interior(span_text, opener, closer)
        suffix = closer if span_text.endswith(closer) else ""
        return opener, suffix, inner
    return "", "", span_text


_SENTENCE_MARKS_PER_WORDS = 25


def sparse_sentence_punctuation(text: str) -> bool:
    """True when the slice looks like a run-on (too few .!? for its length)."""
    words = preprocess_words(text)
    n = len(words)
    if n == 0:
        return False
    marks = sum(text.count(c) for c in ".!?")
    return marks * _SENTENCE_MARKS_PER_WORDS < n


def restore_plain_segment(text: str, restore_words: RestoreWords) -> str:
    """Restore punctuation on a quote-free slice; fall back to original on mismatch."""
    lead, body, trail = _split_margin(text)
    if not body:
        return text
    if not sparse_sentence_punctuation(body):
        return text
    words = preprocess_words(body)
    if not words:
        return text
    tagged = restore_words(words)
    restored = prediction_to_text(tagged)
    if normalize_script_tokens(body) != normalize_script_tokens(restored):
        current_reporter().log(
            "Punctuation restorer changed words; keeping original slice."
        )
        return text
    return lead + restored + trail


def punctuate_text(text: str, *, restore_words: RestoreWords | None = None) -> str:
    """Quote- and paragraph-aware restore. Inject ``restore_words`` in tests."""
    raw = str(text)
    if not raw.strip():
        return raw
    if restore_words is not None:
        return _punctuate_structured(raw, restore_words)

    global _active_pipe
    owns_pipe = _active_pipe is None
    pipe = _active_pipe
    if pipe is None:
        pipe = load_punctuation_pipeline()
        _active_pipe = pipe
    try:
        return _punctuate_structured(raw, _model_restore_words)
    finally:
        if owns_pipe:
            unload_punctuation_pipeline(pipe)


def _punctuate_structured(text: str, restore_words: RestoreWords) -> str:
    pieces = _PARA_SPLIT_RE.split(text)
    out: list[str] = []
    for piece in pieces:
        if not piece or _PARA_SPLIT_RE.fullmatch(piece):
            out.append(piece)
            continue
        out.append(_punctuate_paragraph(piece, restore_words))
    return "".join(out)


def _punctuate_paragraph(para: str, restore_words: RestoreWords) -> str:
    spans = find_quote_spans(para)
    if not spans:
        return restore_plain_segment(para, restore_words)
    out: list[str] = []
    cursor = 0
    for span in spans:
        if span.start > cursor:
            out.append(restore_plain_segment(para[cursor : span.start], restore_words))
        opener, closer, inner = _peel_quotes(span.text)
        restored_inner = restore_plain_segment(inner, restore_words)
        out.append(f"{opener}{restored_inner}{closer}")
        cursor = span.end
    if cursor < len(para):
        out.append(restore_plain_segment(para[cursor:], restore_words))
    return "".join(out)


_active_pipe: Any | None = None


def _model_restore_words(words: list[str]) -> list[list[Any]]:
    if _active_pipe is None:
        raise RuntimeError("Punctuation pipeline is not loaded.")
    return predict_word_labels(_active_pipe, words, chunk_size=punctuation_chunk_words())


def _pipeline_device() -> int | str:
    try:
        import torch
    except ImportError:
        return -1
    if torch.cuda.is_available():
        return 0
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return -1


def load_punctuation_pipeline() -> Any:
    """Load FullStop from the NAS folder only (no home-cache fallback)."""
    try:
        from transformers import (
            AutoModelForTokenClassification,
            AutoTokenizer,
            pipeline,
        )
    except ImportError as exc:
        raise RuntimeError(_INSTALL_HINT) from exc

    model_dir = str(ensure_punctuation_model())
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(
        model_dir, local_files_only=True
    )
    return pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="none",
        device=_pipeline_device(),
    )


def unload_punctuation_pipeline(pipe: Any | None = None) -> None:
    global _active_pipe
    _active_pipe = None
    try:
        del pipe
    except Exception:
        pass
    release_accelerator_memory()



# Words that cannot end a sentence. A narrator turn ending on one of them is a
# fragment running into the next speaker's quote, not a sentence.
_CANNOT_END_A_SENTENCE = frozenset(
    """
    of that to and but or with for at in on as like from by into onto upon
    about over under near through between saying shouting crying asking
    replying answering the a an his her their its our your my
    """.split()
)


def unterminate_fragments(texts: list[str]) -> list[str]:
    """Drop the full stop from a turn that runs into the next one.

    Each turn is punctuated alone, so FullStop closes every one as if it were a
    whole sentence. That is right for a turn that is one, and wrong for the
    half-sentence that introduces a quotation: 'Just then they heard a shout of
    "Stop, thief!"' splits into a narrator turn and a character turn, and the
    narrator's half came back as 'Just then they heard a shout of.' — read
    aloud, with the stop.

    Only the ending is touched, and only when the last word is one that cannot
    end an English sentence, so a turn that genuinely finishes is left alone.
    """
    out: list[str] = []
    for index, text in enumerate(texts):
        cleaned = (text or "").rstrip()
        has_next = index + 1 < len(texts)
        if has_next and cleaned.endswith((".", ",", ";", ":")):
            body = cleaned[:-1].rstrip()
            last = re.sub(r"[^\w']", "", body.split()[-1]).lower() if body.split() else ""
            if last in _CANNOT_END_A_SENTENCE:
                cleaned = body
        out.append(cleaned)
    return out

def punctuate_turns(texts: list[str]) -> list[str]:
    """Load FullStop once, punctuate each turn, unload before TTS."""
    if not texts:
        return []
    global _active_pipe
    pipe = load_punctuation_pipeline()
    _active_pipe = pipe
    try:
        out = [punctuate_text(t, restore_words=_model_restore_words) for t in texts]
    finally:
        unload_punctuation_pipeline(pipe)
    # Each turn was punctuated alone, so a half-sentence that runs into the
    # next speaker's quote came back closed. Reopen those.
    return unterminate_fragments(out)
