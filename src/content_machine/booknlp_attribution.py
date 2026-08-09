"""ModernBookNLP-backed quote speaker attribution (joint QA, NAS model path).

Our ``find_quote_spans`` char slices remain the TTS source of truth. ModernBookNLP
only supplies speaker labels, aligned by UTF-8 byte overlap onto those spans.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from content_machine.config import load_config
from content_machine.memory import release_accelerator_memory

BOOKNLP_DIR_NAME = "booknlp"
BOOKNLP_BOOK_ID = "script"

_DEFAULT_MODEL_PATH = "/Volumes/NAS/Projects/models/booknlp"
_DEFAULT_HF_HOME = "/Volumes/NAS/Projects/models/huggingface"

_INSTALL_HINT = (
    "ModernBookNLP is not installed. Uninstall classic booknlp if present, then:\n"
    "  pip uninstall -y booknlp\n"
    "  pip install -e '.[booknlp]'\n"
    "  # or: pip install "
    "'git+https://github.com/gasmichel/ModernBookNLP_QA.git#subdirectory=ModernBookNLP'\n"
    "  python -m spacy download en_core_web_sm"
)

_CLASSIC_HINT = (
    "Classic BookNLP is installed, but ModernBookNLP (joint modern_qa) is required.\n"
    "  pip uninstall -y booknlp\n"
    "  pip install -e '.[booknlp]'\n"
    "  python -m spacy download en_core_web_sm"
)


@dataclass(frozen=True)
class BookNLPQuote:
    """One BookNLP-attributed quote in character offsets (Unicode)."""

    start: int
    end: int  # exclusive
    char_id: int | None
    mention_phrase: str
    display_name: str


def dialogue_config() -> dict[str, Any]:
    return dict(load_config().get("dialogue") or {})


def booknlp_enabled() -> bool:
    return bool(dialogue_config().get("booknlp_enabled", True))


def booknlp_model_path() -> Path:
    cfg = dialogue_config()
    raw = str(cfg.get("booknlp_model_path") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(_DEFAULT_MODEL_PATH)


def booknlp_hf_home() -> Path:
    cfg = dialogue_config()
    raw = str(cfg.get("hf_home") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(_DEFAULT_HF_HOME)


def booknlp_artifact_dir(project_dir: Path) -> Path:
    return Path(project_dir) / BOOKNLP_DIR_NAME


def build_booknlp_params(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build ModernBookNLP constructor params from dialogue config."""
    cfg = dict(cfg or dialogue_config())
    model_path = booknlp_model_path()
    return {
        "pipeline": str(cfg.get("booknlp_pipeline") or "entity,quote,coref"),
        "model": str(cfg.get("booknlp_model") or "big"),
        "model_path": str(model_path),
        "modern_qa": bool(cfg.get("booknlp_modern_qa", True)),
        "direct_qa": bool(cfg.get("booknlp_direct_qa", False)),
    }


def apply_nas_model_env(model_path: Path | None = None) -> Path:
    """Point HF cache + ModernBookNLP MODEL_PATH at the NAS folders.

    Upstream ``modern_qa.py`` hardcodes ``~/booknlp_models`` for the joint
    safetensors; we overwrite that module global after import.
    """
    weights = Path(model_path) if model_path is not None else booknlp_model_path()
    weights.mkdir(parents=True, exist_ok=True)
    hf_home = booknlp_hf_home()
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_home)

    try:
        import booknlp.english.modern_qa as modern_qa  # type: ignore
    except ImportError as exc:
        raise RuntimeError(_CLASSIC_HINT) from exc

    modern_qa.MODEL_PATH = str(weights)
    os.makedirs(modern_qa.MODEL_PATH, exist_ok=True)
    return weights


def require_booknlp() -> Any:
    """Import ModernBookNLP's BookNLP wrapper or raise a clear install hint."""
    try:
        from booknlp.booknlp import BookNLP  # type: ignore
    except ImportError as exc:
        raise RuntimeError(_INSTALL_HINT) from exc

    # Classic PyPI booknlp has no modern_qa module.
    try:
        import booknlp.english.modern_qa  # noqa: F401  # type: ignore
    except ImportError as exc:
        raise RuntimeError(_CLASSIC_HINT) from exc
    return BookNLP


def build_byte_to_char_map(text: str) -> list[int]:
    """Map each UTF-8 byte index → Unicode char index; final entry is len(text)."""
    mapping: list[int] = []
    for ci, ch in enumerate(text):
        for _ in ch.encode("utf-8"):
            mapping.append(ci)
    mapping.append(len(text))
    return mapping


def byte_span_to_char_span(
    byte_start: int,
    byte_end: int,
    byte_to_char: list[int],
) -> tuple[int, int]:
    """Convert inclusive-ish byte offsets to exclusive char ``[start, end)``."""
    n = len(byte_to_char) - 1
    bs = max(0, min(int(byte_start), n))
    be = max(0, min(int(byte_end), n))
    if be < bs:
        bs, be = be, bs
    start = byte_to_char[bs]
    end = byte_to_char[be]
    if end < start:
        start, end = end, start
    return start, end


def span_iou(a0: int, a1: int, b0: int, b1: int) -> float:
    inter = max(0, min(a1, b1) - max(a0, b0))
    if inter <= 0:
        return 0.0
    union = (a1 - a0) + (b1 - b0) - inter
    return inter / union if union > 0 else 0.0


def title_case_name(raw: str) -> str:
    cleaned = " ".join(str(raw).split()).strip(" .,;:!?\"'“”‘’")
    cleaned = re.sub(r"^(the|a|an)\s+", "", cleaned, flags=re.IGNORECASE)
    if not cleaned:
        return ""
    low = cleaned.lower()
    pronouns = {
        "she", "he", "they", "him", "her", "hers", "his", "them", "theirs",
        "i", "me", "my", "mine", "it", "its", "we", "us", "our", "ours",
        "you", "your", "yours",
        "narrator", "unknown", "none", "[narrator]",
    }
    if low in pronouns:
        return ""
    parts = cleaned.split()
    if len(parts) > 4:
        parts = parts[:4]
    return " ".join(p[:1].upper() + p[1:] for p in parts)


def parse_tokens_file(path: Path) -> dict[int, tuple[int, int]]:
    """token_id_within_document → (byte_onset, byte_offset)."""
    rows: dict[int, tuple[int, int]] = {}
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines:
        return rows
    header = lines[0].split("\t")
    try:
        id_i = header.index("token_ID_within_document")
        on_i = header.index("byte_onset")
        off_i = header.index("byte_offset")
    except ValueError as exc:
        raise RuntimeError(f"Unexpected BookNLP tokens header in {path}") from exc
    for line in lines[1:]:
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) <= max(id_i, on_i, off_i):
            continue
        tid = int(cols[id_i])
        rows[tid] = (int(cols[on_i]), int(cols[off_i]))
    return rows


def parse_entities_display_names(entities_path: Path) -> dict[int, str]:
    """Prefer PROP names per COREF id from the entities TSV."""
    scores: dict[int, Counter[str]] = {}
    text = entities_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines:
        return {}
    header = lines[0].split("\t")
    try:
        coref_i = header.index("COREF")
        prop_i = header.index("prop")
        text_i = header.index("text")
    except ValueError:
        # Older/newer header variants — try positional fallback.
        coref_i, prop_i, text_i = 0, 3, 5
    for line in lines[1:]:
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) <= max(coref_i, prop_i, text_i):
            continue
        try:
            cid = int(cols[coref_i])
        except ValueError:
            continue
        prop = cols[prop_i].upper()
        phrase = cols[text_i].strip()
        if not phrase:
            continue
        bucket = scores.setdefault(cid, Counter())
        if prop == "PROP":
            bucket[phrase] += 10
        elif prop == "NOM":
            bucket[phrase] += 1
        else:
            bucket[phrase] += 0  # ignore pronouns for display
    out: dict[int, str] = {}
    for cid, counter in scores.items():
        if not counter:
            continue
        best = counter.most_common(1)[0][0]
        name = title_case_name(best)
        if name:
            out[cid] = name
    return out


def parse_book_display_names(book_path: Path) -> dict[int, str]:
    """Fallback names from ``*.book`` JSON character mentions."""
    if not book_path.exists():
        return {}
    data = json.loads(book_path.read_text(encoding="utf-8"))
    out: dict[int, str] = {}
    for ch in data.get("characters") or []:
        try:
            cid = int(ch.get("id"))
        except (TypeError, ValueError):
            continue
        mentions = ch.get("mentions") or {}
        proper = mentions.get("proper") or []
        common = mentions.get("common") or []
        phrase = ""
        if proper:
            phrase = str(proper[0].get("n") or "")
        elif common:
            phrase = str(common[0].get("n") or "")
        name = title_case_name(phrase)
        if name:
            out[cid] = name
    return out


def parse_quotes_file(
    quotes_path: Path,
    token_bytes: dict[int, tuple[int, int]],
    byte_to_char: list[int],
    display_names: dict[int, str],
) -> list[BookNLPQuote]:
    text = quotes_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines:
        return []
    header = lines[0].split("\t")
    try:
        qs_i = header.index("quote_start")
        qe_i = header.index("quote_end")
        mp_i = header.index("mention_phrase")
        cid_i = header.index("char_id")
    except ValueError as exc:
        raise RuntimeError(f"Unexpected BookNLP quotes header in {quotes_path}") from exc

    out: list[BookNLPQuote] = []
    for line in lines[1:]:
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) <= max(qs_i, qe_i, mp_i, cid_i):
            continue
        try:
            q_start_tok = int(cols[qs_i])
            q_end_tok = int(cols[qe_i])
        except ValueError:
            continue
        if q_start_tok not in token_bytes or q_end_tok not in token_bytes:
            continue
        b0 = token_bytes[q_start_tok][0]
        b1 = token_bytes[q_end_tok][1]
        start, end = byte_span_to_char_span(b0, b1, byte_to_char)
        char_id: int | None
        raw_cid = cols[cid_i].strip()
        if raw_cid in {"", "None", "none"}:
            char_id = None
        else:
            try:
                char_id = int(float(raw_cid))
            except ValueError:
                char_id = None
        # BookNLP id 0 is the first-person narrator entity — not a dialogue speaker.
        if char_id == 0:
            char_id = None
        mention = cols[mp_i].strip() if mp_i < len(cols) else ""
        display = ""
        if char_id is not None:
            display = display_names.get(char_id, "")
        if not display:
            display = title_case_name(mention)
        out.append(
            BookNLPQuote(
                start=start,
                end=end,
                char_id=char_id,
                mention_phrase=mention,
                display_name=display,
            )
        )
    return out


def align_speakers_to_spans(
    spans: list[Any],
    booknlp_quotes: list[BookNLPQuote],
    *,
    min_iou: float = 0.25,
) -> list[str]:
    """Map BookNLP quotes onto our QuoteSpan list; unmatched slots stay ``\"\"``."""
    n = len(spans)
    out = [""] * n
    used_bnlp: set[int] = set()
    for i, span in enumerate(spans):
        best_j = -1
        best_score = 0.0
        for j, bq in enumerate(booknlp_quotes):
            if j in used_bnlp:
                continue
            score = span_iou(span.start, span.end, bq.start, bq.end)
            if score > best_score:
                best_score = score
                best_j = j
        if best_j < 0 or best_score < min_iou:
            continue
        used_bnlp.add(best_j)
        name = booknlp_quotes[best_j].display_name.strip()
        if name:
            out[i] = name
    return out


def load_speakers_from_artifacts(
    script: str,
    spans: list[Any],
    artifact_dir: Path,
    book_id: str = BOOKNLP_BOOK_ID,
) -> list[str]:
    """Parse an existing BookNLP output directory into per-span speaker names."""
    tokens_path = artifact_dir / f"{book_id}.tokens"
    quotes_path = artifact_dir / f"{book_id}.quotes"
    entities_path = artifact_dir / f"{book_id}.entities"
    book_path = artifact_dir / f"{book_id}.book"
    if not tokens_path.exists() or not quotes_path.exists():
        raise FileNotFoundError(
            f"Missing BookNLP artifacts in {artifact_dir} "
            f"(need {tokens_path.name} and {quotes_path.name})"
        )
    byte_to_char = build_byte_to_char_map(script)
    token_bytes = parse_tokens_file(tokens_path)
    display = parse_book_display_names(book_path)
    if entities_path.exists():
        display = {**display, **parse_entities_display_names(entities_path)}
    bnlp_quotes = parse_quotes_file(quotes_path, token_bytes, byte_to_char, display)
    return align_speakers_to_spans(spans, bnlp_quotes)


def run_booknlp_process(
    script_path: Path,
    artifact_dir: Path,
    *,
    book_id: str = BOOKNLP_BOOK_ID,
) -> None:
    """Run ModernBookNLP big + joint modern_qa into ``artifact_dir``."""
    BookNLP = require_booknlp()
    cfg = dialogue_config()
    params = build_booknlp_params(cfg)
    model_path = Path(params["model_path"])
    apply_nas_model_env(model_path)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    mode = "joint" if params.get("modern_qa") and not params.get("direct_qa") else "direct"
    print(
        f"Running ModernBookNLP ({params['model']}, {mode}) → {artifact_dir} "
        f"(weights={model_path}, HF_HOME={os.environ.get('HF_HOME')})",
        flush=True,
    )

    # Upstream writes debug pickles to ./examples/*.pkl during process().
    script_path = Path(script_path).resolve()
    artifact_dir = Path(artifact_dir).resolve()
    prev_cwd = Path.cwd()
    nlp = None
    try:
        os.chdir(artifact_dir)
        (artifact_dir / "examples").mkdir(parents=True, exist_ok=True)
        nlp = BookNLP("en", params)
        nlp.process(str(script_path), str(artifact_dir), book_id)
    finally:
        os.chdir(prev_cwd)
        if nlp is not None:
            del nlp
        if bool(cfg.get("booknlp_unload_after", True)):
            release_accelerator_memory()


def infer_speakers_booknlp(
    script: str,
    spans: list[Any],
    project_dir: Path,
    *,
    force: bool = False,
) -> list[str]:
    """Attribute speakers via ModernBookNLP; return names aligned to ``spans``."""
    if not spans:
        return []
    if not booknlp_enabled():
        return [""] * len(spans)

    require_booknlp()  # fail early with install hint

    artifact_dir = booknlp_artifact_dir(project_dir)
    quotes_path = artifact_dir / f"{BOOKNLP_BOOK_ID}.quotes"
    tokens_path = artifact_dir / f"{BOOKNLP_BOOK_ID}.tokens"
    script_path = artifact_dir / f"{BOOKNLP_BOOK_ID}.txt"
    # Cached artifacts are only valid for the exact script they were built
    # from — byte offsets from an old run silently misattribute speakers.
    stale = (
        not script_path.exists()
        or script_path.read_text(encoding="utf-8") != script
    )
    need_run = force or stale or not quotes_path.exists() or not tokens_path.exists()

    if need_run:
        if artifact_dir.exists() and (force or stale):
            shutil.rmtree(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        script_path.write_text(script, encoding="utf-8")
        run_booknlp_process(script_path, artifact_dir, book_id=BOOKNLP_BOOK_ID)

    names = load_speakers_from_artifacts(script, spans, artifact_dir)
    filled = sum(1 for n in names if n.strip())
    print(
        f"ModernBookNLP attributed {filled}/{len(spans)} quote span(s)",
        flush=True,
    )
    return names
