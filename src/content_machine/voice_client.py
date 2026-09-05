from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from content_machine.audio_utils import find_ffmpeg
from content_machine.config import load_config, resolve_path
from content_machine.memory import release_accelerator_memory
from content_machine.progress import current_reporter

VOICE_REF_STEM = "voice_ref"
VOICE_REF_TXT_NAME = "voice_ref.txt"
# Auto-built when the user drops mp3/m4a/etc. Regenerated if the source is newer.
VOICE_REF_CONVERTED_NAME = "voice_ref.converted.wav"

_VOICE_REF_SKIP_SUFFIXES = frozenset(
    {".txt", ".json", ".md", ".yaml", ".yml", ".prompt", ".pt"}
)
_VOICE_REF_AUDIO_EXTS = frozenset(
    {
        ".wav",
        ".wave",
        ".mp3",
        ".m4a",
        ".aac",
        ".ogg",
        ".opus",
        ".flac",
        ".webm",
        ".mp4",
        ".wma",
        ".aiff",
        ".aif",
        ".caf",
    }
)


@dataclass(frozen=True)
class VoiceRef:
    """Clone reference under ``{project}/voices/``."""

    wav_path: Path
    original_path: Path
    ref_text: str | None
    x_vector_only: bool
    source: str  # "user"


def voice_ref_txt_path(ref_cache_dir: Path) -> Path:
    return Path(ref_cache_dir) / VOICE_REF_TXT_NAME


def find_voice_ref_source(ref_cache_dir: Path | None) -> Path | None:
    """Find ``voices/voice_ref.<audio>`` (newest wins; wav preferred on equal mtime)."""
    if ref_cache_dir is None:
        return None
    root = Path(ref_cache_dir)
    if not root.is_dir():
        return None
    candidates: list[Path] = []
    for path in root.iterdir():
        if not path.is_file():
            continue
        # Only exact stem ``voice_ref`` (skips voice_ref.converted.wav).
        if path.stem.lower() != VOICE_REF_STEM:
            continue
        suf = path.suffix.lower()
        if suf in _VOICE_REF_SKIP_SUFFIXES or suf not in _VOICE_REF_AUDIO_EXTS:
            continue
        candidates.append(path)
    if not candidates:
        return None

    def _rank(path: Path) -> tuple[int, int]:
        is_wav = 1 if path.suffix.lower() in (".wav", ".wave") else 0
        return (path.stat().st_mtime_ns, is_wav)

    return max(candidates, key=_rank)


def ensure_voice_ref_wav(source: Path, ref_cache_dir: Path) -> Path:
    """Return a wav path for cloning; ffmpeg-convert non-wav sources to 24 kHz mono."""
    source = Path(source)
    if source.suffix.lower() in (".wav", ".wave"):
        return source

    dest = Path(ref_cache_dir) / VOICE_REF_CONVERTED_NAME
    if dest.is_file() and dest.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return dest

    ffmpeg = find_ffmpeg()
    dest.parent.mkdir(parents=True, exist_ok=True)
    current_reporter().log(
        f"Converting {source.name} → {dest.name} (mono 24kHz wav for clone)..."
    )
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        "-ac",
        "1",
        "-ar",
        "24000",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dest.is_file():
        raise RuntimeError(
            f"ffmpeg failed converting {source.name} to wav "
            f"({proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"
        )
    return dest


def resolve_voice_ref(ref_cache_dir: Path | None) -> VoiceRef | None:
    """Return a clone source from ``voices/voice_ref.*`` if present.

    Accepts wav/mp3/m4a/ogg/…; non-wav files are converted automatically.
    - ``voice_ref.txt`` present → use that transcript (best quality).
    - audio only → x-vector-only mode (timbre; no transcript alignment).
    """
    if ref_cache_dir is None:
        return None
    source = find_voice_ref_source(ref_cache_dir)
    if source is None:
        return None
    wav = ensure_voice_ref_wav(source, Path(ref_cache_dir))
    txt_path = voice_ref_txt_path(ref_cache_dir)
    if txt_path.is_file():
        ref_text = " ".join(txt_path.read_text(encoding="utf-8").split()).strip()
        if not ref_text:
            raise RuntimeError(
                f"{txt_path} is empty. Put the exact words spoken in "
                f"{source.name} there, or delete the .txt to use x-vector-only mode."
            )
        return VoiceRef(
            wav_path=wav,
            original_path=source,
            ref_text=ref_text,
            x_vector_only=False,
            source="user",
        )
    return VoiceRef(
        wav_path=wav,
        original_path=source,
        ref_text=None,
        x_vector_only=True,
        source="user",
    )


def _tts_cfg() -> dict[str, Any]:
    return dict(load_config().get("tts") or {})


def _resolve_device(cfg: dict[str, Any]) -> str:
    raw = str(cfg.get("device") or "auto").strip().lower()
    if raw != "auto":
        return raw
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _resolve_dtype(cfg: dict[str, Any], device: str):
    import torch

    raw = str(cfg.get("dtype") or "auto").strip().lower()
    if raw in ("float16", "fp16"):
        return torch.float16
    if raw in ("bfloat16", "bf16"):
        return torch.bfloat16
    if raw in ("float32", "fp32"):
        return torch.float32
    if device.startswith("cuda"):
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32


def _attn_implementation(cfg: dict[str, Any], device: str) -> str:
    raw = cfg.get("attn_implementation")
    if raw:
        return str(raw)
    # flash_attention_2 is CUDA-only; Apple Silicon / CPU use SDPA.
    if device.startswith("cuda"):
        return "flash_attention_2"
    return "sdpa"


def split_script_chunks(text: str, max_chars: int = 420) -> list[str]:
    """Split narration into sentence-ish chunks under max_chars."""
    text = " ".join(text.split()).strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    parts = re.split(r"(?<=[.!?\"'])\s+", text)
    chunks: list[str] = []
    buf = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        candidate = f"{buf} {part}".strip() if buf else part
        if len(candidate) <= max_chars:
            buf = candidate
            continue
        if buf:
            chunks.append(buf)
        if len(part) <= max_chars:
            buf = part
        else:
            # Hard-wrap very long sentences.
            for i in range(0, len(part), max_chars):
                chunks.append(part[i : i + max_chars].strip())
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def _set_seed(seed: int | None) -> None:
    if seed is None:
        return
    import torch

    seed = int(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _concat_wavs(
    wavs: list[np.ndarray],
    sr: int,
    gap_ms: int = 120,
    gaps_ms: "list[int] | None" = None,
) -> np.ndarray:
    """Join chunks, optionally with a different pause at each boundary.

    ``gaps_ms`` gives the pause after each chunk, so a speaker change can get a
    real breath while chunks inside one speaker's run stay tight. A single
    uniform gap treats "…spare me," / "he pleaded" — one sentence — the same as
    a change of character, and it does not sound like either.
    """
    if not wavs:
        raise RuntimeError("No audio chunks to concatenate.")
    cleaned = [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs]
    if len(cleaned) == 1:
        return cleaned[0]
    pieces: list[np.ndarray] = []
    for i, w in enumerate(cleaned):
        pieces.append(w)
        if i < len(cleaned) - 1:
            ms = gaps_ms[i] if gaps_ms is not None and i < len(gaps_ms) else gap_ms
            n = max(0, int(sr * ms / 1000.0))
            if n:
                pieces.append(np.zeros(n, dtype=np.float32))
    return np.concatenate(pieces)


def turn_manifest_path(dest: Path) -> Path:
    """Where the per-turn boundaries of ``dest`` are recorded."""
    return Path(dest).with_name("turns.json")


def _write_turn_manifest(
    prepared: list[dict[str, Any]],
    wavs: list[np.ndarray],
    sr: int,
    dest: Path,
    gap_ms: int = 120,
    gaps_ms: "list[int] | None" = None,
) -> Path | None:
    """Record where each turn starts and ends in the concatenated narration.

    These offsets are exact — they are computed from the sample counts that
    produced the file, not recovered from it. Lip sync needs to know when a
    character's line begins, and aligning the script back against a Whisper
    transcript to find out is an estimate: word boundaries drift by tens of
    milliseconds, which is visible on a mouth. This is the same fact for free,
    written down at the one moment it is known for certain.
    """
    import json

    def _gap_samples(index: int) -> int:
        ms = gaps_ms[index] if gaps_ms is not None and index < len(gaps_ms) else gap_ms
        return max(0, int(sr * ms / 1000.0))

    turns: list[dict[str, Any]] = []
    chunk = 0
    cursor = 0
    for turn in prepared:
        n = len(turn.get("chunks") or [])
        if n <= 0 or chunk + n > len(wavs):
            chunk += n
            continue
        start = cursor
        for k in range(n):
            cursor += int(np.asarray(wavs[chunk + k]).reshape(-1).size)
            if chunk + k < len(wavs) - 1:
                cursor += _gap_samples(chunk + k)
        turns.append(
            {
                "speaker": turn.get("speaker") or "",
                "text": str(turn.get("text") or ""),
                "start": round(start / sr, 4),
                "end": round(
                    (cursor - (_gap_samples(chunk + n - 1)
                               if chunk + n <= len(wavs) - 1 else 0)) / sr, 4
                ),
            }
        )
        chunk += n

    if not turns:
        return None
    path = turn_manifest_path(dest)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"sample_rate": sr, "turns": turns}, indent=2))
    except OSError:
        return None
    return path


def _write_audio(wav: np.ndarray, sr: int, dest: Path) -> Path:
    import soundfile as sf

    dest.parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    # Peak-normalize gently to avoid clipping after concat.
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak

    if dest.suffix.lower() == ".wav":
        sf.write(str(dest), wav, sr)
        return dest

    # Prefer mp3 via ffmpeg; fall back to wav beside requested path.
    from content_machine.audio_utils import find_ffmpeg

    tmp = dest.with_suffix(".wav")
    sf.write(str(tmp), wav, sr)
    try:
        ffmpeg = find_ffmpeg()
    except RuntimeError:
        ffmpeg = None
    if dest.suffix.lower() == ".mp3" and ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(tmp),
            "-codec:a",
            "libmp3lame",
            "-qscale:a",
            "2",
            str(dest),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and dest.exists():
            tmp.unlink(missing_ok=True)
            return dest
        raise RuntimeError(
            f"ffmpeg failed to encode mp3 ({proc.returncode}): {proc.stderr[-500:]}"
        )

    # No ffmpeg / unsupported suffix — keep wav.
    if dest.suffix.lower() != ".wav":
        final = dest.with_suffix(".wav")
        tmp.replace(final)
        return final
    return tmp


def _unload_model(model: Any) -> None:
    try:
        del model
    except Exception:
        pass
    release_accelerator_memory()


class QwenTtsClient:
    """Direct Qwen3-TTS Base clone (no ComfyUI, no VoiceDesign)."""

    def __init__(self) -> None:
        self.cfg = _tts_cfg()

    def model_path(self) -> Path:
        """Legacy VoiceDesign path from config (used only to locate sibling Base)."""
        raw = self.cfg.get("model_path")
        if not raw:
            raise RuntimeError(
                "tts.model_path is not set in config/default.yaml "
                "(used to locate sibling Qwen3-TTS-12Hz-1.7B-Base, "
                "or set tts.base_model_path explicitly)."
            )
        path = resolve_path(raw)
        if not path.exists():
            raise FileNotFoundError(f"TTS model not found: {path}")
        return path

    def base_model_path(self) -> Path | None:
        raw = self.cfg.get("base_model_path")
        if not raw:
            # Auto-detect sibling Base next to the configured model_path folder.
            try:
                sibling = self.model_path().parent / "Qwen3-TTS-12Hz-1.7B-Base"
            except (RuntimeError, FileNotFoundError):
                return None
            return sibling if sibling.exists() else None
        path = resolve_path(raw)
        return path if path.exists() else None

    def require_base_model_path(self) -> Path:
        base = self.base_model_path()
        if base is None:
            raise RuntimeError(
                "Qwen3-TTS Base clone weights not found. "
                "Install Qwen3-TTS-12Hz-1.7B-Base next to tts.model_path "
                "or set tts.base_model_path in config/default.yaml."
            )
        return base

    def _load(self, model_dir: Path):
        import os

        # librosa/numba can fail to cache under some venv layouts.
        os.environ.setdefault(
            "NUMBA_CACHE_DIR",
            str(Path.home() / ".cache" / "content-machine" / "numba"),
        )
        try:
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise RuntimeError(
                "qwen-tts is not installed. Run: pip install '.[tts]' "
                "(or: pip install qwen-tts soundfile)"
            ) from exc

        device = _resolve_device(self.cfg)
        dtype = _resolve_dtype(self.cfg, device)
        attn = _attn_implementation(self.cfg, device)
        kwargs: dict[str, Any] = {
            "device_map": device,
            "dtype": dtype,
        }
        # flash_attention_2 may be missing even on CUDA; fall back quietly.
        try:
            return Qwen3TTSModel.from_pretrained(
                str(model_dir),
                attn_implementation=attn,
                **kwargs,
            )
        except Exception:
            if attn != "sdpa":
                return Qwen3TTSModel.from_pretrained(
                    str(model_dir),
                    attn_implementation="sdpa",
                    **kwargs,
                )
            raise

    def _gen_kwargs(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in (
            "max_new_tokens",
            "do_sample",
            "top_p",
            "top_k",
            "temperature",
            "repetition_penalty",
        ):
            if key in self.cfg and self.cfg[key] is not None:
                out[key] = self.cfg[key]
        # Sensible defaults for narration when unset.
        out.setdefault("do_sample", True)
        out.setdefault("top_p", 0.8)
        out.setdefault("temperature", 0.9)
        return out

    def health_check(self) -> bool:
        try:
            return self.require_base_model_path().exists()
        except Exception:
            return False

    def generate_voice_turns(
        self,
        *,
        turns: list[dict[str, Any]],
        dest: Path,
        force: bool = False,
    ) -> tuple[Path, float]:
        """Synthesize ordered speaker turns and concat into one audio file.

        Each turn dict needs: ``text``, ``ref_cache_dir``, ``language``,
        optional ``seed``, optional ``speaker`` (for logs).
        """
        if dest.exists() and not force:
            return dest, 0.0
        if not turns:
            raise RuntimeError("Voice generation requires at least one turn.")

        base = self.require_base_model_path()
        if not bool(self.cfg.get("use_clone", True)):
            raise RuntimeError(
                "Multi-voice turns require tts.use_clone: true and Base clone weights."
            )

        max_chars = int(self.cfg.get("chunk_chars") or 420)
        prepared: list[dict[str, Any]] = []
        for i, turn in enumerate(turns):
            text = str(turn.get("text") or "").strip()
            if not text:
                raise RuntimeError(f"Turn {i} has empty text.")
            chunks = split_script_chunks(text, max_chars=max_chars)
            if not chunks:
                raise RuntimeError(f"Turn {i} produced no text chunks.")
            prepared.append({**turn, "chunks": chunks})

        start = time.time()
        refs_by_dir: dict[str, VoiceRef] = {}
        for turn in prepared:
            ref_dir = Path(turn["ref_cache_dir"])
            key = str(ref_dir.resolve())
            if key in refs_by_dir:
                continue
            existing = resolve_voice_ref(ref_dir)
            if existing is None:
                raise RuntimeError(
                    f"Speaker {turn.get('speaker')!r}: no voice_ref under {ref_dir}. "
                    "Cast samples from voice samples/ first (generate-voice)."
                )
            refs_by_dir[key] = existing

        clone = self._load(base)
        try:
            gen = self._gen_kwargs()
            batch_size = int(self.cfg.get("batch_size") or 4)
            all_wavs: list[np.ndarray] = []
            sr = 24000
            prompt_cache: dict[str, Any] = {}
            reporter = current_reporter()
            total_chunks = sum(len(t["chunks"]) for t in prepared)

            with reporter.task(
                f"TTS ({len(prepared)} turns / {total_chunks} chunks)",
                total=len(prepared),
            ):
                for turn in prepared:
                    speaker = turn.get("speaker") or "?"
                    ref_dir = Path(turn["ref_cache_dir"])
                    key = str(ref_dir.resolve())
                    ref = refs_by_dir[key]
                    language = str(turn.get("language") or "English")
                    seed = turn.get("seed")
                    chunks: list[str] = turn["chunks"]

                    if key not in prompt_cache:
                        prompt_kwargs: dict[str, Any] = {
                            "ref_audio": str(ref.wav_path),
                            "x_vector_only_mode": ref.x_vector_only,
                        }
                        if not ref.x_vector_only:
                            prompt_kwargs["ref_text"] = ref.ref_text
                        prompt_cache[key] = clone.create_voice_clone_prompt(
                            **prompt_kwargs
                        )

                    prompt = prompt_cache[key]
                    label = ref.original_path.name
                    reporter.update(
                        description=(
                            f"TTS · [{speaker}] {len(chunks)} chunk(s) via {label}"
                        )
                    )
                    _set_seed(int(seed) if seed is not None else None)
                    for i in range(0, len(chunks), batch_size):
                        batch = chunks[i : i + batch_size]
                        n = len(batch)
                        out, sr = clone.generate_voice_clone(
                            text=batch if n > 1 else batch[0],
                            language=[language] * n if n > 1 else language,
                            voice_clone_prompt=prompt,
                            **gen,
                        )
                        all_wavs.extend(out)
                    reporter.advance(1)

            # A real breath where the voice changes, tight between chunks of
            # one speaker's run. Every turn here is one speaker, so a turn
            # boundary is a voice change.
            chunk_gap = int(self.cfg.get("chunk_gap_ms") or 120)
            voice_gap = int(self.cfg.get("voice_gap_ms") or chunk_gap)
            gaps_ms: list[int] = []
            for turn in prepared:
                n = len(turn.get("chunks") or [])
                for k in range(n):
                    last_of_turn = k == n - 1
                    gaps_ms.append(voice_gap if last_of_turn else chunk_gap)
            gaps_ms = gaps_ms[: max(0, len(all_wavs) - 1)]

            wav = _concat_wavs(all_wavs, int(sr), gaps_ms=gaps_ms)
            path = _write_audio(wav, int(sr), dest)
            _write_turn_manifest(prepared, all_wavs, int(sr), dest, gaps_ms=gaps_ms)
            return path, time.time() - start
        finally:
            if self.cfg.get("unload_after_use", True):
                _unload_model(clone)
