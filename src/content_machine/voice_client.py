from __future__ import annotations

import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from content_machine.audio_utils import find_ffmpeg
from content_machine.config import load_config, resolve_path
from content_machine.memory import release_accelerator_memory

# Short line used only when design→clone builds a reusable speaker prompt.
_CLONE_REF_TEXT = (
    "Hello. This is a clear sample of my speaking voice for narration."
)

VOICE_REF_STEM = "voice_ref"
VOICE_REF_WAV_NAME = "voice_ref.wav"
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
    source: str  # "user" | "designed"


def voice_ref_wav_path(ref_cache_dir: Path) -> Path:
    return Path(ref_cache_dir) / VOICE_REF_WAV_NAME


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
    print(
        f"Converting {source.name} → {dest.name} (mono 24kHz wav for clone)...",
        flush=True,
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


def _concat_wavs(wavs: list[np.ndarray], sr: int, gap_ms: int = 120) -> np.ndarray:
    if not wavs:
        raise RuntimeError("No audio chunks to concatenate.")
    cleaned = [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs]
    if len(cleaned) == 1:
        return cleaned[0]
    gap = np.zeros(max(0, int(sr * gap_ms / 1000.0)), dtype=np.float32)
    pieces: list[np.ndarray] = []
    for i, w in enumerate(cleaned):
        pieces.append(w)
        if i < len(cleaned) - 1 and gap.size:
            pieces.append(gap)
    return np.concatenate(pieces)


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
    tmp = dest.with_suffix(".wav")
    sf.write(str(tmp), wav, sr)
    if dest.suffix.lower() == ".mp3" and shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg",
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
    """Direct Qwen3-TTS VoiceDesign (optional Base clone) — no ComfyUI."""

    def __init__(self) -> None:
        self.cfg = _tts_cfg()

    def model_path(self) -> Path:
        raw = self.cfg.get("model_path")
        if not raw:
            raise RuntimeError(
                "tts.model_path is not set in config/default.yaml "
                "(path to Qwen3-TTS-12Hz-*-VoiceDesign)."
            )
        path = resolve_path(raw)
        if not path.exists():
            raise FileNotFoundError(f"TTS model not found: {path}")
        return path

    def base_model_path(self) -> Path | None:
        raw = self.cfg.get("base_model_path")
        if not raw:
            # Auto-detect sibling Base next to VoiceDesign.
            sibling = self.model_path().parent / "Qwen3-TTS-12Hz-1.7B-Base"
            return sibling if sibling.exists() else None
        path = resolve_path(raw)
        return path if path.exists() else None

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
            return self.model_path().exists()
        except Exception:
            return False

    def generate_voice(
        self,
        *,
        text: str,
        instruct: str,
        language: str = "English",
        seed: int | None = None,
        dest: Path,
        force: bool = False,
        ref_cache_dir: Path | None = None,
    ) -> tuple[Path, float]:
        if dest.exists() and not force:
            return dest, 0.0

        if not text.strip():
            raise RuntimeError("Voice generation requires non-empty script text.")

        existing_ref = resolve_voice_ref(ref_cache_dir)
        if not instruct.strip() and existing_ref is None:
            raise RuntimeError(
                "Voice generation requires a non-empty instruct "
                "(or provide voices/voice_ref.<audio> to clone a sample)."
            )

        max_chars = int(self.cfg.get("chunk_chars") or 420)
        chunks = split_script_chunks(text, max_chars=max_chars)
        if not chunks:
            raise RuntimeError("Voice generation produced no text chunks.")

        start = time.time()
        base = self.base_model_path()
        use_clone = bool(self.cfg.get("use_clone", True)) and base is not None

        # Never delete voices/voice_ref.* on --force — that would wipe a user sample.
        # To redesign a synthetic ref, delete voices/voice_ref.wav yourself.

        if existing_ref is not None and not use_clone:
            raise RuntimeError(
                f"Found {existing_ref.original_path} but voice cloning is unavailable. "
                "Install Qwen3-TTS-12Hz-1.7B-Base next to VoiceDesign "
                "(or set tts.base_model_path) and keep tts.use_clone: true."
            )

        if use_clone:
            wav, sr = self._generate_design_then_clone(
                chunks=chunks,
                instruct=instruct,
                language=language,
                seed=seed,
                ref_cache_dir=ref_cache_dir,
                existing_ref=existing_ref,
            )
        else:
            wav, sr = self._generate_voice_design_only(
                chunks=chunks,
                instruct=instruct,
                language=language,
                seed=seed,
            )

        path = _write_audio(wav, sr, dest)
        return path, time.time() - start

    def generate_voice_turns(
        self,
        *,
        turns: list[dict[str, Any]],
        dest: Path,
        force: bool = False,
    ) -> tuple[Path, float]:
        """Synthesize ordered speaker turns and concat into one audio file.

        Each turn dict needs: ``text``, ``ref_cache_dir``, ``instruct``, ``language``,
        optional ``seed``, optional ``speaker`` (for logs).
        """
        if dest.exists() and not force:
            return dest, 0.0
        if not turns:
            raise RuntimeError("Voice generation requires at least one turn.")

        base = self.base_model_path()
        use_clone = bool(self.cfg.get("use_clone", True)) and base is not None
        if not use_clone:
            raise RuntimeError(
                "Multi-voice turns require Base clone weights "
                "(install Qwen3-TTS-12Hz-1.7B-Base and keep tts.use_clone: true)."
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
        # Ensure every speaker has a clone ref (design once per unique ref dir).
        refs_by_dir: dict[str, VoiceRef] = {}
        for turn in prepared:
            ref_dir = Path(turn["ref_cache_dir"])
            key = str(ref_dir.resolve())
            if key in refs_by_dir:
                continue
            existing = resolve_voice_ref(ref_dir)
            if existing is None:
                instruct = str(turn.get("instruct") or "").strip()
                if not instruct:
                    raise RuntimeError(
                        f"Speaker {turn.get('speaker')!r}: no voice_ref under {ref_dir} "
                        "and empty instruct — cannot design a voice."
                    )
                self._ensure_designed_ref(
                    instruct=instruct,
                    language=str(turn.get("language") or "English"),
                    seed=turn.get("seed"),
                    ref_cache_dir=ref_dir,
                )
                existing = resolve_voice_ref(ref_dir)
                if existing is None:
                    raise RuntimeError(f"Failed to design voice_ref under {ref_dir}")
            refs_by_dir[key] = existing

        clone = self._load(base)
        try:
            gen = self._gen_kwargs()
            batch_size = int(self.cfg.get("batch_size") or 4)
            all_wavs: list[np.ndarray] = []
            sr = 24000
            prompt_cache: dict[str, Any] = {}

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
                    prompt_cache[key] = clone.create_voice_clone_prompt(**prompt_kwargs)

                prompt = prompt_cache[key]
                label = ref.original_path.name
                print(
                    f"  [{speaker}] {len(chunks)} chunk(s) via {label}…",
                    flush=True,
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

            wav = _concat_wavs(all_wavs, int(sr))
            path = _write_audio(wav, int(sr), dest)
            return path, time.time() - start
        finally:
            if self.cfg.get("unload_after_use", True):
                _unload_model(clone)

    def _ensure_designed_ref(
        self,
        *,
        instruct: str,
        language: str,
        seed: int | None,
        ref_cache_dir: Path,
    ) -> None:
        """VoiceDesign a short sample into ``ref_cache_dir/voice_ref.wav`` (+ txt)."""
        import soundfile as sf

        ref_cache_dir = Path(ref_cache_dir)
        ref_cache_dir.mkdir(parents=True, exist_ok=True)
        ref_wav_path = voice_ref_wav_path(ref_cache_dir)
        ref_txt_path = voice_ref_txt_path(ref_cache_dir)
        print(f"Designing {ref_wav_path} from instruct…", flush=True)
        design = self._load(self.model_path())
        try:
            _set_seed(seed)
            ref_wavs, ref_sr = design.generate_voice_design(
                text=_CLONE_REF_TEXT,
                language=language,
                instruct=instruct,
                **self._gen_kwargs(),
            )
            sf.write(str(ref_wav_path), ref_wavs[0], ref_sr)
            if not ref_txt_path.exists():
                ref_txt_path.write_text(_CLONE_REF_TEXT + "\n", encoding="utf-8")
        finally:
            if self.cfg.get("unload_after_use", True):
                _unload_model(design)

    def _generate_voice_design_only(
        self,
        *,
        chunks: list[str],
        instruct: str,
        language: str,
        seed: int | None,
    ) -> tuple[np.ndarray, int]:
        model = self._load(self.model_path())
        try:
            _set_seed(seed)
            gen = self._gen_kwargs()
            # Batch when small; otherwise one-by-one to bound VRAM.
            batch_size = int(self.cfg.get("batch_size") or 4)
            wavs: list[np.ndarray] = []
            sr = 24000
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i : i + batch_size]
                n = len(batch)
                out, sr = model.generate_voice_design(
                    text=batch if n > 1 else batch[0],
                    language=[language] * n if n > 1 else language,
                    instruct=[instruct] * n if n > 1 else instruct,
                    **gen,
                )
                wavs.extend(out)
            return _concat_wavs(wavs, sr), int(sr)
        finally:
            if self.cfg.get("unload_after_use", True):
                _unload_model(model)

    def _generate_design_then_clone(
        self,
        *,
        chunks: list[str],
        instruct: str,
        language: str,
        seed: int | None,
        ref_cache_dir: Path | None,
        existing_ref: VoiceRef | None = None,
    ) -> tuple[np.ndarray, int]:
        import soundfile as sf

        base_path = self.base_model_path()
        assert base_path is not None

        if existing_ref is not None:
            ref = existing_ref
            label = ref.original_path.name
            if ref.original_path.resolve() != ref.wav_path.resolve():
                label = f"{ref.original_path.name}→{ref.wav_path.name}"
            if ref.x_vector_only:
                print(
                    f"Cloning from {label} (x-vector only — "
                    f"add {VOICE_REF_TXT_NAME} with the spoken transcript for better quality)...",
                    flush=True,
                )
            else:
                print(
                    f"Cloning from {label} + {VOICE_REF_TXT_NAME}...",
                    flush=True,
                )
            ref_audio: Any = str(ref.wav_path)
            ref_text = ref.ref_text
            x_vector_only = ref.x_vector_only
        else:
            if not instruct.strip():
                raise RuntimeError(
                    "No voices/voice_ref.<audio> and empty instruct — "
                    "cannot design a narrator voice."
                )
            if ref_cache_dir is not None:
                ref_cache_dir.mkdir(parents=True, exist_ok=True)
                ref_wav_path = voice_ref_wav_path(ref_cache_dir)
                ref_txt_path = voice_ref_txt_path(ref_cache_dir)
            else:
                ref_wav_path = None
                ref_txt_path = None

            print(
                "Designing voice_ref.wav from instruct, then cloning narration...",
                flush=True,
            )
            design = self._load(self.model_path())
            try:
                _set_seed(seed)
                ref_wavs, ref_sr = design.generate_voice_design(
                    text=_CLONE_REF_TEXT,
                    language=language,
                    instruct=instruct,
                    **self._gen_kwargs(),
                )
                if ref_wav_path is not None:
                    sf.write(str(ref_wav_path), ref_wavs[0], ref_sr)
                    ref_audio = str(ref_wav_path)
                    # Keep transcript beside the designed sample for later reuse.
                    if ref_txt_path is not None and not ref_txt_path.exists():
                        ref_txt_path.write_text(_CLONE_REF_TEXT + "\n", encoding="utf-8")
                else:
                    ref_audio = (np.asarray(ref_wavs[0], dtype=np.float32), int(ref_sr))
                ref_text = _CLONE_REF_TEXT
                x_vector_only = False
            finally:
                if self.cfg.get("unload_after_use", True):
                    _unload_model(design)

        clone = self._load(base_path)
        try:
            _set_seed(seed)
            prompt_kwargs: dict[str, Any] = {
                "ref_audio": ref_audio,
                "x_vector_only_mode": x_vector_only,
            }
            if not x_vector_only:
                prompt_kwargs["ref_text"] = ref_text
            prompt = clone.create_voice_clone_prompt(**prompt_kwargs)
            gen = self._gen_kwargs()
            batch_size = int(self.cfg.get("batch_size") or 4)
            wavs: list[np.ndarray] = []
            sr = 24000
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i : i + batch_size]
                n = len(batch)
                out, sr = clone.generate_voice_clone(
                    text=batch if n > 1 else batch[0],
                    language=[language] * n if n > 1 else language,
                    voice_clone_prompt=prompt,
                    **gen,
                )
                wavs.extend(out)
            return _concat_wavs(wavs, sr), int(sr)
        finally:
            if self.cfg.get("unload_after_use", True):
                _unload_model(clone)
