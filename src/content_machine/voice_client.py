from __future__ import annotations

import gc
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from content_machine.config import load_config, resolve_path

# Short line used only when design→clone builds a reusable speaker prompt.
_CLONE_REF_TEXT = (
    "Hello. This is a clear sample of my speaking voice for narration."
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
        import torch

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if getattr(torch, "mps", None) is not None:
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
    except Exception:
        pass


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
        if not instruct.strip():
            raise RuntimeError("Voice generation requires a non-empty instruct.")

        max_chars = int(self.cfg.get("chunk_chars") or 420)
        chunks = split_script_chunks(text, max_chars=max_chars)
        if not chunks:
            raise RuntimeError("Voice generation produced no text chunks.")

        start = time.time()
        base = self.base_model_path()
        use_clone = bool(self.cfg.get("use_clone", True)) and base is not None

        if force and ref_cache_dir is not None:
            stale = ref_cache_dir / "voice_ref.wav"
            stale.unlink(missing_ok=True)

        if use_clone:
            wav, sr = self._generate_design_then_clone(
                chunks=chunks,
                instruct=instruct,
                language=language,
                seed=seed,
                ref_cache_dir=ref_cache_dir,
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
    ) -> tuple[np.ndarray, int]:
        import soundfile as sf

        base_path = self.base_model_path()
        assert base_path is not None

        ref_wav_path: Path | None = None
        if ref_cache_dir is not None:
            ref_cache_dir.mkdir(parents=True, exist_ok=True)
            ref_wav_path = ref_cache_dir / "voice_ref.wav"

        # Reuse cached ref when present (same instruct/seed assumed by caller via force).
        if ref_wav_path is not None and ref_wav_path.exists():
            ref_audio = str(ref_wav_path)
            ref_text = _CLONE_REF_TEXT
        else:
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
                else:
                    ref_audio = (np.asarray(ref_wavs[0], dtype=np.float32), int(ref_sr))
                ref_text = _CLONE_REF_TEXT
            finally:
                if self.cfg.get("unload_after_use", True):
                    _unload_model(design)

        clone = self._load(base_path)
        try:
            _set_seed(seed)
            prompt = clone.create_voice_clone_prompt(
                ref_audio=ref_audio,
                ref_text=ref_text,
                x_vector_only_mode=False,
            )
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
