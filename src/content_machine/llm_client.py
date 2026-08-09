from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from content_machine.config import load_config
from content_machine.project_log import log_llm_call

_CHAT_PROBE_ATTEMPTS = 3

# Gemma 4 reasoning channel markers (from the model's model.yaml).
_THINK_CHANNEL_RE = re.compile(
    r"<\|channel\>thought([\s\S]*?)(?:<channel\|>|<\|channel\|>)",
    re.IGNORECASE,
)
_THINK_TAG_RE = re.compile(
    r"<think>([\s\S]*?)</think>",
    re.IGNORECASE,
)

# Degeneration signature seen with Gemma 4 under bad KV/SWA settings.
_ORDINAL_LOOP_RE = re.compile(
    r"(?:\bor the\b[\s\S]{0,40}?){12,}",
    re.IGNORECASE,
)

# Process-wide llama.cpp handle so we don't reload a 7GB GGUF from NAS every call.
_llama_instance: Any = None
_llama_path: str | None = None

# Provider+model pairs that already passed the chat probe this process.
_PROBED_MODELS: set[tuple[str, str]] = set()


@dataclass
class ChatResult:
    """Full model exchange — keep raw/thinking for logs, answer for JSON parsing."""

    raw: str
    thinking: str
    answer: str


def lm_studio_server_base(openai_base_url: str) -> str:
    """OpenAI base URL (…/v1) → LM Studio server root for native /api/v1/* calls."""
    parsed = urlparse(openai_base_url.rstrip("/"))
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunparse((parsed.scheme, parsed.netloc, path or "", "", "", ""))


def unload_llm_models() -> None:
    """Free the configured LLM from memory (llama.cpp singleton or LM Studio unload)."""
    LLMClient().unload_models()


def resolve_gguf_path(model_path: str | Path) -> Path:
    """Resolve a .gguf file from a direct path or a model directory."""
    path = Path(model_path).expanduser()
    if path.is_file() and path.suffix.lower() == ".gguf":
        return path
    if path.is_dir():
        ggufs = sorted(
            p
            for p in path.glob("*.gguf")
            if not p.name.startswith("._") and not p.name.lower().startswith("mmproj")
        )
        if not ggufs:
            raise FileNotFoundError(f"No .gguf weights found in {path}")
        # Prefer Q4_0 / Q4_K when multiple quants exist.
        preferred = [
            p for p in ggufs if "q4_0" in p.name.lower() or "q4_k" in p.name.lower()
        ]
        return preferred[0] if preferred else ggufs[0]
    raise FileNotFoundError(f"GGUF model path not found: {path}")


def extract_thinking(text: str) -> tuple[str, str]:
    """Split raw model text into (thinking, answer_without_thinking)."""
    chunks: list[str] = []
    for pattern in (_THINK_CHANNEL_RE, _THINK_TAG_RE):
        for match in pattern.finditer(text):
            chunk = (match.group(1) or "").strip()
            if chunk:
                chunks.append(chunk)
    answer = strip_thinking(text)
    return "\n\n".join(chunks), answer


def strip_thinking(text: str) -> str:
    """Remove Gemma/Qwen-style thinking channels so JSON parsing sees only the answer."""
    text = _THINK_CHANNEL_RE.sub("", text)
    text = _THINK_TAG_RE.sub("", text)
    return text.strip()


class LLMClient:
    """LLM backend. Default is in-process llama.cpp (GGUF); LM Studio remains optional."""

    def __init__(self) -> None:
        cfg = load_config()["llm"]
        self.cfg = cfg
        self.provider = str(cfg.get("provider", "llama_cpp")).lower()
        self.model = str(cfg.get("model", "local-gguf"))
        self.temperature = float(cfg.get("temperature", 0.3))
        self.unload_after_use = bool(cfg.get("unload_after_use", True))
        self.max_tokens = int(cfg.get("max_tokens", 18432))
        self.enable_thinking = bool(cfg.get("enable_thinking", True))
        # Stream tokens to stderr live (LM Studio–style developer view).
        self.log_stream = bool(cfg.get("log_stream", True))
        self.repeat_penalty = float(cfg.get("repeat_penalty", 1.12))
        self._openai = None
        self._server_base = ""
        if self.provider in ("lmstudio", "openai"):
            from openai import OpenAI

            raw_timeout = cfg.get("timeout_sec", 120)
            timeout: float | None
            if raw_timeout is None or raw_timeout == 0:
                timeout = None
            else:
                timeout = float(raw_timeout)
            self.base_url = cfg["base_url"]
            self._server_base = lm_studio_server_base(self.base_url)
            self._openai = OpenAI(
                base_url=self.base_url,
                api_key="lm-studio",
                timeout=timeout,
            )

    def _model_label(self) -> str:
        if self.provider == "llama_cpp":
            try:
                return resolve_gguf_path(self.cfg["model_path"]).name
            except Exception:
                return str(self.cfg.get("model_path", "gguf"))
        return self.model

    def _chat_kwargs(self, **overrides: Any) -> dict[str, Any]:
        kwargs = dict(overrides)
        if "max_tokens" not in kwargs and self.max_tokens > 0:
            kwargs["max_tokens"] = self.max_tokens
        return kwargs

    def list_model_ids(self) -> list[str]:
        if self.provider == "llama_cpp":
            try:
                return [str(resolve_gguf_path(self.cfg["model_path"]))]
            except Exception:
                return []
        assert self._openai is not None
        models = self._openai.models.list()
        return [m.id for m in models.data]

    def health_check(self) -> bool:
        try:
            if self.provider == "llama_cpp":
                resolve_gguf_path(self.cfg["model_path"])
                return True
            assert self._openai is not None
            self._openai.models.list()
            return True
        except Exception:
            return False

    def _probe_cache_key(self) -> tuple[str, str]:
        if self.provider == "llama_cpp":
            return (self.provider, str(self.cfg.get("model_path", "")))
        return (self.provider, self.model)

    def require_configured_model(self) -> None:
        """Raise if the configured backend cannot serve chat completions.

        The (expensive) chat probe runs once per provider+model per process;
        later calls only re-check reachability.
        """
        if self.provider == "llama_cpp":
            path = self.cfg.get("model_path")
            if not path:
                raise RuntimeError(
                    "llm.model_path is required when provider=llama_cpp "
                    "(path to a .gguf file or directory containing one)."
                )
            try:
                resolve_gguf_path(path)
            except FileNotFoundError as exc:
                raise RuntimeError(str(exc)) from exc
            if self._probe_cache_key() not in _PROBED_MODELS:
                try:
                    self._run_chat_probe()
                except Exception as exc:
                    raise RuntimeError(
                        f"llama.cpp model {path!r} failed the chat probe: {exc}"
                    ) from exc
                _PROBED_MODELS.add(self._probe_cache_key())
            return

        if not self.health_check():
            raise RuntimeError(
                "LM Studio is not reachable. Start LM Studio and load the configured model, "
                "or set llm.provider: llama_cpp to run the GGUF in-process."
            )
        loaded = self.list_model_ids()
        if self.model not in loaded:
            raise RuntimeError(
                f"Configured LLM model {self.model!r} is not loaded in LM Studio. "
                f"Loaded models: {', '.join(loaded) or '(none)'}"
            )
        if self._probe_cache_key() not in _PROBED_MODELS:
            try:
                self._run_chat_probe()
            except Exception as exc:
                raise RuntimeError(
                    f"LM Studio model {self.model!r} failed the chat probe: {exc}"
                ) from exc
            _PROBED_MODELS.add(self._probe_cache_key())

    def _run_chat_probe(self) -> None:
        """Lightweight chat ping; reasoning models may return empty on the first try."""
        last_error: str | None = None
        # Probes stay quiet — don't spam the stream log.
        prev_stream = self.log_stream
        self.log_stream = False
        try:
            for attempt in range(1, _CHAT_PROBE_ATTEMPTS + 1):
                result = self._chat(
                    [{"role": "user", "content": "Reply with exactly: OK"}],
                    temperature=0.0,
                )
                if result.answer or result.raw:
                    return
                last_error = "LLM returned an empty response to the health probe."
                if attempt < _CHAT_PROBE_ATTEMPTS:
                    print(
                        f"Health probe attempt {attempt}/{_CHAT_PROBE_ATTEMPTS} returned empty; retrying...",
                        file=sys.stderr,
                    )
        finally:
            self.log_stream = prev_stream
        raise RuntimeError(last_error or "LLM health probe failed.")

    def _chat(self, messages: list[dict[str, str]], temperature: float | None = None) -> ChatResult:
        temp = self.temperature if temperature is None else temperature
        if self.provider == "llama_cpp":
            return self._chat_llama_cpp(messages, temp)
        return self._chat_openai(messages, temp)

    def _chat_openai(self, messages: list[dict[str, str]], temperature: float) -> ChatResult:
        assert self._openai is not None
        response = self._openai.chat.completions.create(
            **self._chat_kwargs(
                model=self.model,
                messages=messages,
                temperature=temperature,
            )
        )
        raw = _assistant_text(response.choices[0].message)
        thinking, answer = extract_thinking(raw)
        return ChatResult(raw=raw, thinking=thinking, answer=answer)

    def _chat_llama_cpp(self, messages: list[dict[str, str]], temperature: float) -> ChatResult:
        llm = _get_llama(self.cfg)
        create_kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens if self.max_tokens > 0 else None,
            "repeat_penalty": self.repeat_penalty,
        }
        # Gemma thinking toggle — only when this llama-cpp build accepts it.
        if _supports_chat_template_kwargs(llm):
            create_kwargs["chat_template_kwargs"] = {
                "enable_thinking": self.enable_thinking,
            }
        if self.log_stream:
            return self._chat_llama_cpp_stream(llm, create_kwargs)
        response = llm.create_chat_completion(**create_kwargs)
        choice = response["choices"][0]["message"]
        raw = (choice.get("content") or "").strip()
        reasoning = (choice.get("reasoning_content") or "").strip()
        if reasoning and reasoning not in raw:
            raw = f"<|channel>thought\n{reasoning}\n<channel|>{raw}"
        _raise_if_degeneration(raw)
        thinking, answer = extract_thinking(raw)
        if not thinking and reasoning:
            thinking = reasoning
        return ChatResult(raw=raw, thinking=thinking, answer=answer)

    def _chat_llama_cpp_stream(self, llm: Any, create_kwargs: dict[str, Any]) -> ChatResult:
        """Stream tokens to stderr live (LM Studio–style) while collecting the full text."""
        print("\n─── LLM stream ───", file=sys.stderr, flush=True)
        parts: list[str] = []
        stream_kwargs = dict(create_kwargs, stream=True)
        try:
            stream = llm.create_chat_completion(**stream_kwargs)
        except TypeError:
            # Streaming unsupported — fall back to non-stream.
            response = llm.create_chat_completion(
                **{k: v for k, v in create_kwargs.items() if k != "stream"}
            )
            choice = response["choices"][0]["message"]
            raw = (choice.get("content") or "").strip()
            _raise_if_degeneration(raw)
            thinking, answer = extract_thinking(raw)
            if raw:
                print(raw, file=sys.stderr, flush=True)
            print("─── end stream ───\n", file=sys.stderr, flush=True)
            return ChatResult(raw=raw, thinking=thinking, answer=answer)

        reasoning_parts: list[str] = []
        for chunk in stream:
            try:
                delta = chunk["choices"][0].get("delta") or {}
            except (KeyError, IndexError, TypeError):
                continue
            content_piece = delta.get("content") or ""
            reasoning_piece = delta.get("reasoning_content") or ""
            piece = content_piece or reasoning_piece
            if not piece:
                continue
            # Keep reasoning out of the answer buffer so JSON parsing never
            # sees stray braces from the model's thinking.
            if content_piece:
                parts.append(content_piece)
            else:
                reasoning_parts.append(reasoning_piece)
            print(piece, end="", file=sys.stderr, flush=True)
            # Abort early so a runaway ordinal loop doesn't burn the full max_tokens.
            if (len(parts) + len(reasoning_parts)) % 32 == 0:
                so_far = "".join(reasoning_parts) + "".join(parts)
                if _ORDINAL_LOOP_RE.search(so_far):
                    print(
                        "\n─── abort: repetition loop detected ───\n",
                        file=sys.stderr,
                        flush=True,
                    )
                    raise RuntimeError(
                        "LLM entered a repetition loop (ordinal/or-the cascade). "
                        "Retrying with a fresh sample."
                    )
        print("\n─── end stream ───\n", file=sys.stderr, flush=True)
        raw = "".join(parts).strip()
        reasoning = "".join(reasoning_parts).strip()
        if reasoning and reasoning not in raw:
            raw = f"<|channel>thought\n{reasoning}\n<channel|>{raw}"
        _raise_if_degeneration(raw)
        thinking, answer = extract_thinking(raw)
        if not thinking and reasoning:
            thinking = reasoning
        return ChatResult(raw=raw, thinking=thinking, answer=answer)

    def complete_json(
        self,
        system: str,
        user: str,
        retries: int = 2,
        max_tokens: int | None = None,
    ) -> Any:
        # Optional per-call override; otherwise use configured max_tokens.
        if max_tokens is not None:
            prev = self.max_tokens
            self.max_tokens = max_tokens
        else:
            prev = None
        try:
            self.require_configured_model()
            last_error: Exception | None = None
            model_label = self._model_label()
            for attempt in range(retries + 1):
                started = time.perf_counter()
                result: ChatResult | None = None
                try:
                    if self.log_stream:
                        print(
                            f"\nLLM call attempt {attempt + 1}/{retries + 1} "
                            f"[{self.provider} / {model_label}] "
                            f"(thinking={self.enable_thinking}, max_tokens={self.max_tokens})",
                            file=sys.stderr,
                            flush=True,
                        )
                    result = self._chat(
                        [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ]
                    )
                    elapsed = time.perf_counter() - started
                    if not result.answer and not result.raw:
                        raise RuntimeError(
                            "LLM returned an empty response after stripping thinking. "
                            "Often means max_tokens was exhausted by reasoning — raise "
                            "llm.max_tokens, or check the GGUF loaded correctly."
                        )
                    parsed = _parse_json(result.answer or result.raw)
                    log_llm_call(
                        system=system,
                        user=user,
                        response=parsed,
                        model=model_label,
                        provider=self.provider,
                        raw_response=result.raw,
                        thinking=result.thinking or None,
                        answer=result.answer or None,
                        elapsed_sec=elapsed,
                        attempt=attempt + 1,
                        max_tokens=self.max_tokens,
                        n_ctx=int(self.cfg.get("n_ctx", 0)) or None,
                        enable_thinking=self.enable_thinking,
                    )
                    return parsed
                except Exception as exc:
                    elapsed = time.perf_counter() - started
                    last_error = exc
                    log_llm_call(
                        system=system,
                        user=user,
                        error=f"{type(exc).__name__}: {exc}",
                        model=model_label,
                        provider=self.provider,
                        raw_response=result.raw if result else None,
                        thinking=result.thinking if result else None,
                        answer=result.answer if result else None,
                        elapsed_sec=elapsed,
                        attempt=attempt + 1,
                        max_tokens=self.max_tokens,
                        n_ctx=int(self.cfg.get("n_ctx", 0)) or None,
                        enable_thinking=self.enable_thinking,
                    )
                    if attempt < retries:
                        print(
                            f"LLM JSON attempt {attempt + 1}/{retries + 1} failed "
                            f"({type(exc).__name__}); retrying...",
                            file=sys.stderr,
                        )
            raise RuntimeError(f"LLM JSON parse failed: {last_error}")
        finally:
            if prev is not None:
                self.max_tokens = prev

    def unload_models(self) -> None:
        """Free VRAM/RAM used by the LLM backend."""
        if not self.unload_after_use:
            return
        if self.provider == "llama_cpp":
            _unload_llama()
            return
        instance_id = self._resolve_instance_id()
        url = f"{self._server_base}/api/v1/models/unload"
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(url, json={"instance_id": instance_id})
                resp.raise_for_status()
        except Exception as exc:
            print(
                f"Warning: failed to unload LM Studio model {instance_id!r}: {exc}",
                file=sys.stderr,
            )

    def _resolve_instance_id(self) -> str:
        """Prefer a loaded instance id from the native models API; fall back to config model."""
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(f"{self._server_base}/api/v1/models")
                resp.raise_for_status()
                for model in resp.json().get("models", []):
                    key = str(model.get("key", ""))
                    for inst in model.get("loaded_instances", []):
                        inst_id = str(inst.get("id", ""))
                        if inst_id == self.model or key == self.model:
                            return inst_id
        except Exception:
            pass
        return self.model


def _get_llama(cfg: dict[str, Any]) -> Any:
    """Load (or reuse) the in-process GGUF model via llama-cpp-python."""
    global _llama_instance, _llama_path
    gguf = str(resolve_gguf_path(cfg["model_path"]))
    if _llama_instance is not None and _llama_path == gguf:
        return _llama_instance
    if _llama_instance is not None:
        _unload_llama()
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError(
            "llama-cpp-python is required for llm.provider=llama_cpp. "
            "Install with: CMAKE_ARGS='-DGGML_METAL=on' pip install llama-cpp-python"
        ) from exc

    max_tokens = int(cfg.get("max_tokens", 18432))
    prompt_reserve = int(cfg.get("prompt_reserve_tokens", 8192))
    n_ctx = int(cfg.get("n_ctx", 32768))
    min_ctx = max_tokens + prompt_reserve
    if n_ctx < min_ctx:
        print(
            f"Raising n_ctx {n_ctx} → {min_ctx} "
            f"(max_tokens={max_tokens} + prompt_reserve={prompt_reserve})",
            file=sys.stderr,
        )
        n_ctx = min_ctx

    n_gpu_layers = int(cfg.get("n_gpu_layers", -1))
    n_threads = cfg.get("n_threads")
    print(
        f"Loading GGUF via llama.cpp: {gguf} "
        f"(n_ctx={n_ctx}, max_tokens={max_tokens}, n_gpu_layers={n_gpu_layers})...",
        file=sys.stderr,
    )
    kwargs: dict[str, Any] = {
        "model_path": gguf,
        "n_ctx": n_ctx,
        "n_gpu_layers": n_gpu_layers,
        "verbose": bool(cfg.get("verbose", False)),
    }
    if n_threads is not None:
        kwargs["n_threads"] = int(n_threads)
    # Compact SWA KV (default full-size SWA OOMs Gemma 4 12B on ~24GB Metal).
    if "swa_full" in cfg:
        kwargs["swa_full"] = bool(cfg.get("swa_full"))
    else:
        kwargs["swa_full"] = False
    # Gemma 4 + flash_attn has been flaky on Metal; opt-in only.
    if cfg.get("flash_attn", False):
        kwargs["flash_attn"] = True
    try:
        _llama_instance = Llama(**kwargs)
    except TypeError as exc:
        cleaned = {
            k: v for k, v in kwargs.items() if k not in ("swa_full", "flash_attn")
        }
        if cleaned.keys() == kwargs.keys():
            raise
        print(
            f"Warning: Llama() TypeError ({exc}); "
            "retrying without swa_full/flash_attn.",
            file=sys.stderr,
        )
        _llama_instance = Llama(**cleaned)
    _llama_path = gguf
    return _llama_instance


def _supports_chat_template_kwargs(llm: Any) -> bool:
    """True when create_chat_completion accepts chat_template_kwargs."""
    try:
        import inspect

        params = inspect.signature(llm.create_chat_completion).parameters
    except (TypeError, ValueError):
        return False
    return "chat_template_kwargs" in params


def _raise_if_degeneration(text: str) -> None:
    if text and _ORDINAL_LOOP_RE.search(text):
        raise RuntimeError(
            "LLM entered a repetition loop (ordinal/or-the cascade). "
            "Retrying with a fresh sample."
        )


def _unload_llama() -> None:
    global _llama_instance, _llama_path
    if _llama_instance is not None:
        try:
            close = getattr(_llama_instance, "close", None)
            if callable(close):
                close()
        except Exception:
            pass
        try:
            del _llama_instance
        except Exception:
            pass
    _llama_instance = None
    _llama_path = None
    from content_machine.memory import release_accelerator_memory

    release_accelerator_memory()


def _assistant_text(message: Any) -> str:
    """Visible assistant text; reasoning models may use reasoning_content on short replies."""
    content = (getattr(message, "content", None) or "").strip()
    if content:
        return content
    reasoning = getattr(message, "reasoning_content", None)
    if reasoning is None:
        extra = getattr(message, "model_extra", None) or {}
        if isinstance(extra, dict):
            reasoning = extra.get("reasoning_content")
    return (reasoning or "").strip()


def _repair_llm_json(text: str) -> str:
    """Best-effort fixups for common LLM JSON mistakes."""
    # `,"}` / `,"]` — started next key then abandoned the object/array.
    text = re.sub(r',\s*"\s*([}\]])', r"\1", text)
    # `},"{"next` — stray quote between array objects.
    text = re.sub(r'\}\s*,\s*"\s*\{', "},{", text)
    # Trailing commas before } or ].
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r",(\s*[}\]])", r"\1", text)
    return text


def _parse_json(text: str) -> Any:
    text = strip_thinking(text.strip())
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    candidates: list[str] = []
    for pattern in (r"\{[\s\S]*\}", r"\[[\s\S]*\]"):
        match = re.search(pattern, text)
        if match:
            candidates.append(match.group(0))
    candidates.append(text)

    last_error: Exception | None = None
    for candidate in candidates:
        for attempt in (candidate, _repair_llm_json(candidate)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError as exc:
                last_error = exc
    if last_error is not None:
        raise last_error
    return json.loads(text)
