"""Append-only project pipeline logging (JSONL + human-readable).

Usage:
  with project_logging(project_dir, stage="plan-scenes"):
      ...  # LLM / image calls auto-log when project context is set

Events land in:
  <project>/logs/pipeline.jsonl   — one JSON object per line
  <project>/logs/pipeline.log     — human-readable mirror
  <project>/logs/sessions/<ts>-<stage>.log — per CLI invocation transcript

By default logs stay compact (metadata + short summaries). Pass ``--debug`` on
the CLI (or call ``set_debug_logging(True)``) for full LLM payloads and prompts.
"""

from __future__ import annotations

import json
import traceback
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from content_machine.progress import bind_reporter

_project_dir: ContextVar[Path | None] = ContextVar("project_log_dir", default=None)
_stage: ContextVar[str | None] = ContextVar("project_log_stage", default=None)
_session_log: ContextVar[Path | None] = ContextVar("project_log_session", default=None)
_debug_logging: ContextVar[bool] = ContextVar("project_log_debug", default=False)


def set_debug_logging(enabled: bool) -> None:
    """Enable/disable verbose payload logging for the current context."""
    _debug_logging.set(bool(enabled))


def is_debug_logging() -> bool:
    return bool(_debug_logging.get())


def logs_dir(project_dir: Path) -> Path:
    path = Path(project_dir) / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def current_project_dir() -> Path | None:
    return _project_dir.get()


def current_stage() -> str | None:
    return _stage.get()


@contextmanager
def project_logging(
    project_dir: Path,
    stage: str,
    *,
    debug: bool | None = None,
) -> Iterator[Path]:
    """Bind logging to a project for the duration of a CLI/pipeline stage."""
    project_dir = Path(project_dir).resolve()
    logs = logs_dir(project_dir)
    sessions = logs / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_stage = "".join(c if c.isalnum() or c in "-_" else "-" for c in stage)
    session_path = sessions / f"{stamp}-{safe_stage}.log"

    token_dir = _project_dir.set(project_dir)
    token_stage = _stage.set(stage)
    token_session = _session_log.set(session_path)
    token_debug = None
    if debug is not None:
        token_debug = _debug_logging.set(bool(debug))
    try:
        with bind_reporter() as reporter:
            log_event(
                "stage_start",
                stage=stage,
                message=f"Starting {stage}",
                data={
                    "project_dir": str(project_dir),
                    "session_log": str(session_path),
                    "debug": is_debug_logging(),
                },
            )
            with reporter.stage(stage):
                yield session_path
            log_event("stage_end", stage=stage, message=f"Finished {stage}")
    except Exception as exc:
        log_event(
            "stage_error",
            stage=stage,
            message=f"{type(exc).__name__}: {exc}",
            data={"traceback": traceback.format_exc()},
        )
        raise
    finally:
        if token_debug is not None:
            _debug_logging.reset(token_debug)
        _session_log.reset(token_session)
        _stage.reset(token_stage)
        _project_dir.reset(token_dir)


def log_event(
    event: str,
    *,
    message: str = "",
    stage: str | None = None,
    data: dict[str, Any] | None = None,
    project_dir: Path | None = None,
) -> None:
    """Append one structured event. No-op if no project context and no explicit dir."""
    root = Path(project_dir).resolve() if project_dir else current_project_dir()
    if root is None:
        return

    payload: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "stage": stage or current_stage() or "",
        "message": message,
        "data": data or {},
    }

    logs = logs_dir(root)
    jsonl_path = logs / "pipeline.jsonl"
    text_path = logs / "pipeline.log"
    line = json.dumps(payload, ensure_ascii=False, default=str)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")

    human = _format_human(payload)
    with text_path.open("a", encoding="utf-8") as f:
        f.write(human)

    session = _session_log.get()
    if session is not None:
        with session.open("a", encoding="utf-8") as f:
            f.write(human)


def log_llm_call(
    *,
    system: str,
    user: str,
    response: Any | None = None,
    error: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    raw_response: str | None = None,
    thinking: str | None = None,
    answer: str | None = None,
    elapsed_sec: float | None = None,
    attempt: int | None = None,
    max_tokens: int | None = None,
    n_ctx: int | None = None,
    enable_thinking: bool | None = None,
) -> None:
    """Log an LLM exchange.

    Compact by default (sizes + metadata). With ``--debug``, includes full
    prompts, thinking, raw text, and parsed JSON.
    """
    data: dict[str, Any] = {
        "model": model,
        "provider": provider,
        "attempt": attempt,
        "elapsed_sec": elapsed_sec,
        "max_tokens": max_tokens,
        "n_ctx": n_ctx,
        "enable_thinking": enable_thinking,
        "error": error,
    }
    if is_debug_logging():
        data.update(
            {
                "system": system,
                "user": user,
                "thinking": thinking,
                "raw_response": raw_response,
                "answer": answer,
                "response": response,
            }
        )
    else:
        data["system_chars"] = len(system or "")
        data["user_chars"] = len(user or "")
        data["thinking_chars"] = len(thinking or "")
        data["answer_chars"] = len(answer or "")
        data["raw_chars"] = len(raw_response or "")
        if response is not None:
            data["response_type"] = type(response).__name__
    log_event(
        "llm_call",
        message=error or "LLM JSON completion",
        data=data,
    )


def log_image_job(
    *,
    filename: str,
    prompt: str,
    seed: int | None,
    dest: str | None = None,
    source: str | None = None,
    elapsed_sec: float | None = None,
    skipped: bool = False,
    error: str | None = None,
    scene_id: int | None = None,
    beat_id: int | None = None,
) -> None:
    prompt_out: str | None
    if is_debug_logging():
        prompt_out = prompt
    elif prompt:
        prompt_out = prompt if len(prompt) <= 96 else f"{prompt[:93]}..."
    else:
        prompt_out = prompt
    log_event(
        "image_job",
        message=error or ("skipped existing" if skipped else f"image {filename}"),
        data={
            "filename": filename,
            "scene_id": scene_id,
            "beat_id": beat_id,
            "prompt": prompt_out,
            "prompt_chars": len(prompt or ""),
            "seed": seed,
            "dest": dest,
            "source": source,
            "elapsed_sec": elapsed_sec,
            "skipped": skipped,
            "error": error,
        },
    )


def log_artifact(path: Path | str, *, note: str = "") -> None:
    p = Path(path)
    log_event(
        "artifact",
        message=note or f"wrote {p.name}",
        data={"path": str(p), "exists": p.exists(), "bytes": p.stat().st_size if p.exists() else None},
    )


def _format_human(payload: dict[str, Any]) -> str:
    ts = payload.get("ts", "")
    stage = payload.get("stage") or "-"
    event = payload.get("event", "")
    message = payload.get("message") or ""
    data = payload.get("data") or {}
    parts = [f"[{ts}] [{stage}] {event}"]
    if message:
        parts.append(f" — {message}")
    parts.append("\n")
    if not data:
        return "".join(parts)

    # Pretty-print nested text fields clearly for review.
    for key, value in data.items():
        if value is None or value == "":
            continue
        if isinstance(value, (dict, list)):
            rendered = json.dumps(value, ensure_ascii=False, indent=2, default=str)
            parts.append(f"  {key}:\n{_indent(rendered, 4)}\n")
        elif isinstance(value, str) and ("\n" in value or len(value) > 120):
            parts.append(f"  {key}:\n{_indent(value, 4)}\n")
        else:
            parts.append(f"  {key}: {value}\n")
    parts.append("\n")
    return "".join(parts)


def _indent(text: str, spaces: int) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line else line for line in text.splitlines())
