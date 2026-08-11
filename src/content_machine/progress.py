"""Console progress reporting (Rich when TTY, plain lines otherwise).

File logging stays in ``project_log``; this module is console-only.
Deep callers (Comfy, TTS) use ``current_reporter()`` without threading args.
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Protocol

_reporter: ContextVar["ProgressReporter | None"] = ContextVar(
    "progress_reporter", default=None
)


def format_duration(seconds: float) -> str:
    secs = max(0, int(seconds))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h {mins:02d}m"


def format_eta(elapsed: float, done: int, total: int) -> str | None:
    if done <= 0 or total <= done:
        return None
    per = elapsed / done
    return format_duration(per * (total - done))


def use_rich_progress() -> bool:
    """Prefer Rich live display on an interactive stderr; plain lines otherwise."""
    if os.environ.get("CI") or os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("CONTENT_MACHINE_PLAIN_PROGRESS", "").strip() in (
        "1",
        "true",
        "yes",
    ):
        return False
    # Pytest captures streams; Live display interferes with test output.
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    try:
        return sys.stderr.isatty()
    except Exception:
        return False


class ProgressReporter(Protocol):
    def log(self, message: str) -> None: ...

    @contextmanager
    def stage(self, name: str) -> Iterator[None]: ...

    @contextmanager
    def task(
        self, label: str, *, total: float | None = None
    ) -> Iterator[None]: ...

    @contextmanager
    def indeterminate(self, label: str) -> Iterator[None]: ...

    def advance(self, n: float = 1, *, description: str | None = None) -> None: ...

    def update(
        self,
        *,
        completed: float | None = None,
        total: float | None = None,
        description: str | None = None,
        advance: float | None = None,
    ) -> None: ...


class PlainProgressReporter:
    """Line-oriented progress for non-TTY / CI (mirrors legacy print style)."""

    def __init__(self) -> None:
        self._task_stack: list[dict[str, object]] = []
        self._last_signature: str = ""
        self._last_print: float = 0.0

    def log(self, message: str) -> None:
        print(message, flush=True)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        self.log(f"▶ {name}")
        start = time.time()
        # Push a frame (like the Rich reporter) so bare update() calls under a
        # stage get counts + throttling instead of unthrottled description spam.
        self._task_stack.append(
            {"label": name, "total": None, "completed": 0.0, "start": start}
        )
        try:
            yield
        except Exception:
            self._task_stack.pop()
            self.log(f"✗ {name} · failed · {format_duration(time.time() - start)}")
            raise
        else:
            self._task_stack.pop()
            self.log(f"✓ {name} · done · {format_duration(time.time() - start)}")

    @contextmanager
    def task(self, label: str, *, total: float | None = None) -> Iterator[None]:
        self._task_stack.append(
            {
                "label": label,
                "total": total,
                "completed": 0.0,
                "start": time.time(),
            }
        )
        if total is not None:
            self.log(f"  {label} · 0/{_fmt_total(total)}")
        else:
            self.log(f"  {label}…")
        try:
            yield
        finally:
            state = self._task_stack.pop()
            elapsed = format_duration(time.time() - float(state["start"]))
            total_v = state["total"]
            completed = float(state["completed"])
            if total_v is not None:
                self.log(
                    f"  {state['label']} · {_fmt_n(completed)}/{_fmt_total(float(total_v))} "
                    f"· {elapsed}"
                )
            else:
                self.log(f"  {state['label']} · done · {elapsed}")

    @contextmanager
    def indeterminate(self, label: str) -> Iterator[None]:
        with self.task(label, total=None):
            yield

    def advance(self, n: float = 1, *, description: str | None = None) -> None:
        self.update(advance=n, description=description)

    def update(
        self,
        *,
        completed: float | None = None,
        total: float | None = None,
        description: str | None = None,
        advance: float | None = None,
    ) -> None:
        if not self._task_stack:
            if description:
                signature = f"|{description}"
                now = time.time()
                if signature != self._last_signature or now - self._last_print >= 15.0:
                    self.log(f"  {description}")
                    self._last_signature = signature
                    self._last_print = now
            return
        state = self._task_stack[-1]
        if total is not None:
            state["total"] = total
        if completed is not None:
            state["completed"] = float(completed)
        elif advance is not None:
            state["completed"] = float(state["completed"]) + float(advance)
        label = str(state["label"])
        total_v = state["total"]
        done = float(state["completed"])
        elapsed = time.time() - float(state["start"])
        parts = [f"  … {label}"]
        if total_v is not None and float(total_v) > 0:
            parts.append(f"{_fmt_n(done)}/{_fmt_total(float(total_v))}")
            eta = format_eta(elapsed, int(done), int(float(total_v)))
            if eta:
                parts.append(f"ETA ~{eta}")
        if description:
            parts.append(description)
        parts.append(format_duration(elapsed))
        line = " · ".join(parts)
        signature = f"{label}|{done}|{total_v}|{description}"
        now = time.time()
        if signature != self._last_signature or now - self._last_print >= 15.0:
            self.log(line)
            self._last_signature = signature
            self._last_print = now


class RichProgressReporter:
    """Live Rich Progress bars when stderr is a TTY."""

    def __init__(self) -> None:
        from rich.console import Console
        from rich.progress import (
            BarColumn,
            MofNCompleteColumn,
            Progress,
            SpinnerColumn,
            TaskProgressColumn,
            TextColumn,
            TimeElapsedColumn,
            TimeRemainingColumn,
        )

        self._console = Console(stderr=True)
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.description}[/bold]"),
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=self._console,
            transient=False,
            expand=False,
        )
        self._task_stack: list[int] = []
        self._started = False

    def start(self) -> None:
        if not self._started:
            self._progress.start()
            self._started = True

    def stop(self) -> None:
        if self._started:
            self._progress.stop()
            self._started = False

    def log(self, message: str) -> None:
        if self._started:
            self._console.log(message, markup=False)
        else:
            print(message, flush=True)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        self.start()
        self.log(f"▶ {name}")
        start = time.time()
        task_id = self._progress.add_task(name, total=None)
        self._task_stack.append(task_id)
        try:
            yield
        except Exception:
            self._progress.update(task_id, description=f"✗ {name}")
            self.log(f"✗ {name} · failed · {format_duration(time.time() - start)}")
            raise
        else:
            self._progress.update(task_id, description=f"✓ {name}", completed=1, total=1)
            self.log(f"✓ {name} · done · {format_duration(time.time() - start)}")
        finally:
            self._task_stack.pop()
            self._progress.remove_task(task_id)

    @contextmanager
    def task(self, label: str, *, total: float | None = None) -> Iterator[None]:
        self.start()
        task_id = self._progress.add_task(label, total=total)
        self._task_stack.append(task_id)
        try:
            yield
            if total is not None:
                self._progress.update(task_id, completed=total)
            else:
                self._progress.update(task_id, completed=1, total=1)
        finally:
            self._task_stack.pop()
            self._progress.remove_task(task_id)

    @contextmanager
    def indeterminate(self, label: str) -> Iterator[None]:
        with self.task(label, total=None):
            yield

    def advance(self, n: float = 1, *, description: str | None = None) -> None:
        self.update(advance=n, description=description)

    def update(
        self,
        *,
        completed: float | None = None,
        total: float | None = None,
        description: str | None = None,
        advance: float | None = None,
    ) -> None:
        if not self._task_stack:
            if description:
                self.log(description)
            return
        self.start()
        task_id = self._task_stack[-1]
        kwargs: dict[str, object] = {}
        if completed is not None:
            kwargs["completed"] = completed
        if total is not None:
            kwargs["total"] = total
        if advance is not None:
            kwargs["advance"] = advance
        if description is not None:
            kwargs["description"] = description
        if kwargs:
            self._progress.update(task_id, **kwargs)  # type: ignore[arg-type]


def create_reporter(*, force_plain: bool | None = None) -> ProgressReporter:
    """Build a reporter; Rich when interactive unless ``force_plain``."""
    plain = force_plain if force_plain is not None else not use_rich_progress()
    if plain:
        return PlainProgressReporter()
    return RichProgressReporter()


def current_reporter() -> ProgressReporter:
    """Active reporter, or a process-local plain fallback."""
    reporter = _reporter.get()
    if reporter is not None:
        return reporter
    return _fallback_reporter()


_fallback: ProgressReporter | None = None


def _fallback_reporter() -> ProgressReporter:
    global _fallback
    if _fallback is None:
        _fallback = PlainProgressReporter()
    return _fallback


@contextmanager
def bind_reporter(
    reporter: ProgressReporter | None = None,
    *,
    force_plain: bool | None = None,
) -> Iterator[ProgressReporter]:
    """Bind a reporter for the current context (CLI stage / tests).

    Nested binds reuse the already-active reporter — starting a second Rich
    ``Live`` display would raise ``rich.errors.LiveError``.
    """
    if reporter is None:
        active = _reporter.get()
        if active is not None:
            yield active
            return
    r = reporter if reporter is not None else create_reporter(force_plain=force_plain)
    token = _reporter.set(r)
    started_rich = False
    try:
        if isinstance(r, RichProgressReporter):
            r.start()
            started_rich = True
        yield r
    finally:
        if started_rich and isinstance(r, RichProgressReporter):
            r.stop()
        _reporter.reset(token)


def _fmt_n(n: float) -> str:
    return str(int(n)) if float(n).is_integer() else f"{n:.1f}"


def _fmt_total(total: float) -> str:
    return _fmt_n(total)
