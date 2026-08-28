"""Shared machinery for phase-split ComfyUI batches.

Several stages here run the same trick: take a workflow, split it so each heavy
model loads ONCE per phase rather than once per item, clone the per-item nodes
into numbered branches, and harvest what each phase produced. Stills do it
(``comfy_client``), music does it (``music_client``), LTX clips do it
(``video_client``), and MiniMax clips do it (``ref_video_client``).

The graphs differ — different node ids, different phase counts, different
models — but the plumbing does not, and it is the plumbing that has the sharp
edges:

* **ComfyUI never overwrites.** It appends its own ``_00001_`` counter, so a
  failed item from an earlier run leaves a file with the same stem sitting in
  scratch. Resolving "newest" alone will happily decode a stale latent into the
  wrong clip. :class:`PhaseArtifacts` snapshots every stem at phase start and
  only counts a strictly newer file.

* **Resume is per artifact, not per run.** Each harvested file is stamped with
  the signature it was made from, so a re-run re-derives only what actually
  changed. On a measured 44-second LTX video the sample phase was 7h11m of a 9h
  total; reading "what still needs doing" off the finished mp4s alone meant a
  decode failure threw all of it away.

``music_client`` still carries its own copy of ``_branch``. It predates this
module and its tests pin the local version, so it was left alone rather than
migrated as a side effect of unrelated work.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from content_machine.progress import current_reporter


def meta_path(path: Path) -> Path:
    """Sidecar holding the signature ``path`` was produced from."""
    return path.with_suffix(path.suffix + ".meta")


def stored_is_current(path: Path, signature: str) -> bool:
    """True when ``path`` exists and was made from exactly this signature."""
    meta = meta_path(path)
    try:
        if not path.is_file() or path.stat().st_size == 0 or not meta.is_file():
            return False
        return meta.read_text().strip() == signature
    except OSError:
        return False


def store_artifact(src: Path, dest: Path, signature: str) -> Path:
    """Copy a Comfy scratch artifact into the project and stamp it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    meta_path(dest).write_text(signature)
    return dest


def newest_artifact(directory: Path, stem: str) -> Path | None:
    """Newest ComfyUI artifact for ``stem`` (it appends its own _00001_ counter)."""
    if not directory.is_dir():
        return None
    files = sorted(directory.glob(f"{stem}_*"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def clone_branch(wf: dict[str, Any], ids: set[str], i: int) -> dict[str, Any]:
    """Clone the per-item nodes with an index suffix, rewiring internal links.

    Links pointing outside ``ids`` are left alone — that is what keeps the
    loaders shared, and sharing the loaders is the entire point of the split.
    """
    out: dict[str, Any] = {}
    for nid, node in wf.items():
        if nid not in ids:
            continue
        clone = json.loads(json.dumps(node))
        for field, value in clone["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and value[0] in ids:
                clone["inputs"][field] = [f"{value[0]}_{i}", value[1]]
        out[f"{nid}_{i}"] = clone
    return out


def shared_nodes(wf: dict[str, Any], ids: set[str], phase: str) -> dict[str, Any]:
    """The nodes loaded once for the whole phase, with a clear error if absent."""
    missing = sorted(ids - set(wf))
    if missing:
        raise RuntimeError(
            f"Phase {phase} workflow is missing shared node(s) {missing}. "
            "The phase workflows in comfy-ui/ use fixed node ids."
        )
    return {nid: json.loads(json.dumps(wf[nid])) for nid in ids}


def phase_timeout(count: int, minutes_per_item: float) -> float:
    """Wall-clock budget for a phase, in seconds.

    Deliberately loose: a timeout here throws away hours of finished sampling,
    and every item's artifact is already on disk when the phase ends anyway. So
    the cost of waiting too long is far below the cost of cutting too early.
    """
    return max(3600.0, count * minutes_per_item * 60.0 * 1.5 + 1800.0)


class PhaseArtifacts:
    """Watch one phase's outputs in Comfy scratch, ignoring older runs' files.

    ComfyUI never overwrites: it appends a counter, so a failed item from a
    previous run leaves a file behind with the same stem. Resolving by "newest"
    alone would happily decode a stale latent into the wrong clip, so every stem
    is snapshotted at phase start and only a strictly newer file counts.
    """

    def __init__(
        self,
        directory: Path,
        stems: list[str],
        *,
        progress_stems: list[str] | None = None,
    ) -> None:
        self.directory = directory
        self.stems = stems
        # What the progress bar counts, when one artifact stands for an item
        # (a sample branch writes a video and an audio latent together).
        self.progress_stems = progress_stems or stems
        self._baseline: dict[str, int] = {}
        self._seen: set[str] = set()
        stale = 0
        for stem in stems:
            found = newest_artifact(directory, stem)
            if found is None:
                continue
            try:
                self._baseline[stem] = found.stat().st_mtime_ns
            except OSError:
                continue
            stale += 1
        if stale:
            current_reporter().log(
                f"    (ignoring {stale}/{len(stems)} pre-existing scratch "
                "artifact(s) from earlier runs)"
            )

    def find(self, stem: str) -> Path | None:
        found = newest_artifact(self.directory, stem)
        if found is None:
            return None
        baseline = self._baseline.get(stem)
        try:
            if baseline is not None and found.stat().st_mtime_ns <= baseline:
                return None
        except OSError:
            return None
        return found

    def require(self, stem: str, what: str) -> Path:
        found = self.find(stem)
        if found is None:
            raise FileNotFoundError(
                f"No {what} for {stem!r} in {self.directory} "
                "(nothing newer than this run's start)."
            )
        return found

    def ready(self) -> tuple[int, int, str | None]:
        latest: str | None = None
        for stem in self.progress_stems:
            if stem in self._seen:
                continue
            if self.find(stem) is not None:
                self._seen.add(stem)
                latest = stem
        return len(self._seen), len(self.progress_stems), latest
