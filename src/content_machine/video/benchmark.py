from __future__ import annotations

import json
from pathlib import Path

from content_machine.models import BenchmarkEntry, BenchmarkResults


def load_benchmark(project_dir: Path) -> BenchmarkResults:
    path = project_dir / "benchmark_results.json"
    if path.exists():
        return BenchmarkResults.model_validate_json(path.read_text())
    return BenchmarkResults()


def save_benchmark(project_dir: Path, results: BenchmarkResults) -> Path:
    path = project_dir / "benchmark_results.json"
    path.write_text(results.model_dump_json(indent=2))
    return path


def log_run(
    project_dir: Path,
    motion_mode: str,
    output_file: str,
    entries: list[BenchmarkEntry],
) -> None:
    results = load_benchmark(project_dir)
    results.entries.extend(entries)
    results.runs.append(
        {
            "motion_mode": motion_mode,
            "output_file": output_file,
            "entry_count": len(entries),
        }
    )
    save_benchmark(project_dir, results)


def summarize(project_dir: Path) -> str:
    results = load_benchmark(project_dir)
    if not results.runs:
        return "No benchmark runs logged."
    lines = ["Benchmark summary:"]
    for run in results.runs:
        lines.append(f"- {run['motion_mode']} -> {run['output_file']}")
    image_times = [e.image_sec for e in results.entries if e.image_sec]
    if image_times:
        avg = sum(image_times) / len(image_times)
        lines.append(f"Average image generation: {avg:.1f}s")
    return "\n".join(lines)
