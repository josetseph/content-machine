"""ACE-Step 1.5 music generation via ComfyUI, batched across cues.

Three phases (encode / sample / decode) mirroring the image backends, for the same
reason: a batch pays each model load ONCE instead of per cue. Loading is ~60% of a
single-cue run, so this is worth 40%+ on any batch larger than one.

Between encode and sample the conditioning is repaired and inspected:

  * ComfyUI's ACE LM sampler emits 2-4 out-of-range audio codes per 600 on every
    seed. A negative embedding index silently wraps on CUDA but raises on MPS, so
    they are rewritten to 35847 — the model's own pad constant.
  * The 35847 ratio is a free sparsity preview. A high ratio means the planner
    scheduled silence and the cue will arrive short and full of holes, so it is
    worth re-rolling before paying for diffusion.

Details and measurements: docs/acestep-prompting.md.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from content_machine import paths
from content_machine.comfy_client import (
    ComfyClient,
    clamp_comfy_seed,
    project_slug,
)
from content_machine.config import load_config, resolve_path
from content_machine.models import MusicCue, MusicPlan
from content_machine.progress import current_reporter

# The model's own pad / "nothing happening" code (comfy/ldm/ace/ace_step15.py).
PAD_CODE = 35847
_CODE_VOCAB = 64000

# Per-cue nodes cloned per branch; the loaders stay shared.
_ENCODE_BRANCH = {"20", "211"}
_SAMPLE_BRANCH = {"209", "182", "167", "17", "205"}
_DECODE_BRANCH = {"216", "11", "151"}


def music_dir(project_dir: Path) -> Path:
    return paths.music_dir(project_dir)


def cue_audio_path(project_dir: Path, index: int) -> Path:
    return music_dir(project_dir) / f"cue_{index:03d}.flac"


def _cfg() -> dict[str, Any]:
    return load_config().get("music") or {}


def music_enabled() -> bool:
    return bool(_cfg().get("enabled", True))


def _workflow(name: str) -> dict[str, Any]:
    cfg = _cfg()
    raw = cfg.get(f"{name}_workflow") or f"comfy-ui/ace_{name}.json"
    path = resolve_path(str(raw))
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing ACE {name} workflow: {path}")
    return json.loads(Path(path).read_text())


def _branch(wf: dict[str, Any], ids: set[str], i: int) -> dict[str, Any]:
    """Clone the per-cue nodes with an index suffix, rewiring internal links."""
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


def inspect_codes(codes: list[int]) -> tuple[int, float]:
    """(out-of-range count, pad ratio) for one cue's LM plan."""
    if not codes:
        return 0, 1.0
    bad = sum(1 for c in codes if c < 0 or c >= _CODE_VOCAB)
    pads = sum(1 for c in codes if c == PAD_CODE)
    return bad, pads / len(codes)


def repair_conditioning(path: Path) -> tuple[Path, int, float]:
    """Rewrite out-of-vocab codes to PAD_CODE. Returns (path, repaired, pad_ratio).

    Writes a sibling ``*_fixed.conditioning`` so the original stays inspectable.
    """
    import torch

    data = torch.load(path, map_location="cpu", weights_only=False)
    cond = data["conditioning"] if isinstance(data, dict) and "conditioning" in data else data
    meta = cond[0][1]
    raw = meta.get("audio_codes") or []
    codes = raw[0] if raw and isinstance(raw[0], list) else list(raw)

    bad, ratio = inspect_codes(codes)
    if bad:
        meta["audio_codes"] = [[c if 0 <= c < _CODE_VOCAB else PAD_CODE for c in codes]]
    out = path.with_name(path.stem + "_fixed.conditioning")
    torch.save({"conditioning": cond, "format_version": 1}, out)
    return out, bad, ratio


def _find(client: ComfyClient, slug: str, stem: str, ext: str, *, fetch: bool) -> Path | None:
    """One music artifact, wherever ComfyUI actually wrote it.

    This used to glob ``client.output_dir`` directly, which is correct exactly
    while ComfyUI shares a disk with us. Pointed at a rented pod it is silently
    wrong in the worst way: the render succeeds, the files land on the pod, and
    the phase reports that nothing was produced.
    """
    return client.find_scratch(slug, stem, "music", ext, fetch=fetch)


def _hand_back(client: ComfyClient, local: Path, slug: str) -> Path:
    """Return a path the *sampler* can open, which is not always this disk.

    The conditioning is the one music artifact that has to make the round trip.
    Repairing it is a torch load and a rewrite of out-of-range codes, so it runs
    here; the sampler that reads the result runs wherever ComfyUI does. Latents
    and audio need no such trip — latents are consumed pod-side and audio only
    ever comes home.
    """
    from content_machine.remote import active_pod

    pod = active_pod()
    if pod is None:
        return local
    from content_machine.remote import comfy_root, push

    rel = f"cm/{slug}/music/{local.name}"
    push(pod, local, rel)
    return Path(f"{comfy_root()}/input/{rel}")


def generate_music(
    project_dir: Path,
    plan: MusicPlan | None = None,
    force: bool = False,
) -> list[Path]:
    """Render every cue in ``plan`` to ``{project}/music/cue_NNN.flac``."""
    from content_machine.music_planner import load_music_plan

    project_dir = Path(project_dir)
    plan = plan or load_music_plan(project_dir)
    cues = plan.all_cues()
    if not cues:
        raise RuntimeError("Music plan has no cues.")

    dest_dir = music_dir(project_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        c for c in cues
        if force or not cue_audio_path(project_dir, c.index).exists()
    ]
    reporter = current_reporter()
    if not pending:
        reporter.log(f"  All {len(cues)} cues already rendered — skipping.")
        return [cue_audio_path(project_dir, c.index) for c in cues]

    client = ComfyClient()
    if not client.health_check():
        raise RuntimeError("ComfyUI is not reachable. Start ComfyUI before generate-music.")

    slug = project_slug(project_dir)
    total_audio = sum(c.duration for c in pending)
    reporter.log(
        f"  {len(pending)} cues, {total_audio / 60:.1f} min of audio "
        f"@ {plan.bpm} bpm {plan.keyscale}"
    )

    conds = _phase_encode(client, plan, pending, slug)
    lats = _phase_sample(client, plan, pending, slug, conds)
    _phase_decode(client, pending, slug, lats, project_dir)

    return [cue_audio_path(project_dir, c.index) for c in cues]


def _encode_round(
    client: ComfyClient,
    plan: MusicPlan,
    cues: list[MusicCue],
    slug: str,
    *,
    seed_offset: int = 0,
) -> None:
    """Run the LM over these cues once, at this seed."""
    wf = _workflow("encode")
    batch = {"149": wf["149"]}
    for i, cue in enumerate(cues):
        b = _branch(wf, _ENCODE_BRANCH, i)
        b[f"20_{i}"]["inputs"].update(
            tags=cue.caption,
            lyrics=cue.lyrics or "[Instrumental]",
            seed=clamp_comfy_seed(cue.seed + seed_offset),
            bpm=int(plan.bpm),
            duration=float(round(cue.duration, 2)),
            keyscale=plan.keyscale,
        )
        b[f"211_{i}"]["inputs"]["filename_prefix"] = f"cm/{slug}/music/cond_{cue.index:03d}"
        batch.update(b)

    label = "music-encode" if not seed_offset else f"music-encode-reroll{seed_offset}"
    client._execute_prompt(batch, label=label, timeout=_timeout(cues, per_second=4.0))


def _measure(client: ComfyClient, cue: MusicCue, slug: str) -> tuple[Path, int, float]:
    src = _find(client, slug, f"cond_{cue.index:03d}", "conditioning", fetch=True)
    if src is None:
        raise FileNotFoundError(
            f"No conditioning for cue {cue.index} in "
            f"{client.scratch_dir(slug, 'music')}"
        )
    return repair_conditioning(src)


def _phase_encode(
    client: ComfyClient,
    plan: MusicPlan,
    cues: list[MusicCue],
    slug: str,
) -> list[Path]:
    """Encode every cue, re-rolling the ones that come back mostly silence.

    The pad ratio is a free sparsity preview: a high one means the planner
    scheduled silence and the cue will arrive short and full of holes. That is
    why the check sits between encode and diffusion — encoding is the cheap
    phase, so a bad roll can be thrown away before anything expensive runs.

    It used to only print a warning. One run's 12 second outro came back at 58%
    pad, rendered as 0.4 MB of near-silence, and the end card played out over
    nothing while the video kept going.
    """
    reporter = current_reporter()
    pad_max = float(_cfg().get("pad_ratio_max", 0.15))
    rerolls = int(_cfg().get("pad_rerolls", 2))

    with reporter.task("music: encode (LM)", total=len(cues)):
        _encode_round(client, plan, cues, slug)

    best: dict[int, tuple[Path, float]] = {}
    for cue in cues:
        fixed, repaired, ratio = _measure(client, cue, slug)
        best[cue.index] = (fixed, ratio)
        reporter.log(
            f"    cue {cue.index}: repaired {repaired} codes, pad {ratio * 100:.0f}%"
        )

    for attempt in range(1, rerolls + 1):
        sparse = [c for c in cues if best[c.index][1] > pad_max]
        if not sparse:
            break
        names = ", ".join(
            f"{c.index} ({best[c.index][1] * 100:.0f}% pad)" for c in sparse
        )
        reporter.log(
            f"  cue(s) {names} came back sparse — re-rolling the seed "
            f"({attempt}/{rerolls}). Encoding is the cheap phase; a gappy cue "
            "is not worth diffusing."
        )
        with reporter.task(f"music: re-encode (LM) {attempt}", total=len(sparse)):
            _encode_round(client, plan, sparse, slug, seed_offset=attempt * 7919)
        for cue in sparse:
            fixed, repaired, ratio = _measure(client, cue, slug)
            previous = best[cue.index][1]
            if ratio < previous:
                best[cue.index] = (fixed, ratio)
            reporter.log(
                f"    cue {cue.index}: pad {ratio * 100:.0f}% "
                f"(was {previous * 100:.0f}%) — keeping "
                f"{min(ratio, previous) * 100:.0f}%"
            )

    resolved: list[Path] = []
    for cue in cues:
        fixed, ratio = best[cue.index]
        if ratio > pad_max:
            reporter.log(
                f"  ⚠ cue {cue.index} is still {ratio * 100:.0f}% silence after "
                f"{rerolls} re-roll(s) — it will be short and gappy. The caption "
                "is probably asking for sparseness: check music.json."
            )
        resolved.append(_hand_back(client, fixed, slug))
    return resolved


def _phase_sample(
    client: ComfyClient,
    plan: MusicPlan,
    cues: list[MusicCue],
    slug: str,
    conds: list[Path],
) -> list[Path]:
    wf = _workflow("sample")
    batch = {"157": wf["157"], "2": wf["2"]}
    for i, cue in enumerate(cues):
        b = _branch(wf, _SAMPLE_BRANCH, i)
        b[f"209_{i}"]["inputs"]["path"] = str(conds[i])
        b[f"167_{i}"]["inputs"]["seconds"] = float(round(cue.duration, 2))
        b[f"17_{i}"]["inputs"]["seed"] = clamp_comfy_seed(cue.seed)
        b[f"17_{i}"]["inputs"]["model"] = ["2", 0]
        b[f"205_{i}"]["inputs"]["filename_prefix"] = f"cm/{slug}/music/lat_{cue.index:03d}"
        batch.update(b)

    reporter = current_reporter()
    with reporter.task("music: sample (DiT)", total=len(cues)):
        client._execute_prompt(
            batch, label="music-sample", timeout=_timeout(cues, per_second=1.0)
        )

    lat_dir = client.scratch_dir(slug, "music")
    lats: list[Path] = []
    for cue in cues:
        src = _find(client, slug, f"lat_{cue.index:03d}", "latent", fetch=False)
        if src is None:
            raise FileNotFoundError(f"No latent for cue {cue.index} in {lat_dir}")
        lats.append(src)
    return lats


def _phase_decode(
    client: ComfyClient,
    cues: list[MusicCue],
    slug: str,
    lats: list[Path],
    project_dir: Path,
) -> None:
    wf = _workflow("decode")
    batch = {"127": wf["127"]}
    for i, cue in enumerate(cues):
        b = _branch(wf, _DECODE_BRANCH, i)
        b[f"216_{i}"]["inputs"]["path"] = str(lats[i])
        b[f"11_{i}"]["inputs"]["vae"] = ["127", 0]
        b[f"151_{i}"]["inputs"]["filename_prefix"] = f"cm/{slug}/music/cue_{cue.index:03d}"
        batch.update(b)

    reporter = current_reporter()
    with reporter.task("music: decode (VAE)", total=len(cues)):
        client._execute_prompt(
            batch, label="music-decode", timeout=_timeout(cues, per_second=0.5)
        )

    audio_dir = client.scratch_dir(slug, "music")
    for cue in cues:
        src = _find(client, slug, f"cue_{cue.index:03d}", "flac", fetch=True)
        if src is None:
            raise FileNotFoundError(f"No audio for cue {cue.index} in {audio_dir}")
        dest = cue_audio_path(project_dir, cue.index)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        reporter.log(f"    cue {cue.index} → {dest.name} ({dest.stat().st_size / 2**20:.1f} MB)")


def _timeout(cues: list[MusicCue], *, per_second: float) -> float:
    """Generous wall-clock budget: cost scales with total audio, not cue count."""
    seconds = sum(c.duration for c in cues)
    return max(1800.0, seconds * per_second * 4.0 + 900.0)
