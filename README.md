# content-machine

End-to-end YouTube video pipeline: script + voice brief → TTS narration → cue-timed scenes → ComfyUI stills → MP4 + title / description / thumbnail.

## Setup

```bash
cd content-machine
python -m venv .venv
source .venv/bin/activate
pip install -e '.[tts]'
```

Requires:
- ComfyUI at `http://127.0.0.1:8188` with **`comfy-ui/Final.json`** (images)
- Qwen3-TTS VoiceDesign on disk (`tts.model_path` in `config/default.yaml`)
  - Optional sibling `Qwen3-TTS-12Hz-1.7B-Base` enables design→clone for more stable long narration
- Local GGUF LLM via **llama-cpp-python** (default: `/Volumes/NAS/Projects/models/gemma-4-12B-it-QAT-GGUF`)
  - On Apple Silicon: `CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python`
  - Optional: `llm.provider: lmstudio` in `config/default.yaml`
- Whisper (faster-whisper); CT2 model on NAS (`config/default.yaml` → `whisper.model_path`)
- `ffmpeg` on PATH (encodes TTS wav → `audio.mp3`)

### How to start ComfyUI

```bash
/Users/josetseph/Projects/ComfyUI/.venv/bin/python3 main.py --enable-manager --use-pytorch-cross-attention \
  --input-directory /Volumes/NAS/Projects/ComfyUI/input \
  --output-directory /Volumes/NAS/Projects/ComfyUI/output
```

---

## New project checklist

```bash
PROJECT=projects/my-video
mkdir -p "$PROJECT"
# Required inputs:
#   $PROJECT/script.txt         — narration text
#   $PROJECT/style_brief.txt    — short art direction (1–3 sentences)
#   $PROJECT/voice_brief.txt    — short voice direction (1–3 sentences)
# Optional: drop a recorded audio.* instead of running generate-voice
```

Preview script length before TTS / recording:

```bash
content-machine preview-duration "$PROJECT"
```

---

## Full pipeline (stage by stage)

Most stages skip if their output already exists. Pass `--force` to redo that stage.

Set `PROJECT=projects/sample` (or your folder) once, then run in order:

### 1. Style — `plan-style`

Expands `style_brief.txt` → `style.yaml` (style north star, negatives, character-planning guide, pinned seed).

```bash
content-machine plan-style "$PROJECT"
# redo: content-machine plan-style "$PROJECT" --force
```

Edit `style.yaml` by hand after this if you want to lock the look before characters/scenes.

### 2. Voice — `plan-voice` + `generate-voice`

Expands `voice_brief.txt` → `voice.yaml` (`instruct` for Qwen3-TTS VoiceDesign + pinned seed), then synthesizes `audio.mp3` from `script.txt` via **direct `qwen-tts`** (no ComfyUI).

`instruct` follows the [Qwen3 Voice Design recipe](https://voicecreator.pro/blog/voice-prompting-guide) (WHO + HOW + WHERE / seven dimensions). See [`voice_guide_prompt.md`](voice_guide_prompt.md).

```bash
content-machine plan-voice "$PROJECT"
# redo: content-machine plan-voice "$PROJECT" --force

content-machine generate-voice "$PROJECT"
# redo: content-machine generate-voice "$PROJECT" --force --seed 12345
```

Skips generation if any `audio.*` already exists unless `--force`. Recorded narration still works if you place `audio.m4a` / `.wav` / `.ogg` / `.mp3` yourself and skip `generate-voice`.

### 3. Align — `align`

Whisper-transcribes audio and maps the **script** onto word-level timestamps → `whisper_raw.json` + `aligned_timing.json`.

```bash
content-machine align "$PROJECT"
# redo: content-machine align "$PROJECT" --force
# no Whisper (explicit): content-machine align "$PROJECT" --proportional --force
```

Cue-based scene planning **requires** word timings. Re-run align after changing `script.txt` or audio.

### 4. Characters — `plan-characters`

LLM drafts `characters/*.yaml` (name + visual description only).

```bash
content-machine plan-characters "$PROJECT"
# redo: content-machine plan-characters "$PROJECT" --force
```

**Edit the YAMLs now** — appearance is locked into every later prompt via `[token]` expansion.

### 5. Scenes — `plan-scenes`

LLM picks ordered **display cues** (exact phrases from the script). Code resolves each cue against Whisper words → absolute `start`/`end`. Long holds (> `max_hold_sec`, default 7s) get an auto mid-cue. Writes `scene_manifest.json` with full Z-Image 6-part prompts.

```bash
content-machine plan-scenes "$PROJECT"
# cap stills: content-machine plan-scenes "$PROJECT" --max-scenes 10 --force
# redo:      content-machine plan-scenes "$PROJECT" --force
```

Inspect cues before spending GPU time:

```bash
content-machine list-scenes "$PROJECT"
content-machine show-prompt "$PROJECT" '#3'
```

### 6. Images — `generate-images`

One ComfyUI still per scene → `images/scene_000.png` … + `image_manifests/scene.json`.

```bash
content-machine generate-images "$PROJECT"
# resume after interrupt (skip existing PNGs): same command, no --force
# regenerate everything: content-machine generate-images "$PROJECT" --force
```

### 7. Assemble — `assemble`

Absolute-timeline holds (first still from t=0, last still through end of audio) + full audio mux → `output.mp4`.

```bash
content-machine assemble "$PROJECT"
```

No `--force` needed; always rebuilds clips from current manifests/images.

### 8. Publish pack — title / description / thumbnail

```bash
content-machine plan-title "$PROJECT"
content-machine plan-description "$PROJECT"   # needs title; chapters from scene cues
content-machine plan-thumbnail "$PROJECT"     # needs title
content-machine generate-thumbnail "$PROJECT"
```

Outputs:
| File | Contents |
|------|----------|
| `title.txt` / `title.json` | YouTube title |
| `description.txt` / `description.json` | Hook + body + CTA + **Chapters:** timestamps + hashtags |
| `thumbnail_plan.json` | Overlay (3–5 short words, ≤7 letters each) + hardened Z-Image prompt |
| `thumbnail.png` | 1280×720 still (`--seed` to retry) |

Thumbnail planning auto-injects letter-perfect typography (`H-E / S-L-E-P-T-!`) and Character A/B sheet expansion so spelling/cast locks apply on every future `plan-thumbnail`.

### One-shot

```bash
content-machine run "$PROJECT"
# content-machine run "$PROJECT" --force
```

Runs: style → voice → TTS → align → characters → scenes → images → assemble → title → description → thumbnail.

---

## Fixing one bad scene

Re-prompt (and optionally re-render) without redoing the whole project:

```bash
content-machine regenerate-scene-prompt "$PROJECT" scene_008 \
  --note "Tortoise had 6 limbs — four legs only, no arms" \
  --generate

# or re-prompt only, then:
content-machine regenerate-image "$PROJECT" scene_008
content-machine assemble "$PROJECT"
```

Selectors: `scene_008`, `#9`, or `9` (see `list-scenes`).

---

## When to re-run what

| You changed… | Re-run |
|--------------|--------|
| `style_brief.txt` / want new look | `plan-style --force` → usually `plan-characters --force` → `plan-scenes --force` → `generate-images --force` → `assemble` |
| `voice_brief.txt` / want new narrator | `plan-voice --force` → `generate-voice --force` → `align --force` → `plan-scenes --force` → images → assemble |
| `characters/*.yaml` only | `plan-scenes --force` (prompts pick up new sheets) → `generate-images --force` → `assemble` |
| `script.txt` | `generate-voice --force` → `align --force` → `plan-scenes --force` → images → assemble |
| Cue timing / scene count only | `plan-scenes --force` → images (or only missing) → `assemble` |
| One ugly still | `regenerate-scene-prompt … --note "…" --generate` → `assemble` |
| Title / description / thumb copy | `plan-title --force` / `plan-description --force` / `plan-thumbnail --force` |
| Thumbnail image only | `generate-thumbnail --force` |

Stages that already have outputs are skipped unless you pass `--force` (assemble always rebuilds).

---

## Project layout

```
projects/my-video/
  script.txt
  voice_brief.txt
  voice.yaml                # instruct + language + seed (plan-voice)
  audio.mp3                 # TTS (generate-voice) or your recording
  style_brief.txt
  style.yaml
  characters/*.yaml
  whisper_raw.json
  aligned_timing.json       # sentences + words (cue clock)
  scene_manifest.json       # cues, windows, Z-Image prompts
  images/scene_XXX.png
  image_manifests/scene.json
  clips/scene/              # intermediate ffmpeg holds
  output.mp4
  title.txt / title.json
  description.txt / description.json
  thumbnail_plan.json
  thumbnail.png
  logs/
    pipeline.jsonl
    pipeline.log
    sessions/
```

---

## How timing works

1. **Align** maps every script word to a Whisper timestamp.
2. **plan-scenes** asks the LLM for cut-in phrases (`cue_text`), not sentence groups.
3. Cues resolve to wall-clock times; each still holds until the next cue (last still to end of audio).
4. **Assemble** builds that absolute timeline and muxes the **full** audio file (no compacted concat / `-shortest` truncation).

Config (`config/default.yaml`):

```yaml
scene_planner:
  max_scenes_per_minute: 12
  max_hold_sec: 7.0
```

---

## Characters & prompts

- Each character: `name` + visual `description` in YAML.
- Scene Subject uses `[hare]`-style tokens → expanded to `Name (description)`.
- Character A/B labeled blocks keep appearance+pose grouped (reduces trait bleed).
- All stills use **`comfy-ui/Final.json`** (model/LoRA/sampler live in the graph). Code injects positive, negative, seed, filename (and optional width/height from `style.yaml` → `generation`).
- Narration TTS uses **direct `qwen-tts`** (`tts.model_path`). VoiceDesign for synthesis; if Base weights are present, design→clone keeps the narrator consistent across chunks.

---

## Logs

Every CLI stage appends to `logs/`:

- **`pipeline.jsonl`** — structured events
- **`pipeline.log`** — human-readable (full LLM payloads, image prompts)
- **`sessions/<timestamp>-<stage>.log`** — per invocation

---

## Failure policy

No silent fallbacks: Whisper/LLM/ComfyUI/missing images fail loudly. Fix the cause and re-run the affected stage with `--force` when needed. Use `--proportional` on align only as an explicit alternate to Whisper.

---

## Benchmark (short smoke)

```bash
content-machine init-sample-benchmark
content-machine benchmark projects/sample-benchmark/ --scenes 3 --images-only --force
content-machine benchmark projects/sample-benchmark/ --scenes 3 --assemble-only
```
