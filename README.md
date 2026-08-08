# content-machine

End-to-end YouTube video pipeline: script + voice brief → TTS narration → cue-timed scenes → ComfyUI stills → MP4 + title / description / thumbnail.

## Setup

```bash
cd content-machine
python -m venv .venv
source .venv/bin/activate
pip install -e '.[tts]'
# optional: pip install -e '.[youtube]'   # for content-machine upload
```

Requires:

- ComfyUI at `http://127.0.0.1:8188` with three-phase workflows per stills backend (`*_clip.json`, `*_diffusion.json`, `*_vae.json`)
- Install [ComfyUI-ModelPhaseSync](https://github.com/josetseph/ComfyUI-ModelPhaseSync) for `SaveConditioning` / `LoadConditioning` / `LoadLatentUpload`
- Qwen3-TTS VoiceDesign on disk (`tts.model_path` in `config/default.yaml`)
  - Optional sibling `Qwen3-TTS-12Hz-1.7B-Base` enables design→clone for more stable long narration
- Local GGUF LLM via **llama-cpp-python** (default: shared LiveOS `gemma-4-12B-it-Q4_K_M.gguf`)
  - On Apple Silicon: `CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python`
  - Optional: `llm.provider: lmstudio` in `config/default.yaml`
- Whisper (faster-whisper); CT2 model on NAS (`config/default.yaml` → `whisper.model_path`)
- `ffmpeg` on PATH (encodes TTS wav → `audio.mp3`)



### Start ComfyUI

```bash
cd /Users/josetseph/Projects/ComfyUI/
.venv/bin/python3 main.py --enable-manager --use-pytorch-cross-attention --input-directory /Volumes/NAS/Projects/ComfyUI/input --output-directory /Volumes/NAS/Projects/ComfyUI/output --cache-none
```



### Switch stills backend (Z-Image ↔ Krea 2)

One setting in `config/default.yaml`:

```yaml
comfyui:
  # Switch once here: zimage | krea2
  image_backend: krea2   # or: zimage
```


| Backend  | Workflow               | Prompts                          |
| -------- | ---------------------- | -------------------------------- |
| Backend  | CLIP                         | Diffusion                         | VAE                         |
| -------- | ---------------------------- | --------------------------------- | --------------------------- |
| `zimage` | `comfy-ui/zimage_clip.json`  | `comfy-ui/zimage_diffusion.json`  | `comfy-ui/zimage_vae.json`  |
| `krea2`  | `comfy-ui/krea2_clip.json`   | `comfy-ui/krea2_diffusion.json` (GGUF Q5_K_M) | `comfy-ui/krea2_vae.json`   |


Both use the same planning path — only the ComfyUI model/workflow changes. After switching:

```bash
content-machine generate-images "$PROJECT" --force
```

(`plan-scenes --force` only if you also want fresh prompts.) Both backends write PNGs to the same `images/` folder.

---



## New project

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



## Full pipeline

Most stages skip if their output already exists. Pass `--force` on a batch (or an individual stage) to redo. Individual stage commands still exist for targeted fixes.

Set `PROJECT=projects/sample` (or your folder) once, then run in order:

```bash
content-machine initialize-project "$PROJECT"   # LLM once: plan-style + plan-voice
content-machine generate-voice "$PROJECT"       # Qwen3-TTS (separate model)
content-machine align "$PROJECT"                # Whisper (separate model)
content-machine prepare-project "$PROJECT"      # LLM once: characters + scenes + title + description + thumbnail plan
# Optional: edit characters/*.yaml / style.yaml, then:
#   content-machine prepare-project "$PROJECT" --force   # or plan-scenes --force alone
content-machine generate-all-images "$PROJECT"  # ComfyUI: scene stills, then thumbnail
content-machine assemble "$PROJECT"             # always rebuilds output.mp4
# Review title.txt / description.txt / thumbnail.png / output.mp4, then:
content-machine upload "$PROJECT"               # YouTube PUBLIC
content-machine cleanup-project "$PROJECT"      # clear artifacts when done
```

Optional: pull narration from a Wattpad **chapter** link before `generate-voice`:

```bash
content-machine fetch-wattpad "$PROJECT" 'https://www.wattpad.com/632967598-…'
# or stash for later: --out next_script.txt
```


| Batch                 | Stages (same skip/`--force` rules as individuals)                                    |
| --------------------- | ------------------------------------------------------------------------------------ |
| `initialize-project`  | `plan-style`, `plan-voice`                                                           |
| *(separate)*          | `generate-voice` (auto `plan-dialogue` + multi-voice TTS), then `align`             |
| `prepare-project`     | `plan-characters`, `plan-scenes`, `plan-title`, `plan-description`, `plan-thumbnail` |
| `generate-all-images` | scene stills + thumbnail (CLIP → diffusion → VAE; resume via disk artifacts)         |
| `assemble`            | rebuild video from current manifests/images                                          |
| `upload`              | public YouTube upload (video + title/description/thumbnail)                          |
| `cleanup-project`     | remove generated files; keep script / style / voice / voices                         |


Batched LLM commands keep the model loaded for the whole group and unload once at the end. Re-running a batch after a crash skips finished outputs unless you pass `--force`.

### One-shot

```bash
content-machine run "$PROJECT"
# content-machine run "$PROJECT" --force
```

Same order as the batched flow above (LLM stages grouped to avoid reload overhead).

---



## Stage reference

Use these to redo one stage, inspect prompts, or intervene mid-project. Order matches the full pipeline.

### Script source — `fetch-wattpad`

Download a Wattpad **chapter/part** URL into the project as narration text (multi-page chapters are concatenated automatically):

```bash
content-machine fetch-wattpad "$PROJECT" 'https://www.wattpad.com/632967598-the-african-folktale-collection-of-tales-completed'
# write next_script.txt instead of overwriting script.txt:
content-machine fetch-wattpad "$PROJECT" 'https://www.wattpad.com/…' --out next_script.txt
```

Use a chapter link (the numeric id in the path), not only the story hub TOC. Wattpad retellings may be copyrighted — fine for local drafts; rewrite for public upload if needed.

### Style — `plan-style`

Expands `style_brief.txt` → `style.yaml` (style north star, negatives, character-planning guide, pinned seed).

```bash
content-machine plan-style "$PROJECT"
# redo: content-machine plan-style "$PROJECT" --force
```

Edit `style.yaml` by hand after this if you want to lock the look before characters/scenes.

### Voice — `plan-voice` + `plan-dialogue` + `generate-voice`

Three ways to get voices. **Preferred when you have a sample library:** gendered pool casting (A). Otherwise clone a per-project sample (B) or VoiceDesign from a brief (C).

**A. Shared gendered sample pool (recommended)**

Drop ElevenLabs (or other) clips under the repo:

```
voice samples/
  script.txt          # exact words spoken in EVERY clip
  male/*.mp3
  female/*.mp3
```

On `generate-voice`, the pipeline:

1. Plans dialogue turns (Narrator + quoted speakers)
2. LLM-assigns each speaker `male`/`female`
3. Picks a **random unused** clip from that gender folder (no reuse in the same project)
4. Writes `voices/cast.yaml` and materializes `voices/.../voice_ref.*` + `voice_ref.txt`
5. Clones narration from those refs

```bash
content-machine generate-voice "$PROJECT"
# redo audio only (keeps cast): content-machine generate-voice "$PROJECT" --force
# re-roll voices: delete voices/cast.yaml and voices/**/voice_ref.* then generate-voice --force
```

Config: `tts.voice_samples_dir` (default `voice samples`). If the pool is missing/empty, falls through to B/C below.

**B. Clone a voice you like (per-project sample)**

1. Put a clear 5–15s recording at `voices/voice_ref.<audio>`  
   (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, … — non-wav is converted via ffmpeg)
2. Put the **exact words spoken in that clip** in `voices/voice_ref.txt`
3. Run `generate-voice` (needs Base weights + `tts.use_clone: true`)

```bash
mkdir -p "$PROJECT/voices"
# voices/voice_ref.mp3  +  voices/voice_ref.txt   (or .wav / .m4a / …)
content-machine generate-voice "$PROJECT"
# redo narration only (keeps your sample): content-machine generate-voice "$PROJECT" --force
```

If the `.txt` is missing, cloning falls back to **x-vector-only** (timbre only — usually worse). `--force` regenerates `audio.mp3` and never deletes `voices/voice_ref.*`.

**C. Design a voice from a brief**

Expands `voice_brief.txt` → `voice.yaml` (`instruct` for Qwen3-TTS VoiceDesign + pinned seed), then synthesizes via VoiceDesign→clone (writes `voices/voice_ref.wav` + matching `.txt` on first run).

`instruct` follows the [Qwen3 Voice Design recipe](https://voicecreator.pro/blog/voice-prompting-guide) (WHO + HOW + WHERE / seven dimensions).

```bash
content-machine plan-voice "$PROJECT"
# redo: content-machine plan-voice "$PROJECT" --force

content-machine generate-voice "$PROJECT"
# redo: content-machine generate-voice "$PROJECT" --force --seed 12345
```

**D. Multi-voice (Narrator + quoted dialogue)**

`generate-voice` auto-runs `plan-dialogue` when `dialogue_script.json` is missing. That file segments the script into ordered turns: Narrator for prose/attributions, named speakers only for clear quoted dialogue. Turn texts are exact script slices so Whisper align still uses `script.txt`.

With the shared pool (A), every speaker gets a unique gendered sample automatically. Without a pool:

1. Optional: drop a sample at `voices/<slug>/voice_ref.<audio>` (+ `voice_ref.txt`) — e.g. `voices/ananse/voice_ref.wav`
2. Otherwise the pipeline LLM-designs `voices/<slug>/voice.yaml` and VoiceDesign→clones a ref into that folder on first use

```bash
content-machine plan-dialogue "$PROJECT"          # optional explicit replan
content-machine plan-dialogue "$PROJECT" --force
content-machine generate-voice "$PROJECT" --force
```

Skips generation if any `audio.*` already exists unless `--force`. Recorded narration still works if you place `audio.m4a` / `.wav` / `.ogg` / `.mp3` yourself and skip `generate-voice`.

### Align — `align`

Whisper-transcribes audio and maps the **script** onto word-level timestamps → `whisper_raw.json` + `aligned_timing.json`.

```bash
content-machine align "$PROJECT"
# redo: content-machine align "$PROJECT" --force
# no Whisper (explicit): content-machine align "$PROJECT" --proportional --force
```

Cue-based scene planning **requires** word timings. Re-run align after changing `script.txt` or audio.

### Characters — `plan-characters`

LLM drafts detailed lockable `characters/*.yaml` sheets (silhouette, face anchors, pinned marking, signature wardrobe). Scene manifests keep `[character_token]` placeholders; sheets are read from YAML and expanded at `generate-images` time.

```bash
content-machine plan-characters "$PROJECT"
# redo: content-machine plan-characters "$PROJECT" --force
```



### Scenes — `plan-scenes`

LLM picks ordered **display cues** (exact phrases from the script). Code resolves each cue against Whisper words → absolute `start`/`end`. Long holds (> `max_hold_sec`, default 7s) get an auto mid-cue.

Image prompts are labeled 6-part stills (same shape for `zimage` and `krea2`). See [Switch stills backend](#switch-stills-backend-z-image--krea-2).

```bash
content-machine plan-scenes "$PROJECT"
# cap stills: content-machine plan-scenes "$PROJECT" --max-scenes 10 --force
```

Inspect cues before spending GPU time:

```bash
content-machine list-scenes "$PROJECT"
content-machine show-prompt "$PROJECT" '#3'
```



### Publish pack — title / description / thumbnail plan

```bash
content-machine plan-title "$PROJECT"
content-machine plan-description "$PROJECT"   # needs title; LLM chapter beats snapped to scene times
content-machine plan-thumbnail "$PROJECT"     # needs title
```


| File                                   | Contents                                                                         |
| -------------------------------------- | -------------------------------------------------------------------------------- |
| `title.txt` / `title.json`             | YouTube title                                                                    |
| `description.txt` / `description.json` | Hook + body + CTA + **Chapters:** (LLM story beats, times from scenes) + hashtags |
| `thumbnail_plan.json`                  | Overlay (2–5 short words tied to THIS script’s stakes) + hardened Z-Image prompt |


Thumbnail planning auto-injects letter-perfect typography (exact overlay words) and Character A/B sheet expansion so spelling/cast locks apply on every future `plan-thumbnail`.

### Images — `generate-images` / `generate-thumbnail`

Scene stills (+ thumbnail for `generate-all-images` / `run`) run as **three ComfyUI prompts** covering every pending still:

1. **CLIP** — encode → harvest into `{project}/comfy/conditionings/{name}.conditioning`
2. **Diffusion** — load project conditioning → sample → harvest into `{project}/comfy/latents/{name}.latent`
3. **VAE** — load project latent → PNG → copy into `{project}/images/` (or `thumbnail.png`)

Comfy scratch is also namespaced under `output/cm/{project-slug}/…` so concurrent projects do not collide. Resume checks the **project** files (not the shared Comfy output): PNG done → skip; latent present → skip CLIP+diffusion; conditioning present → skip CLIP. Turbo backends use `ConditioningZeroOut` instead of CLIP negatives.

```bash
content-machine generate-images "$PROJECT"
# redo: content-machine generate-images "$PROJECT" --force
content-machine generate-thumbnail "$PROJECT"
# or both: content-machine generate-all-images "$PROJECT"
```

`thumbnail.png` is 1280×720 (`--seed` to retry).

### Assemble — `assemble`

Absolute-timeline holds (first still from t=0, last still through end of audio) + full audio mux → `output.mp4`.

```bash
content-machine assemble "$PROJECT"
```

No `--force` needed; always rebuilds clips from current manifests/images.

### Upload — `upload` (manual)

Uploads `output.mp4` + `title.txt` + `description.txt` + `thumbnail.png` to YouTube as **public**. Not wired into `run` — review the project first, then:

```bash
pip install -e '.[youtube]'   # once
content-machine upload "$PROJECT"
```

Upload leaves project files in place. When you are done reviewing / iterating:

```bash
content-machine cleanup-project "$PROJECT"
```

That removes generated artifacts and keeps `script.txt`, `style.yaml`, `style_brief.txt`, `voice.yaml`, `voice_brief.txt`, and `voices/`.

**Setup (once):**

1. Google Cloud → enable **YouTube Data API v3** → OAuth consent screen → create **Desktop** OAuth client
2. Save the downloaded JSON as `secrets/client_secret.json` (already gitignored)
3. First `upload` opens a browser; sign in with the channel account → writes `secrets/youtube_token.json`

**Re-auth / expired token** (`invalid_grant: Token has been expired or revoked`):

```bash
content-machine upload "$PROJECT" --reauth
```

That forces a fresh browser login and rewrites `secrets/youtube_token.json`. You can also delete that token file and run `upload` again. A plain `upload` now opens the browser automatically if refresh fails.

---



## How it works



### Timing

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



### Characters & prompts

- Each character: `name` + detailed visual `description` in YAML (wardrobe/markings encouraged for identity lock).
- Scene Subject uses `[hare]`-style tokens → expanded to `Name (description)`.
- Character A/B labeled blocks keep appearance+pose grouped (reduces trait bleed).
- Stills backend: set `comfyui.image_backend` to `zimage` or `krea2` (see [Switch stills backend](#switch-stills-backend-z-image--krea-2)). Code builds N-branch CLIP / diffusion / VAE graphs (ConditioningZeroOut instead of CLIP negatives).
- Narration TTS uses **direct** `qwen-tts` (`tts.model_path`). `generate-voice` plans dialogue turns, then clones per speaker from the gendered `voice samples/{male,female}/` pool when present (unique `voices/cast.yaml`); otherwise Narrator from `voices/voice_ref.*` (+ `voice_ref.txt`) or VoiceDesign→clone, and quoted speakers from `voices/<slug>/` (user sample or auto-designed).

---



## Troubleshooting



### Fixing one bad scene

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

### When to re-run what


| You changed…                          | Re-run                                                                                                                                  |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `style_brief.txt` / want new look     | `initialize-project --force` → usually `prepare-project --force` → `generate-all-images --force` → `assemble`                           |
| Want new cast voices from the sample pool | Delete `voices/cast.yaml` + `voices/**/voice_ref.*` → `generate-voice --force` → `align --force` → … |
| `voice_brief.txt` / want new narrator (no pool) | `initialize-project --force` → `generate-voice --force` → `align --force` → `prepare-project --force` → images → assemble               |
| `characters/*.yaml` only              | `generate-images --force` → `assemble` (legacy baked manifests: still works; re-run `plan-scenes --force` once to switch to `[tokens]`) |
| `script.txt`                          | `plan-dialogue --force` → `generate-voice --force` → `align --force` → `prepare-project --force` → images → assemble |
| Cue timing / scene count only         | `plan-scenes --force` → images (or only missing) → `assemble`                                                                           |
| One ugly still                        | `regenerate-scene-prompt … --note "…" --generate` → `assemble`                                                                          |
| Title / description / thumb copy      | `plan-title --force` / `plan-description --force` / `plan-thumbnail --force` (or `prepare-project --force`)                             |
| Thumbnail image only                  | `generate-thumbnail --force`                                                                                                            |


Stages that already have outputs are skipped unless you pass `--force` (assemble always rebuilds).

---



## Project layout

```
projects/my-video/
  script.txt
  dialogue_script.json      # Narrator + quoted-dialogue turns (plan-dialogue / auto)
  voice_brief.txt
  voice.yaml                # narrator instruct + language + seed (plan-voice); optional if cloning
  voices/
    cast.yaml               # gendered sample assignments from voice samples/
    voice_ref.wav|mp3|m4a…  # narrator clone sample (any common audio type)
    voice_ref.txt           # exact transcript of the sample (recommended)
    voice_ref.converted.wav # auto cache when the sample wasn't wav
    <slug>/                 # character dialogue voice (e.g. ananse/)
      voice_ref.*           # cast or user clone sample
      voice_ref.txt
      voice.yaml            # auto-designed instruct when no sample / no pool
  audio.mp3                 # TTS (generate-voice) or your recording
  style_brief.txt
  style.yaml
  characters/*.yaml
  whisper_raw.json
  aligned_timing.json       # sentences + words (cue clock)
  scene_manifest.json       # cues, windows, image prompts
  images/scene_XXX.png
  image_manifests/scene.json
  clips/scene/              # intermediate ffmpeg holds
  output.mp4
  title.txt / title.json
  description.txt / description.json
  thumbnail_plan.json
  thumbnail.png
  youtube_upload.json       # after upload: video_id + URL
  logs/
    pipeline.jsonl
    pipeline.log
    sessions/
```

---



## Logs

Every CLI stage appends to `logs/`:

- `pipeline.jsonl` — structured events
- `pipeline.log` — human-readable (full LLM payloads, image prompts)
- `sessions/<timestamp>-<stage>.log` — per invocation

---



## Failure policy

No silent fallbacks: Whisper/LLM/ComfyUI/missing images fail loudly. Fix the cause and re-run the affected stage with `--force` when needed. Use `--proportional` on align only as an explicit alternate to Whisper.

---



## Benchmark

```bash
content-machine init-sample-benchmark
content-machine benchmark projects/sample-benchmark/ --scenes 3 --images-only --force
content-machine benchmark projects/sample-benchmark/ --scenes 3 --assemble-only
```

