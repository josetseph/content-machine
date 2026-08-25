# content-machine

End-to-end YouTube video pipeline: script → gendered voice-sample TTS → cue-timed scenes → ComfyUI stills → MP4 + title / description / thumbnail.

## Setup

```bash
cd content-machine
python -m venv .venv
source .venv/bin/activate
pip install -e '.[tts]'
# optional: pip install -e '.[booknlp]'   # ModernBookNLP joint quote attribution
# optional: pip install -e '.[youtube]'   # for content-machine upload
# after booknlp: python -m spacy download en_core_web_sm
# if classic PyPI booknlp was installed earlier: pip uninstall -y booknlp
```

Requires:

- ComfyUI at `http://127.0.0.1:8188` with three-phase workflows per stills backend (`*_clip.json`, `*_diffusion.json`, `*_vae.json`)
- Install [ComfyUI-ModelPhaseSync](https://github.com/josetseph/ComfyUI-ModelPhaseSync) for `SaveConditioning` / `LoadConditioning` / `LoadLatentUpload`
- Qwen3-TTS **Base** clone weights on disk (`tts.base_model_path`, or sibling `Qwen3-TTS-12Hz-1.7B-Base` next to `tts.model_path`)
- Shared voice sample pool at `voice samples/{male,female}/` + `script.txt` (see `tts.voice_samples_dir`)
- Local GGUF LLM via **llama-cpp-python** (default: shared LiveOS `gemma-4-12B-it-Q4_K_M.gguf`)
  - On Apple Silicon: `CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python`
  - Optional: `llm.provider: lmstudio` in `config/default.yaml`
- Whisper (faster-whisper); CT2 model on NAS (`config/default.yaml` → `whisper.model_path`)
- ModernBookNLP weights on NAS when enabled (`dialogue.booknlp_model_path`, default `/Volumes/NAS/Projects/models/booknlp`; HF cache at `dialogue.hf_home`)
- FullStop punctuation weights on NAS (`punctuation.model_path`, default `/Volumes/NAS/Projects/models/fullstop-punctuation-multilang-large`)
- `ffmpeg` on PATH (encodes TTS wav → `audio.mp3`)
  - Caption burn-in prefers a build with **libass**. Homebrew bottles sometimes omit it; when
    that happens captions are rendered with Pillow and overlaid instead, so burn-in still works.
    Point `video.captions.ffmpeg_path` at a static build to use libass again.



### Start ComfyUI

```bash
cd /Users/josetseph/Projects/ComfyUI/
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 .venv/bin/python3 main.py --enable-manager --use-pytorch-cross-attention --input-directory /Volumes/NAS/Projects/ComfyUI/input --output-directory /Volumes/NAS/Projects/ComfyUI/output --cache-none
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
# Plus repo-level voice pool (always required):
#   voice samples/script.txt + voice samples/male/*.mp3 + voice samples/female/*.mp3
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
content-machine initialize-project "$PROJECT"   # LLM once: plan-style
content-machine plan-characters "$PROJECT"      # cast list before voice (also runs in `run`)
content-machine generate-voice "$PROJECT"       # plan-dialogue + pool cast + FullStop punctuate + Qwen3-TTS clone
content-machine align "$PROJECT"                # Whisper (separate model)
content-machine prepare-project "$PROJECT"      # LLM: characters (skip-if-exists) + scenes + title + description + thumbnail
# Optional: edit characters/*.yaml / style.yaml, then:
#   content-machine prepare-project "$PROJECT" --force   # or plan-scenes --force alone
content-machine generate-all-images "$PROJECT"  # ComfyUI: scene stills, then thumbnail
# Motion mode only (video.motion_mode: motion) — every beat becomes a generated clip:
#   content-machine generate-clips "$PROJECT"   # LTX-2.5 i2v; hours, resumable
content-machine assemble "$PROJECT"             # output.mp4 + captions.srt/.ass (burn-in by default)
# Review title.txt / description.txt / thumbnail.png / output.mp4, then:
content-machine upload "$PROJECT"               # YouTube PUBLIC
content-machine cleanup-project "$PROJECT"      # clear artifacts when done
```

Optional: pull narration from a Wattpad **chapter** link before `plan-characters` / `generate-voice`:

```bash
content-machine fetch-wattpad "$PROJECT" 'https://www.wattpad.com/632967598-…'
# or stash for later: --out next_script.txt
```


| Batch                 | Stages (same skip/`--force` rules as individuals)                                    |
| --------------------- | ------------------------------------------------------------------------------------ |
| `initialize-project`  | `plan-style`                                                                         |
| *(separate)*          | `plan-characters`, then `generate-voice` (auto `plan-dialogue` + pool cast + FullStop punctuate + multi-voice clone), then `align` |
| `prepare-project`     | `plan-characters` (skip-if-exists), `plan-scenes`, `plan-title`, `plan-description`, `plan-thumbnail`, `plan-music`, `plan-motion` (motion mode) |
| `generate-all-images` | scene stills + thumbnail (CLIP → diffusion → VAE; resume via disk artifacts)         |
| `generate-clips`      | LTX-2.5 clips, one per beat (motion mode only; per-clip resume, `--preview` for a sample) |
| `assemble`            | rebuild video from current manifests/images; captions.srt/.ass + ASS burn-in by default |
| `generate-captions`   | write soft captions.srt + captions.ass from aligned_timing.json                      |
| `generate-music`      | ACE-Step cues via ComfyUI, then mix `soundtrack.flac` (ducked under narration)       |
| `upload`              | public YouTube upload (video + title/description/thumbnail)                          |
| `cleanup-project`     | remove generated files; keep script / style                                          |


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

### Output profiles — 16:9 and 9:16

One pipeline, two shapes of video. Both are first-class and chosen per run against whatever script
you are feeding it.

```bash
content-machine list-profiles                          # * marks the active one
content-machine generate-all-images "$PROJECT" --profile shorts
content-machine assemble "$PROJECT" --profile shorts    # remembered in profile.txt
```

A profile sets resolution and aspect, still and motion render size, caption size, whether an end
card plays over the outro, and the upload metadata (`#Shorts` suffix, category). Everything else is
shared — the overlay is merged into `video` and `thumbnail` at config load, so captions, assembly,
thumbnail and upload need no profile-specific code.

The exception is composition: a 16:9 frame cropped to 9:16 loses its subject. Each profile carries
a `framing` clause that is appended to every still prompt, so switching shape does **not** mean
replanning scenes. `--profile` is stored in the project's `profile.txt` so later stages agree
without repeating the flag.

**Running both shapes.** Stills, clips and thumbnails are kept in per-profile subdirectories, so a
second profile neither reuses the first one's pictures nor overwrites them. Everything
shape-independent — audio, alignment, scene plan, motion plan, soundtrack — is shared and not
recomputed. Give the second run its own output file:

```bash
content-machine run "$PROJECT" --profile shorts --output output-shorts.mp4
```

`upload` reads `output.mp4` and the active profile's thumbnail, so pass `--output` there too when
publishing the second shape.


### Script source — `fetch-wattpad`

Download a Wattpad **chapter/part** URL into the project as narration text (multi-page chapters are concatenated automatically):

```bash
content-machine fetch-wattpad "$PROJECT" 'https://www.wattpad.com/632967598-the-african-folktale-collection-of-tales-completed'
# write next_script.txt instead of overwriting script.txt:
content-machine fetch-wattpad "$PROJECT" 'https://www.wattpad.com/…' --out next_script.txt
```

Use a chapter link (the numeric id in the path), not only the story hub TOC. Wattpad retellings may be copyrighted — fine for local drafts; rewrite for public upload if needed.

### Style — `plan-style`

Expands `style_brief.txt` → `style.yaml` (style north star, character-planning guide, pinned seed). There is no negative prompt anywhere in the pipeline — turbo backends render with `ConditioningZeroOut`, so all avoidance is enforced by positive-only prompt language.

```bash
content-machine plan-style "$PROJECT"
# redo: content-machine plan-style "$PROJECT" --force
```

Edit `style.yaml` by hand after this if you want to lock the look before characters/scenes.

**Ready-made styles.** `styles/` ships 20 briefs you can pick instead of writing your own. A
template is just a pre-written brief with metadata on top, so choosing one changes nothing
downstream — `plan-style` expands it into `style.yaml` through the same LLM pass.

```bash
content-machine list-styles                             # slug, family, motion rating, one-line reference
content-machine plan-style "$PROJECT" --style neo-noir  # one run
# or set style.template: neo-noir in config/default.yaml for every project
```

Precedence: `--style` beats `style.template` in config, which beats the project's own
`style_brief.txt`. With none of them set, the project's brief is used as before.

Each template carries two video fields. `medium:` **is** a render setting — it names what the
picture physically is ("2D hand-drawn cel animation", "live-action 35mm negative", "stop-motion
plasticine puppets") and text-to-video renders 3D CGI without it. It is per-style on purpose: a
blanket "2D hand-drawn" clause would wreck the photoreal templates, which are the ones that hold up
best under motion.

`motion:` is the opposite — advisory metadata for **picking** a style, not a render setting.
It records how the style survives being animated:

| rating | families | why |
| --- | --- | --- |
| `good` | all four `photoreal` styles, `anime-cel`, `retro-pulp` | grain and texture hide warping |
| `fair` | most `illustrative` | tolerable, with visible drift on faces |
| `poor` | the `graphic` family, `ligne-claire`, `printmaking` | flat colour and clean linework give diffusion nothing to hide behind |

**Do not pair a motion build with a flat vector style.** Still-only runs can use anything.

### Voice — `plan-dialogue` + `generate-voice`

Voices come from the shared gendered sample pool (required):

```
voice samples/
  script.txt          # exact words spoken in EVERY clip
  male/*.mp3
  female/*.mp3
```

Prefer `plan-characters` **before** `generate-voice` so dialogue naming has a known cast.
(`content-machine run` does this automatically; `prepare-project` still plans characters and skips if they already exist.)

On `generate-voice`, the pipeline:

1. Plans dialogue turns from **exact quote slices** in the script (structure = code)
2. **ModernBookNLP** (`big` + joint `modern_qa`) attributes speakers; compact LLM fills any remaining gaps
3. LLM-assigns each unique speaker `male`/`female`
4. Picks a **random unused** clip from that gender folder (no reuse in the same project)
5. Writes `voices/cast.yaml` and materializes `voices/.../voice_ref.*` + `voice_ref.txt`
6. Restores pause punctuation with **FullStop** (`punctuation.model_path` on NAS) on run-on slices only — already-punctuated prose is left alone; words stay the same; `script.txt` is not rewritten
7. Clones narration with Qwen3-TTS Base

Preview punctuation without TTS:

```bash
content-machine punctuate-script "$PROJECT"
content-machine punctuate-script "$PROJECT" --write   # also writes script.spoken.txt
```

Quoted scripts never silently fall back to a single Narrator voice — if quotes exist and
speaker naming fails after retries, planning raises.

**ModernBookNLP install** (optional extra; required when `dialogue.booknlp_enabled: true`):

```bash
pip uninstall -y booknlp   # remove classic PyPI package if present
pip install -e '.[booknlp]'
# fallback if the hatch git URL fails:
# pip install 'git+https://github.com/gasmichel/ModernBookNLP_QA.git#subdirectory=ModernBookNLP'
python -m spacy download en_core_web_sm
```

First `plan-dialogue` downloads:
- Berkeley entity/coref checkpoints → `dialogue.booknlp_model_path` (default `/Volumes/NAS/Projects/models/booknlp`)
- `ModernBERT_T2000.safetensors` from HF → same NAS booknlp folder (we patch upstream `~/booknlp_models`)
- `answerdotai/ModernBERT-large` → `dialogue.hf_home` (default `/Volumes/NAS/Projects/models/huggingface`)

On Apple Silicon, attribution runs on **CPU** (upstream has no MPS path). Per-project debug artifacts land in `$PROJECT/booknlp/`.

```bash
content-machine generate-voice "$PROJECT"
# redo audio only (keeps cast): content-machine generate-voice "$PROJECT" --force
# re-roll voices: delete voices/cast.yaml and voices/**/voice_ref.* then generate-voice --force

content-machine plan-dialogue "$PROJECT"          # optional explicit replan
content-machine plan-dialogue "$PROJECT" --force
```

Config: `tts.voice_samples_dir` (default `voice samples`); `dialogue.booknlp_*` / `dialogue.hf_home` for attribution; `punctuation.model_path` for FullStop (default `/Volumes/NAS/Projects/models/fullstop-punctuation-multilang-large`). First use downloads that folder onto the NAS if it is empty.
An empty/missing voice pool is an error.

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

Run this **before** `generate-voice` so dialogue speaker naming can prefer the known cast.
`content-machine run` does that automatically; `prepare-project` still calls plan-characters and skips existing sheets.

```bash
content-machine plan-characters "$PROJECT"
# redo: content-machine plan-characters "$PROJECT" --force
```



### Scenes — `plan-scenes`

Hierarchical LLM planning (fits local 16k context on long chapters):

1. **Story bible** → `story_bible.json` (acts, entrances, locations, motifs; skip-if-exists unless `--force`)
2. **Display cues** — exact script phrases, planned in chunks with the bible always present
3. **Still prompts** — per scene, with bible + nearby scene window (not the full script/map)

Code resolves each cue against Whisper words → absolute `start`/`end`. Long holds (> `max_hold_sec`, default 7s) get an auto mid-cue.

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
| `title.txt` / `title.json`             | YouTube title — concrete character + specific act, outcome withheld ([rules](docs/title-research.md)) |
| `description.txt` / `description.json` | Hook + body + CTA + **Chapters:** (LLM story beats, times from scenes) + hashtags |
| `thumbnail_plan.json`                  | Overlay (1–3 short words tied to THIS script’s stakes) + per-video treatment + hardened Z-Image prompt |


Thumbnail planning auto-injects safe-zone locks, clean-plate typography direction and
Character A/B sheet expansion so cast/layout locks apply on every future `plan-thumbnail`.

Each plan carries a **per-video treatment** — `shot_type`, `emotion`, `curiosity_gap`,
`text_color`, `text_anchor` — which the LLM picks to fit that story's peak beat, so
consecutive videos don't produce near-identical thumbnails.

The lettering is **designed by the planner and rendered by the image model** (`text_mode: baked`).
A free-form `typography` field art-directs placement, scale, colour(s), letterform and finish, so
thumbnails vary the way real high-CTR ones do — huge two-coloured hooks, angled, outlined, placed
wherever the art leaves room. Validation rejects a thin typography brief, and the pipeline appends
only a spelling lock. Spelling is probabilistic: retry with `generate-thumbnail --seed` if a render
mangles the words.

`thumbnail.text_mode: composite` switches to a Pillow compositing path instead — guaranteed
spelling and auto-placement into the emptiest safe region, at the cost of every thumbnail sharing
one font and flat colour. The CTR research behind all of this is in
[docs/thumbnail-research.md](docs/thumbnail-research.md).

**One render, both uses.** `thumbnail_raw.png` is rendered at `thumbnail.width/height`
(1920×1080, matching `video.resolution`) so the same clean plate doubles as the opening frame of
the video intro — the exact image the viewer clicked, minus the caption. The caption is
composited at full size and only then downscaled to `upload_width/height` (1280×720) for
`thumbnail.png`; the palette is quantised automatically if a render would exceed YouTube's 2 MB
thumbnail cap.

### Images — `generate-images` / `generate-thumbnail`

Scene stills (+ thumbnail for `generate-all-images` / `run`) run as **three ComfyUI prompts** covering every pending still:

1. **CLIP** — encode → harvest into `{project}/comfy/conditionings/{name}.conditioning`
2. **Diffusion** — load project conditioning → sample → harvest into `{project}/comfy/latents/{name}.latent`
3. **VAE** — load project latent → PNG → copy into `{project}/images/` (or `thumbnail_raw.png`)

Comfy scratch is also namespaced under `output/cm/{project-slug}/…` so concurrent projects do not collide. Resume checks the **project** files (not the shared Comfy output): PNG done → skip; latent present → skip CLIP+diffusion; conditioning present → skip CLIP. Turbo backends use `ConditioningZeroOut` instead of CLIP negatives.

```bash
content-machine generate-images "$PROJECT"
# redo: content-machine generate-images "$PROJECT" --force
content-machine generate-thumbnail "$PROJECT"
# or both: content-machine generate-all-images "$PROJECT"
```

The diffusion output lands in `thumbnail_raw.png` at 1920×1080 (also the video intro frame); the
captioned upload artifact `thumbnail.png` is 1280×720 (`--seed` to retry). Delete only
`thumbnail.png` to redraw the caption without paying for another render.

### Motion — `plan-motion` / `generate-clips`

With `video.motion_mode: motion`, every beat becomes an **LTX-2.5 clip**. `_hold_image` stops being
a design option and becomes failure recovery: a clip that OOMs or comes back as morph soup falls
back to its still instead of taking the video down.

`video.motion.source` decides where a clip starts from:

| | `image` | `text` (default) |
| --- | --- | --- |
| first frame | that beat's still | nothing — the prompt describes the whole shot |
| scene stills | required, ~10.5 min each | **skipped** |
| cost, 44 s video | 11.7 h | **8.3 h** |

Measured at matched clip length there is no speed penalty either way (22.5 vs 24.5 min/clip), so the
saving is the stills stage. The thumbnail and end-card plate still come from the image backend.

```bash
content-machine plan-motion "$PROJECT"      # needs plan-scenes; LLM pass, resumable
content-machine list-motion "$PROJECT"      # lengths, movement, ✓ = rendered
content-machine show-shot "$PROJECT" 4      # the exact prompt scene 4 will be rendered from
content-machine generate-clips "$PROJECT" --preview   # a spread sample first — look before the night
content-machine generate-clips "$PROJECT"   # hours — per-clip resume, safe to re-run
```

**Two things text-to-video needs that image-to-video does not.** The style must name the *medium*
("2D hand-drawn cel animation"), not the genre — a video model renders 3D CGI otherwise, and this
was measured, not guessed. That lives in each `styles/*.md` as `medium:`, and in `style.yaml`. And
each beat carries **blocking**: who stands where, facing and looking which way, referred to by
handle (`A turns toward B`) rather than by name. A letter is bound to a position the model can see;
a name is not, which is how the wrong character ends up performing the action.

`plan-motion` is a second pass over the same scenes rather than a change to `plan-scenes`: the still
prompt must stay motion-free or it renders mid-stride and makes a bad first frame. Each beat gets
what moves, what the camera does, what must **not** change (the anti-drift field), plus the ambient
bed and the effects tied to the action.

Clip length is not the LLM's decision. Each beat is generated at the length its cue window needs,
rounded up to a frame count LTX accepts (`n % 8 == 1`) and clamped to a **5-second ceiling** — above
that the second pass exceeds the MPS 17.76 GiB allocation cap, and cost per second of output rises
rather than falls.

`generate-clips` batches every clip through three phases (text → sample → decode) so each heavy
model loads **once**. Measured on a real 44-second video: 25 min text, **7h 11m sample**, 1h 18m
decode — sampling is 80% of it, so every conditioning and latent is harvested into
`comfy/motion/<profile>/` and stamped. A re-run re-derives only what a changed prompt, seed, frame
count, still or render size actually invalidated; losing a clip costs a decode, not a re-sample.

Because the first thing you see costs half an hour, `--preview` renders a spread sample
(`video.motion.preview_beats`, default 3) rather than the first few — consecutive beats share a
location and cast, so they would answer the same question three times. Previewing every beat costs
85% of the run and is not a gate.

Clip foley is demuxed and mixed into `soundtrack.flac` alongside the music, through the same ducking
chain — LTX samples audio jointly with the picture, so it lands sub-frame accurate.

Measurements, the phase split, and what was deliberately not built: [docs/motion-plan.md](docs/motion-plan.md).

### Assemble — `assemble`

Absolute-timeline holds (first still from t=0, last still through end of audio) + full audio mux → `output.mp4`.

By default assemble also builds **captions** from `aligned_timing.json` (`captions.srt` + `captions.ass`) and **burns** the ASS into `output.mp4` (final ffmpeg re-encode). Soft files stay on disk for YouTube / editing. Captions follow reading-speed rules (max ~42 chars/line, ~17 CPS, min cue ~0.83s).

If your ffmpeg build has no libass (common Homebrew bottles — `ffmpeg -filters` shows no `ass`/`subtitles`), assemble **falls back to soft SRT** muxed into `output.mp4` instead of burn-in. For true burned captions, install an ffmpeg with libass.

```bash
content-machine assemble "$PROJECT"
content-machine assemble "$PROJECT" --no-captions   # mux only (-c:v copy)
content-machine generate-captions "$PROJECT"        # soft files only
```

Re-run `generate-captions` / `assemble` after `align --force` so cue times match the new clocks. Config: `video.captions` in `config/default.yaml` (`enabled`, `burn`, font, CPL/CPS).

No `--force` needed for assemble; always rebuilds clips from current manifests/images.

**Sync check:** after a burn-in assemble, watch the first 15–20s of `output.mp4` and confirm captions land on the spoken words before trusting a full export.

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

That removes generated artifacts (including `voices/`) and keeps `script.txt`, `style.yaml`, and `style_brief.txt`.

**Setup (once):**

1. Google Cloud → enable **YouTube Data API v3** → OAuth consent screen → create **Desktop** OAuth client
2. Save the downloaded JSON as `secrets/client_secret.json` (already gitignored)
3. First `upload` opens a browser; sign in with the channel account → writes `secrets/youtube_token.json`

**Re-auth / expired token** (`invalid_grant: Token has been expired or revoked`):

```bash
content-machine upload "$PROJECT" --reauth
```

That forces a fresh browser login and rewrites `secrets/youtube_token.json`. You can also delete that token file and run `upload` again. A plain `upload` now opens the browser automatically if refresh fails (including when the stored token file is corrupt).

**Re-running `upload` is safe**: once `youtube_upload.json` exists the command skips instead of inserting a duplicate public video (delete that file to upload again). The result JSON is written immediately after the video insert, and a thumbnail failure is a warning — the video stays live and you can set the thumbnail in YouTube Studio.

---



## How it works



### Timing

1. **Align** maps every script word to a Whisper timestamp.
2. **plan-scenes** builds a story bible, then asks the LLM for cut-in phrases (`cue_text`) in chunks (bible always present).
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
- Narration TTS uses **direct** `qwen-tts` Base clone. `generate-voice` plans dialogue turns, casts unique gendered samples from `voice samples/{male,female}/` into `voices/cast.yaml` + `voice_ref.*`, restores pause punctuation with NAS-local FullStop, then clones per speaker.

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
| `characters/*.yaml` only              | `generate-images --force` → `assemble` (legacy baked manifests: still works; re-run `plan-scenes --force` once to switch to `[tokens]`) |
| `script.txt`                          | `plan-characters --force` → `plan-dialogue --force` → `generate-voice --force` → `align --force` → `prepare-project --force` → images → assemble |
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
  script.spoken.txt         # optional FullStop preview (punctuate-script --write)
  dialogue_script.json      # Narrator + quoted-dialogue turns (plan-dialogue / auto)
  voices/
    cast.yaml               # gendered sample assignments from voice samples/
    voice_ref.wav|mp3|m4a…  # narrator clone sample (any common audio type)
    voice_ref.txt           # exact transcript of the sample
    voice_ref.converted.wav # auto cache when the sample wasn't wav
    <slug>/                 # character dialogue voice (e.g. ananse/)
      voice_ref.*
      voice_ref.txt
  audio.mp3                 # TTS (generate-voice) or your recording
  style_brief.txt
  style.yaml
  characters/*.yaml
  whisper_raw.json
  aligned_timing.json       # sentences + words (cue clock)
  story_bible.json          # hierarchical continuity (acts/motifs/entrances)
  cue_plan.json             # resolved beats (resume-friendly)
  scene_manifest.partial.json  # in-progress still prompts (deleted when done)
  scene_manifest.json       # cues, windows, image prompts
  profile.txt               # output shape this project renders as (survives cleanup)
  images/<profile>/scene_XXX.png
  image_manifests/scene.json
  motion_plan.json          # motion mode: what moves in each beat (shape-independent)
  motion/<profile>/clip_NNNN.mp4   # generated clips (+ .meta resume signature)
  comfy/motion/<profile>/    # conditionings + latents, stamped — what makes a
                             # decode failure cost minutes instead of hours
  clips/scene/              # intermediate ffmpeg holds (clips/motion/ in motion mode)
  output.mp4
  title.txt / title.json
  description.txt / description.json
  thumbnail_plan.json
  thumbnails/<profile>/
    thumbnail_raw.png       # clean plate at video resolution — also the end-card still
    thumbnail.png           # downscaled + caption — this is what uploads
  music_plan.json           # scored cues: shared bpm/keyscale + per-cue captions
  music/cue_NNN.flac        # rendered cues (+ outro)
  soundtrack.flac           # narration + ducked music + outro tail — what assembles
  youtube_upload.json       # after upload: video_id + URL
  logs/
    pipeline.jsonl
    pipeline.log
    sessions/
```

Anything whose **pixels** depend on the output shape — stills, clips, thumbnails — lives under a
per-profile subdirectory. Everything else is shared, so rendering a second profile reuses the
audio, alignment, scene plan, motion plan and soundtrack untouched and only redoes the picture.
Projects from before this layout are migrated into their recorded profile on first use.

---



## Logs

Every CLI stage appends to `logs/`:

- `pipeline.jsonl` — structured events (compact by default)
- `pipeline.log` — human-readable mirror
- `sessions/<timestamp>-<stage>.log` — per invocation

Default logs keep LLM/image payloads short (sizes + metadata). For full prompts,
thinking, raw responses, and live token streams:

```bash
content-machine --debug plan-scenes projects/current
```



## Failure policy

No silent fallbacks: Whisper/LLM/ComfyUI/missing images fail loudly. Fix the cause and re-run the affected stage with `--force` when needed. Use `--proportional` on align only as an explicit alternate to Whisper.

---



## Benchmark

```bash
content-machine init-sample-benchmark
content-machine benchmark projects/sample-benchmark/ --scenes 3 --images-only --force
content-machine benchmark projects/sample-benchmark/ --scenes 3 --assemble-only
```


### Music — `plan-music` / `generate-music`

Scored background music via **ACE-Step 1.5** (Apache-2.0, ~3.7× realtime). Cues change at story
beats the way a film score does, and an outro plays over the end card.

```bash
content-machine plan-music "$PROJECT"       # needs plan-scenes
content-machine generate-music "$PROJECT"   # renders cues + mixes soundtrack.flac
content-machine mix-soundtrack "$PROJECT" --force   # re-mix without re-rendering
```

`plan-music` picks **one bpm and one keyscale for the whole video** — cues are crossfaded into
each other, and shared key/tempo is what makes those joins seamless. Cue count scales with
narration length (~1 per 150 s, snapped to scene boundaries, clamped to 60–180 s).

It reads `story_bible.json` + scene timings rather than the raw script, so the payload is a fixed
size at any story length — one LLM call regardless of how long the fable is.

`generate-music` batches every cue through the three ACE phases (encode → sample → decode) so a
batch pays each model load **once**; between encode and sample it repairs out-of-range LM codes
and reports a pad-ratio sparsity preview. Rendered cues land in `music/`, then narration and music
are mixed into `soundtrack.flac` with `sidechaincompress` ducking (bed at `music.bed_gain_db`,
default −20 dB). `assemble` picks that file up automatically and holds `thumbnail_raw.png` over
the outro; with no music present it assembles from raw narration exactly as before.

Prompting rules and the measurements behind them: [docs/acestep-prompting.md](docs/acestep-prompting.md).
Plan and open questions: [docs/music-plan.md](docs/music-plan.md).
