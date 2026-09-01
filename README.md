# content-machine

End-to-end YouTube video pipeline: script → gendered voice-sample TTS → cue-timed
scenes → reference-to-video clips with lip sync → scored MP4 + title,
description and thumbnail.

Every stage runs from one command (`run`), or individually so you can inspect
and redo a single step without repeating the expensive ones.

---

## Two choices that shape a run

Everything else follows from these.

### Profile — what shape the video is

```bash
content-machine list-profiles
```

| profile | frame | clips | target length | end card |
| --- | --- | --- | --- | --- |
| `landscape` | 1920×1080 | 1344×768 | 5 min | yes |
| `shorts` | 1080×1920 | 768×1344 | 2 min | no |

Chosen with `--profile` on any stage; stored in the project's `profile.txt` so
later stages match. Both shapes coexist in one project — `out/landscape.mp4`
and `out/shorts.mp4` — and **one plan renders at either**, so switching costs a
re-render, not a re-plan.

A vertical profile has no end card on purpose: a held plate reads as a stall in
a feed that autoscrolls. It also gets no music outro, because the outro exists
to play under that card.

### Target — where it runs, and what quality it may ask for

```bash
content-machine list-targets
```

| target | where | what it uses |
| --- | --- | --- |
| `local` | this machine (M3, 24 GB) | quantised models, turbo LoRA, 4 steps |
| `remote` | rented RunPod GPU | bf16 weights, real 32B encoder, 50 steps |

Every default in this repo is a concession to 24 GB of unified memory. The
remote target inherits none of them: `--target remote` swaps the weights and
the settings, and nothing downstream learns anything changed.

```bash
content-machine run "$PROJECT" --target remote --profile landscape
```

On a remote run, **all three ComfyUI stages — images, clips, music — happen
inside one rental**. They are consecutive, so renting per stage would pay
provisioning (117 GB, several billed minutes) three times over.

---

## Setup

```bash
cd content-machine
python -m venv .venv
source .venv/bin/activate
pip install -e '.[tts]'
# optional: pip install -e '.[booknlp]'   # ModernBookNLP joint quote attribution
# optional: pip install -e '.[youtube]'   # for content-machine upload
# after booknlp: python -m spacy download en_core_web_sm
```

Requires:

- ComfyUI at `http://127.0.0.1:8188` with three-phase workflows per backend
  (`*_clip.json`, `*_diffusion.json`, `*_vae.json`)
- [ComfyUI-ModelPhaseSync](https://github.com/josetseph/ComfyUI-ModelPhaseSync)
  for `SaveConditioning` / `LoadConditioning` / `LoadLatentUpload`
- Qwen3-TTS **Base** clone weights (`tts.base_model_path`)
- Shared voice pool at `voice samples/{male,female}/` + `script.txt`
- Local GGUF LLM via llama-cpp-python (default: `gemma-4-12B-it-Q4_K_M.gguf`)
  - Apple Silicon: `CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python`
- Whisper (mlx-whisper, runs on the Apple GPU), ModernBookNLP and FullStop weights on the NAS
- `ffmpeg` on PATH — caption burn-in prefers a build with **libass**; without
  it captions are drawn with Pillow and overlaid instead, so burn-in still works

For remote runs, put RunPod credentials in `.env` at the repo root (gitignored):

```
RUNPOD_API_KEY=...
RUNPOD_SSH_PUBLIC_KEY=/Users/you/.ssh/runpod.pub
RUNPOD_SSH_PRIVATE_KEY=/Users/you/.ssh/runpod
```

### Start ComfyUI (local runs)

```bash
cd /Users/josetseph/Projects/ComfyUI/
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 .venv/bin/python3 main.py \
  --enable-manager --use-pytorch-cross-attention \
  --input-directory /Volumes/NAS/Projects/ComfyUI/input \
  --output-directory /Volumes/NAS/Projects/ComfyUI/output --cache-none
```

---

## A new project

```bash
PROJECT=projects/my-video
mkdir -p "$PROJECT"
```

Two files are all a project needs; everything else is generated:

```
$PROJECT/script.txt        — the narration, verbatim
$PROJECT/style_brief.txt   — 1–3 sentences of art direction
```

Or pull a chapter from Wattpad:

```bash
content-machine fetch-wattpad "$PROJECT" --url https://www.wattpad.com/...
content-machine fetch-wattpad "$PROJECT" --url ... --out next_script.txt   # stash
```

Then run the lot:

```bash
content-machine run "$PROJECT" --profile landscape --target remote
```

---

## Project layout

```
$PROJECT/
  script.txt              ← you write this
  style_brief.txt         ← and this
  profile.txt             ← the shape it was bound to

  plan/                   the editable layer — grouped by the stage that writes it
    style.yaml            the look (hand-editable)
    characters/           one .yaml per character (hand-editable)
    story/                bible.json, scenes.json, cues.json, dialogue.json
    shots/                motion.json  (+ images/ manifests)
    sound/                music.json
    publish/              title.{json,txt}, description.{json,txt},
                          thumbnail.<profile>.json

  audio/                  narration.mp3, turns.json, aligned.json, voices/, booknlp/
  render/                 plates/ (shared), music/, <profile>/{clips,images,thumbnail}
  build/<profile>/         segments, captions, soundtrack, foley bed
  out/                    landscape.mp4, shorts.mp4, upload.json
  .cache/                  conditionings, latents, lip-sync tracks — disposable
  logs/                    one file per command run
```

`style.yaml` and `characters/` sit at the top of `plan/` because they are the
two files a person actually opens. Everything under `.cache/` can be deleted at
any time; everything else in the list is rebuilt by re-running its stage.

---

## The pipeline, stage by stage

`run` executes all of these. Each is also a command in its own right.

### 1. Style

```bash
content-machine plan-style "$PROJECT"           # expand style_brief.txt
content-machine plan-style "$PROJECT" --force   # redo
content-machine list-styles                     # ready-made templates
```

Writes `plan/style.yaml`. The `medium` field matters more than it looks: a
video model renders 3D CGI unless told what the picture physically is.

### 2. Dialogue and voice

```bash
content-machine plan-dialogue "$PROJECT"    # split into Narrator + quoted turns
content-machine generate-voice "$PROJECT"   # TTS, one voice per speaker
content-machine generate-voice "$PROJECT" --force
```

Writes `audio/narration.mp3` and `audio/turns.json` — exact per-turn offsets
taken from the sample counts that built the file. Lip sync depends on these
being exact, not estimated.

To re-roll the casting, delete `audio/voices/cast.yaml` and the per-speaker
`voice_ref.*`, then `generate-voice --force`.

### 3. Alignment

```bash
content-machine align "$PROJECT"
content-machine align "$PROJECT" --proportional --force   # skip Whisper
```

Word-level timings into `audio/aligned.json`. These decide where each scene
starts and which words belong to which shot.

### 4. Characters and scenes

```bash
content-machine plan-characters "$PROJECT"
content-machine plan-scenes "$PROJECT"
content-machine plan-scenes "$PROJECT" --max-scenes 10 --force
content-machine list-scenes "$PROJECT"
content-machine show-prompt "$PROJECT" --index 4
```

Scene prompts deliberately name **no aspect ratio** — the profile appends the
shape at render time, which is what lets one plan serve both profiles.

### 5. Publish pack

```bash
content-machine plan-title "$PROJECT"
content-machine plan-description "$PROJECT"
content-machine plan-thumbnail "$PROJECT"
```

The thumbnail plan is per profile (`thumbnail.<profile>.json`), because a
thumbnail is one fixed frame — its composition and the corner its lettering
sits in are chosen for a shape.

### 6. Reference plates

```bash
content-machine generate-plates "$PROJECT"
content-machine generate-plates "$PROJECT" --only "The Farmer"
```

One clean plate per character in `render/plates/`. These are what keep a
character the same person across shots — a figure without one is redrawn from
prose every time.

### 7. Motion

```bash
content-machine plan-motion "$PROJECT"
content-machine list-motion "$PROJECT"
content-machine show-shot "$PROJECT" --scene 7
content-machine generate-clips "$PROJECT" --target remote
content-machine generate-clips "$PROJECT" --preview     # sample a few beats first
```

`plan-motion` decides what moves; `generate-clips` renders each beat through
MiniMax H3 reference-to-video, conditioned on the plates and — for beats that
carry a character line — on that line's audio.

Clips are collected as each one lands and stamped with the signature they were
made from, so an interrupted run resumes rather than restarts.

### 8. Music

```bash
content-machine plan-music "$PROJECT"
content-machine generate-music "$PROJECT"
content-machine mix-soundtrack "$PROJECT"   # re-mix without re-rendering cues
```

### 9. Assemble

```bash
content-machine assemble "$PROJECT" --profile landscape
content-machine assemble "$PROJECT" --no-captions
content-machine generate-captions "$PROJECT"
```

Produces `out/<profile>.mp4`.

---

## Lip sync

Beats that carry character dialogue get the narration line as reference audio,
and the prompt names who speaks, when the line starts, and when it ends. Rules
worth knowing because they are easy to trip over:

- A mouth only moves in a shot where that character **actually speaks**.
  Narration that *describes* speech ("the Stork begged the Farmer") is not
  speech — staging a beak opening there shows the audience someone talking
  before any voice is heard.
- Every speaker in a shot must be **staged in it**. A line whose speaker is not
  in `blocking` has no figure to attach to and lands on whoever else is on
  screen.
- Each shot is told **only the words spoken in it**, not the whole line. A turn
  spanning three beats used to hand all three the full sentence, and the model
  picked which part to perform.
- A lip-synced clip's own audio is kept out of the foley bed, along with any
  beat the script gives a line — whatever the model says there is its invention.

`plan-motion` refuses a beat that breaks the first two, so they fail at
planning rather than after an hour of rendering.

---

## Renting a GPU

```bash
content-machine remote status      # what is billing right now
content-machine remote up          # rent and hold, for poking at ComfyUI
content-machine remote down        # terminate
```

A normal run manages this for you: it rents, provisions, holds one pod across
images/clips/music, and gives it back — including when the work raises or you
press Ctrl-C.

Measured, across several runs of identical work:

| | fast | slow |
| --- | --- | --- |
| provisioning (135 GB) | 3.9 min | 19.3 min |
| render | 6.5 min/clip | 11.5 min/clip |

That variance is the machine, not the work, and it swings a video's cost about
2×. **Budget $3–5 per video**, not a single figure. A pod whose link is slower
than 25 MB/s is released and another rented automatically — one measured at
10 MB/s would have cost $7.75 in provisioning alone.

The pod also chooses its own weight tier from `nvidia-smi` and the client reads
back what actually landed, because the GPU is picked from a prioritised list
and is not known until it is rented.

---

## Upload

```bash
content-machine upload "$PROJECT" --profile landscape
content-machine upload "$PROJECT" --profile shorts
```

Uploads **one** video — `out/<profile>.mp4` — with that profile's thumbnail,
category and hashtags. Two shapes means two uploads. Prefer `--profile` over
`--output`: `--output` names only the video file, while everything else still
follows the active profile.

Requires `pip install -e '.[youtube]'` and `secrets/client_secret.json`. The
first run opens a browser; later runs reuse `secrets/youtube_token.json`.

> **It publishes as `public` immediately.** There is no draft or unlisted
> option. Review `out/<profile>.mp4`, the title, the description and the
> thumbnail before running it.

`#Shorts` goes in the description's hashtag line, not the title — YouTube
decides what is a Short from aspect and length, and a suffix only spends
characters the title needs.

---

## Cleanup

```bash
content-machine cleanup-project "$PROJECT"               # reset to sources
content-machine cleanup-project "$PROJECT" --keep-plan   # keep the LLM passes
```

Keeps `script.txt`, `style_brief.txt` and `profile.txt`. Removes `audio/`,
`render/`, `build/`, `out/`, `.cache/`, `logs/` and — unless `--keep-plan` —
`plan/`.

**That includes the finished video, so upload first.**

`--keep-plan` is usually what you want: the LLM passes are the slow part of a
rebuild and the part you hand-edit, so keeping them means a re-run re-renders
without re-planning.

---

## When to re-run what

| you changed | re-run |
| --- | --- |
| `script.txt` | everything (`run --force`) |
| `style_brief.txt` | `plan-style --force`, then images/clips |
| `plan/style.yaml` by hand | images/clips only |
| `plan/characters/*.yaml` | `generate-plates --force`, then clips |
| one scene's prompt | `regenerate-scene-prompt`, then `regenerate-image` |
| the profile | `assemble` (or clips, if the shape changed) |
| shared prompt text in the code | **all clips** — a changed prompt is a different clip |

That last row is worth internalising: editing prompt text invalidates every
cached clip signature, so a "small tweak" and a full re-render are the same
action. Batch prompt changes rather than making them one at a time.

### Fixing one bad scene

```bash
content-machine list-scenes "$PROJECT"                       # find the index
content-machine regenerate-scene-prompt "$PROJECT" --index 4 # new prompt
content-machine regenerate-image "$PROJECT" --index 4        # new picture
content-machine assemble "$PROJECT"
```

---

## Inspecting without running

```bash
content-machine list-profiles          # shapes, and which is active
content-machine list-targets           # local vs remote
content-machine list-scenes  "$PROJECT"
content-machine list-motion  "$PROJECT"    # planned clips: length and movement
content-machine show-prompt  "$PROJECT" --index 4
content-machine show-shot    "$PROJECT" --scene 7   # exact prompt a beat gets
content-machine preview-duration "$PROJECT"
content-machine punctuate-script "$PROJECT"
```

---

## Logs

Every command writes to `logs/sessions/<timestamp>-<stage>.log` under the
project, and prints the path when it finishes. A failed remote run also prints
the last lines from the pod, which is where provisioning failures explain
themselves.

`--debug` adds full LLM payloads and image prompts:

```bash
content-machine --debug run "$PROJECT"
```

---

## Failure policy

Stages fail loudly rather than substituting something plausible. A missing
plate, an empty `medium`, a beat with no blocking, a clip that will not decode
— each stops the run with what to do about it, because the alternative is a
finished video with a quiet defect in it.

The one deliberate exception is lip sync: a voice track that will not cut costs
that clip its mouth movement, not the run.
