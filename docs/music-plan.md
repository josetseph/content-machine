# Music integration plan

**Model: ACE-Step 1.5 turbo.** Apache-2.0, ~3.7× realtime, validated end to end on this machine.
Prompting guide and measured findings: [acestep-prompting.md](acestep-prompting.md).

Status: **workflows built and validated; pipeline integration not started.**

## What exists now

`comfy-ui/ace_encode.json` → `ace_sample.json` → `ace_decode.json` — three-phase split matching
the `krea2_*.json` shape, validated against live `/object_info`, settings from ComfyUI's official
`audio_ace_step_1_5_split_4b` template (8 steps, cfg 1.0, euler/simple, `ModelSamplingAuraFlow`
shift 3.0).

| Phase | Loads | Writes |
| --- | --- | --- |
| encode | `DualCLIPLoader` qwen 0.6b + 4b (**9.57 GB**) | `conditionings/` |
| sample | `UNETLoader` `acestep_v1.5_turbo` (**4.57 GB**) | `latents/` |
| decode | `VAELoader` `ace_1.5_vae` (**0.32 GB**) | `audio/` (flac) |

**The split is for batching**, not memory. Loading is ~60% of a single-song run, so a batch pays
each load once. Measured: **13.4 min for 3 tracks** vs 22.2 min as three separate runs (40%
saved). The benefit grows with N; at N=1 it is a wash.

Reference bed already generated: `lofi2_00001.flac` — 118 s, zero gaps, stable within 6 dB across
116 s, bar-level std 1.87 dB, immediate start.

## Structure: scene-scored cues + outro (no intro)

**No opening sting.** The intro research says hook first, brand second — a sting delays the story
hook on a narration channel. More importantly it was the highest-risk item in this plan: prepending
audio shifted `aligned_timing.json`, scene cut-ins, ASS captions and chapter timestamps, all of
which assume t=0 is the first narrated word. Dropping it deletes that problem outright. The outro
is *appended*, so it shifts nothing.

| Region | Music | Visual |
| --- | --- | --- |
| narration | **scored cues** (~1 per 150 s), crossfaded at story beats | scene stills |
| end card (~12 s) | outro cue | `thumbnail_raw.png` — the 1080p clean plate |

The end card also restores the "one render, both uses" justification for rendering the thumbnail
at 1920×1080: its original second use was the opening frame, which disappeared with the intro.

### Cost does not increase with cue count

Compute scales with **total audio duration**, not track count: 120 s of audio = 152 s LM + 23 s
DiT ≈ **1.5 s of compute per second of music**. A 10-minute narration needs 10 minutes of music
whether that is one bed or six cues — roughly 15 min either way, and batched through the split
there are no extra model loads.

**Slicing into cues is free.** This is what makes scene scoring worth doing.

### Cue points come from chapters

`description_planner` already runs an LLM pass selecting 4–10 story beats with real timestamps for
chapter markers. **Those are the cue points.** Reuse them rather than building a second
segmentation pass.

### Scale cue count to narration length

Target **~150 s per cue**, then snap to the nearest chapter boundaries:

```
n_cues = clamp(round(narration_seconds / 150), 1, chapter_count)
```

Then pick that many chapter boundaries, spread as evenly as the beats allow. Cue points must land
on story beats, never on a stopwatch.

| narration | cues |
| --- | --- |
| 2 min | 1 |
| 5 min | 2 |
| 10 min | 4 |
| 20 min | 8 |
| 30 min | 12 |

**Clamp any resulting cue to 60–180 s.** The upper bound is the model's documented instrumental
sweet spot (30–180 s); the lower bound stops short chapters producing restless changes. A segment
longer than 180 s loops its stable interior rather than being generated in one piece; segments
shorter than 60 s merge into their neighbour.

That the model's instrumental sweet spot and conventional film-cue length both land near 1–3
minutes is a convenient coincidence — it means the musically natural choice is also the one the
model handles best.

### Lock key and tempo across cues — this is what makes it work

`TextEncodeAceStepAudio1.5` takes `bpm` and `keyscale` as explicit inputs. **Hold both constant
across every cue in a video** and vary only instrumentation, density and mood in the caption.

Cues then crossfade seamlessly with a 3–4 s `acrossfade` because they are harmonically and
rhythmically compatible by construction. Without this, cutting between unrelated keys and tempos
mid-narration is jarring — this is the single trick that turns scene scoring from hard into easy.

The `bpm`/`keyscale` pair becomes a per-video constant chosen once by the planner, alongside the
per-cue captions.

## Build order

### 1. `music_planner.py` → `music_plan.json`

Mirrors `thumbnail_planner`. **Does not read the raw script** — it needs the story's shape, not
its text:

| input | source | grows with script length? |
| --- | --- | --- |
| global arc, motifs, emotional beats | `story_bible.json` | **no** — already a fixed-size summary |
| chapter titles + timestamps | `description.json` | **no** — capped at 4–10 |
| ~200-char excerpt per segment | script slice | **no** — bounded by cue count |
| art direction | `style.yaml` | no |

Nothing in that payload scales with story length, so **one LLM call works at any length** — no
chunking machinery needed. This is the opposite of `plan-scenes`, which must chunk because it
emits one prompt per scene (65+ on a long story) and needs per-sentence timing.

`plan-scenes` already builds and persists `story_bible.json`, chunking the script internally when
it will not fit `n_ctx`. Reusing it means that scaling problem is solved rather than re-solved.

Chapter titles alone (2–6 words) are too thin to write distinct per-segment moods, hence the short
excerpt per segment.

Emits:

```
{
  "bpm": 80, "keyscale": "D minor",        # per-video constants, shared by every cue
  "cues": [ {"start": 0.0, "caption": "...", "lyrics": "[Instrumental]...", "seed": 11}, ... ],
  "outro": {"caption": "...", "seed": 99}
}
```

Cue boundaries come from the chapter timestamps; each cue's `duration` is its segment length plus
a few seconds of overlap for the crossfade.

The caption rules are all in [acestep-prompting.md](acestep-prompting.md); the critical one:

> **Ask for continuously dense but unobtrusive music — never "ambient", "sparse", "minimal" or
> "static".** Those make the planner schedule silence. Assert ongoing motion (*continuous,
> throughout, unbroken*), name drums and bass explicitly, and control softness through timbre and
> production words instead.

`lyrics` is `[Instrumental]` plus structure tags — the documented control surface for shaping an
instrumental's timeline.

### 2. Audio backend in `comfy_client.py`

Same three-phase shape as the image backends, so it reuses `_run_phases`, `_clone_branch_nodes`
and the resume-from-disk harvesting. New pieces: an audio patch spec in config, and harvesting
`.flac` instead of `.png`.

**Must include the repair + preview step between encode and sample:**

- rewrite any `audio_code` outside `[0, 64000)` to **35847** — ComfyUI's ACE sampler emits 2–4 bad
  codes per 600 on *every* seed; harmless on CUDA, fatal on MPS
- report the **35847 pad ratio** as a sparsity preview: **>15% predicts a gappy, short take** —
  re-roll the seed rather than pay for diffusion

**Generate one seed per cue and re-roll only failures.** Blanket 2–3× oversampling does not scale
here: encode is ~87% of the compute (152 s LM vs 23 s DiT per 120 s of audio) and the pad ratio is
only known *after* encode, so N candidate sets cost ~N× the whole run. With the dense caption style
takes landed at 1–4% pad, well under the 15% threshold, so most cues should pass first time — only
the failures pay for a second encode.

Number of generations = **one per cue, plus one for the outro**, all in a single batch (one model
load per phase regardless of count).

### 3. Cue stitching (ffmpeg)

One pass over the generated cues:

- **measure real duration first** — the requested length is a container the model fills as it
  likes; trailing digital silence is normal
- **cues**: trim each to its segment length, chain with `acrossfade` (3–4 s). Shared key/tempo
  makes these joins clean; do **not** attempt beat-matching, since tempo is not a symbolic
  guarantee even when requested
- **short cues**: if a take ends early, loop its stable interior with `acrossfade` to fill
- **outro**: appended after narration, fade-in at the head

Measure loop stability in **2 s windows**, not sub-beat — a 0.25 s window is tempo-confounded and
ranks fast music above slow regardless of quality.

### 4. Mixing into the video

**Ducking decides whether this sounds good.** `video_assembler.py` currently maps narration
straight through with `-i {audio}`. The bed needs an `ffmpeg -filter_complex` mix, ideally
`sidechaincompress` keyed off the voiceover, or at minimum a static bed around −18 to −22 dB with
fades. An unducked bed ruins the video regardless of how good the music is.

**No timestamp offset.** Dropping the opening sting means nothing is prepended, so
`aligned_timing.json`, scene cut-ins, ASS captions and chapter timestamps all stay valid
unchanged. The outro appends after narration and shifts nothing. This removes what was previously
the highest-risk part of the work.

### 5. Cache parity

The assemble fingerprint already covers `audio` / `segments` / `captions`; the music tracks must
join it so a re-run stays a no-op.

## Cost per video

~1.5 s of compute per second of music, plus ~5 min of model loading per batch — and the music
always totals the narration length, however many cues it is cut into.

| narration | cues | approx. generation |
| --- | --- | --- |
| 5 min | 2 | ~13 min |
| 10 min | 4 | ~20 min |
| 20 min | 8 | ~35 min |
| 30 min | 12 | ~50 min |

Against the ~9 h image run, this is minor at any length.

## Open questions

- **Is ~150 s per cue right?** It is a starting heuristic from film convention plus the model's
  30–180 s instrumental sweet spot, not a measured optimum. Adjust by ear after the first scored
  video.
- **Does mood-matching actually help retention?** Scene scoring is a craft convention, not a
  measured effect on this format. Worth A/B-ing a single-bed version against a scored one.
- **Reuse across videos?** A channel-wide key/tempo would make cues reusable between videos, at
  some cost in per-video distinctiveness.
