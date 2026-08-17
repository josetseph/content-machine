# ACE-Step 1.5 prompting guide

Distilled from the official docs — `docs/en/Tutorial.md` ("Ultimate Guide", written by ACE-Step's
developer Gong Junmin), `docs/en/INFERENCE.md`, and `docs/en/ace_step_musicians_guide.md` in
[ace-step/ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5) — plus ComfyUI's shipped
`audio_ace_step_1_5_split_4b` template.

Written to be the source for a future `music_planner.py` prompt.

## The architecture you are prompting

```
caption + lyrics + metadata → [5Hz LM planner] → semantic blueprint → [DiT executor] → audio
```

The **LM** infers metadata (BPM, key, duration) by chain-of-thought, **rewrites and expands your
caption**, and emits semantic codes carrying melody, orchestration and some timbre. The **DiT**
turns that plan into audio and decides final timbre, mixing and detail.

In ComfyUI, `generate_audio_codes` on `TextEncodeAceStepAudio1.5` is the LM on/off switch
(the docs call it `thinking`). On = better quality and automatic metadata; off = faster and you
supply the plan yourself.

The docs frame this as **"guiding an elephant"**: you steer, you do not command. The model is
explicitly *not* designed for one-click generation — it expects iterate-and-select. That matters
for us: budget for generating several takes and picking, not for nailing it first try.

## Caption (the `tags` field) — the single most important input

> "Caption is the most important factor affecting generated music."

**Format does not matter.** The docs are explicit that simple style words, comma-separated tags,
and full natural-language descriptions were all trained for, and *"text format doesn't
significantly affect model performance."* ComfyUI's own template uses prose. So ignore
third-party advice insisting on "5–12 comma-separated tags" — that is ACE-Step v1 lore, not 1.5.

### The nine dimensions

| Dimension | Examples |
| --- | --- |
| Style / genre | pop, rock, jazz, electronic, lo-fi, synthwave, classical |
| Emotion / atmosphere | melancholic, uplifting, dreamy, dark, nostalgic, intimate |
| Instruments | acoustic guitar, piano, synth pads, 808 drums, strings |
| Timbre texture | warm, bright, crisp, muddy, airy, punchy, lush, raw |
| Era reference | 80s synth-pop, 90s grunge, vintage soul, modern trap |
| Production style | lo-fi, hi-fi, live recording, studio-polished, bedroom pop |
| Vocal characteristics | female vocal, breathy, powerful, falsetto, choir |
| Speed / rhythm | slow tempo, mid-tempo, groovy, driving, laid-back |
| Structure hints | building intro, catchy chorus, fade-out ending |

### The seven principles (verbatim intent)

1. **Specific beats vague.** "sad piano ballad with female breathy vocal" > "a sad song".
2. **Combine multiple dimensions** — style + emotion + instruments + timbre anchors the result;
   one dimension alone leaves too much room.
3. **Use references** — "in the style of 80s synthwave" conveys a lot cheaply.
4. **Texture words work** — warm / crisp / airy / punchy genuinely move mixing and timbre.
5. **Don't chase a perfect description.** Caption is a starting point, not an endpoint.
6. **Granularity determines freedom.** More detail = more constraint; less detail = more
   randomness. Choose deliberately.
7. **Avoid conflicting words.** The model fuses conflicts badly, and *"when `thinking` mode is
   enabled, LM has weaker caption generalization than DiT"* — so contradictions hurt more with
   the LM on. Two documented fixes:
   - **Repetition reinforcement** — repeat the element you want dominant.
   - **Conflict → evolution** — convert a style clash into a *temporal* sequence: "starts with
     soft strings, middle becomes noisy metal, ends in hip-hop". Give it an order rather than a
     blend.

## Lyrics — the temporal script (works for instrumentals too)

Lyrics is **not** just words. It is the time-axis controller: structure tags, vocal style hints,
instrumental sections and energy changes. This is the field that shapes *how the piece unfolds*.

**For instrumental, use `[Instrumental]`** — the docs specify this explicitly rather than leaving
the field empty.

**And this is the important one for us:** you can shape an instrumental's timeline with structure
tags alone —

```
[Intro - ambient]

[Main Theme - piano]

[Climax - powerful]

[Outro - fade out]
```

That is direct control over the temporal envelope of an instrumental, which is exactly what the
one-song intro/bed/outro plan needs.

### Structure tags

| Category | Tags |
| --- | --- |
| Basic | `[Intro]` `[Verse]` `[Pre-Chorus]` `[Chorus]` `[Bridge]` `[Outro]` |
| Dynamic | `[Build]` `[Drop]` `[Breakdown]` |
| Instrumental | `[Instrumental]` `[Guitar Solo]` `[Piano Interlude]` |
| Special | `[Fade Out]` `[Silence]` |
| Energy | `[high energy]` `[low energy]` `[building energy]` `[melancholic]` `[dreamy]` |

Combine with a hyphen for finer control — `[Chorus - anthemic]` — but **do not stack**:

```
❌ [Chorus - anthemic - stacked harmonies - high energy - powerful - epic]
✅ [Chorus - anthemic]
```

Stacking risks the model *singing the tag text*, and confuses it. Keep tags terse; put the rich
description in the caption.

### Caption ↔ lyrics consistency is mandatory

> "Models are not good at resolving conflicts."

```
❌ caption: "violin solo, classical, intimate chamber music"
   lyrics:  [Guitar Solo - electric - distorted]

✅ caption: "violin solo, classical, intimate chamber music"
   lyrics:  [Violin Solo - expressive]
```

Check instruments ↔ instrumental tags, emotion ↔ energy tags, vocal description ↔ vocal tags.
Caption is the "overall setting", lyrics the "shot script" — same story.

## Parameters, mapped to the ComfyUI node

`TextEncodeAceStepAudio1.5` exposes the LM parameters; the sampler side lives on `KSampler` and
`ModelSamplingAuraFlow`.

| ComfyUI input | Docs name | Default | Notes |
| --- | --- | --- | --- |
| `generate_audio_codes` | `thinking` | true | LM planner on/off |
| `cfg_scale` | `lm_cfg_scale` | 2.0 | LM prompt adherence |
| `temperature` | `lm_temperature` | 0.85 | **0.7–0.85 for consistency, 0.9–1.1 for diversity** |
| `top_p` / `top_k` | `lm_top_p` / `lm_top_k` | 0.9 / 0 | 0 disables top-k |
| `bpm` `keyscale` `timesignature` `language` `duration` | metadata | — | LM infers these when `thinking` is on |
| KSampler `steps` | `inference_steps` | **8** for turbo | Base uses 32–100 |
| KSampler `cfg` | `guidance_scale` | 1.0 here | **CFG only works on the Base model** — turbo ignores it, so leave at 1 |
| `ModelSamplingAuraFlow.shift` | `shift` | 3.0 in template | see below |

### `shift` is the interesting knob

- **Larger shift** → more effort on early denoising → **stronger semantics, clearer overall
  framework**
- **Smaller shift** → even step distribution → **more detail**, but detail can be noise

"Draw the outline first, then fill in" vs "draw and fix simultaneously". The default `turbo` was
jointly distilled on shift 1, 2 and 3, so all three are in-distribution.

Notably, the docs describe the `turbo-shift3` *variant* as "clearer, richer timbre, but may sound
dry, **minimal orchestration**" — minimal orchestration is a feature, not a bug, for a bed under
narration. Worth testing shift 3 vs 1 for that reason.

### Duration

- **Instrumental: 30–180 s works well** ← our 120 s request sits in the sweet spot
- Short clips: 10–20 s minimum
- Long form: up to 600 s

### Tuning discipline

> "We recommend fixing random factors when tuning."

Randomness and parameter effects are comparable in magnitude. **Fix the seed while tuning**, or
you cannot tell whether a change came from the parameter or the dice. Two seeds are in play — the
LM's sampling and the DiT's initial noise.

## ⚠️ ComfyUI bug: the LM emits out-of-range audio codes, and MPS makes it fatal

Hit on 2026-08-17. **Not a prompting problem** — nothing in the caption or lyrics influences it.

Sampling crashes the DiT with:

```
torch.AcceleratorError: index -13795 is out of bounds for dimension with size 64000
```

### Mechanism

From `comfy/text_encoders/ace15.py`:

```python
audio_start_id = 151669      # audio codes occupy 151669..215669 (= 64000)
...
cfg_logits[:, :audio_start_id] = remove_logit_value    # mask out non-audio tokens
cfg_logits[:, audio_end_id:]  = remove_logit_value
...
output_audio_codes.append(token - audio_start_id)      # negative when a masked token slips through
```

Non-audio tokens are masked to `finfo.min`, but the sampler occasionally selects one anyway — a
numerical edge case in the masked softmax. The offending codes trace back to ordinary Qwen text
tokens (`-66259 → 85410`, `-140452 → 11217`), confirming they have nothing to do with music.

**Why it is MPS-specific in practice:** a negative embedding index silently wraps on CUDA but
raises on MPS. The same corrupt codes are almost certainly present in runs that appear to succeed
on other hardware.

Rate observed: **2–3 bad codes per 600** (a 120 s track at 5 Hz), on every seed tried.

### Fix: repair, don't re-roll

Replace any out-of-range code with **35847** — the model's own pad/silence constant, used at
`comfy/ldm/ace/ace_step15.py:1097` to pad short code sequences. Two or three substitutions out of
600 are musically negligible, and re-rolling seeds does not help because every seed is affected.

Do this on the saved conditioning between the encode and sample phases; no need to re-encode.

### 35847 runs are NOT degeneration

An earlier draft of this doc called long runs of a repeated token "degeneration" and proposed
rejecting plans on that basis. **That was wrong.** 35847 is the "nothing happening" code, so long
runs of it are exactly what an ambient piece should produce. A validator rejecting them would
throw away good plans.

Its frequency is instead a useful **cheap preview of how busy a take will be**, available before
any diffusion cost:

| pad ratio | meaning |
| --- | --- |
| high (≈65%) | very sparse, may come out near-empty |
| mid (≈35%) | moderate activity |
| low (≈10%) | busy, dense arrangement |

### Validate before paying for diffusion

Check the conditioning's `audio_codes` after encode:

- any value `< 0` or `>= 64000` → **repair to 35847** (do not discard the take)
- report the 35847 ratio as a sparsity preview

Both are instant, and turn a mid-diffusion crash into a repaired plan.

## ⚠️ Controlled test result: do NOT ask for "ambient" if you want a bed

Three purpose-written ambient-bed captions (seeds 101/202/303, 120 s) measured against the
template's rock demo. Stable-region search restricted to real content,
excluding trailing pad.

| take | caption | content | longest 6 dB stable | std | mid-piece gaps |
| --- | --- | --- | --- | --- | --- |
| rock demo | dense rock, bpm 190 | 113.8 s | **31.0 s** | **5.18 dB** | **1** |
| bed2 (9% pad) | ambient underscore | 108.8 s | 3.2 s | 10.55 dB | 15 |
| bed0 (66% pad) | ambient underscore | 38.0 s | 3.0 s | 11.10 dB | 7 |
| bed1 (34% pad) | ambient underscore | 77.8 s | **0.0 s** | 10.30 dB | **19** |

**Every purpose-written ambient bed is dramatically worse than the accidental rock track.**

### Why

The pad code 35847 means **"nothing happening"**, and the DiT renders it as *actual near-silence*
— not as a sustained quiet texture. So asking for ambient / calm / sparse / minimal makes the LM
plan silence, and the output arrives full of holes.

The pad ratio predicts this before any diffusion spend, and the correlation is clean:

| pad ratio | content produced (of 120 s requested) |
| --- | --- |
| 66% | 38 s |
| 34% | 78 s |
| 9% | 109 s |

More "nothing" in the plan → less music, and an earlier finish. **Treat a pad ratio above ~15% as
a reject signal** and re-roll the seed; it costs nothing to check.

### The rule for narration beds — CONFIRMED

**Ask for continuously dense but unobtrusive music — not ambient.** Keep the *density* that makes
a track loopable and change only the *timbre*.

Tested with a lo-fi hip-hop caption (3 seeds, bpm 80, same D minor, 120 s). Every phrase asserted
ongoing motion — *continuous, throughout, running the whole track, unbroken* — and named drums and
bass explicitly. Result:

| | pad ratio | content | mid-piece gaps | opening |
| --- | --- | --- | --- | --- |
| ambient captions | 9–66% | 38 / 78 / 109 s | 7 / 19 / 15 | fade-in |
| **lo-fi captions** | **1–4%** | **110 / 116 / 118 s** | **3 / 1 / 0** | 2 of 3 **immediate** |

An ~18× reduction in pad codes, near-full-length output, gaps almost eliminated — and two of three
now start at full presence instead of fading in, which also solves the 3 s sting problem that had
failed on every previous take.

### ⚠️ Measure loop stability at BAR level, not sub-beat

A 0.25 s analysis window is tempo-confounded and will rank fast music above slow music regardless
of quality. At 80 bpm a beat is 0.75 s, so 0.25 s windows land *inside* individual drum hits and
the envelope swings wildly; at 190 bpm (0.32 s/beat) the same window averages across beats. That
artifact made a rock demo look 10× more stable than better beds.

Measure the envelope in **2 s windows** — a bar or so, the timescale a listener judges steadiness
on. Re-measuring the same files:

| take | loop6 @0.25 s (confounded) | loop6 @2 s (bar level) | std @2 s |
| --- | --- | --- | --- |
| **lofi2** (seed 33) | 1.8 s | **116.0 s** | **1.87 dB** |
| lofi0 | 2.2 s | 70.0 s | 5.18 dB |
| lofi1 | 3.8 s | 58.0 s | 5.02 dB |
| rock demo | 31.0 s | 42.0 s | 4.32 dB |
| ambient bed2 | 3.2 s | 12.0 s | 7.87 dB |

All three lo-fi takes beat the rock demo at bar level; the ambient takes stay far behind. The sub-beat metric had the ranking almost exactly backwards.

### Current best bed: `lofi2` (seed 33)

118.2 s of content, **zero mid-piece gaps**, stable within 6 dB across **116 s**, bar-level std
**1.87 dB**, and an immediate start (−22.4 dB, no fade-in). Spectral balance suits narration:
sub/bass +29.2 dB, voice band (300–3400 Hz) +7.6 dB, presence −2.4 dB — energy sits well below
the speech band, and ducking handles the rest.

Its 1% pad ratio was the lowest of the batch and predicted the win before diffusion ran.

## What this means for the narration bed

Concrete choices for a `music_planner.py`, all traceable to the docs above:

- **`lyrics = "[Instrumental]"`**, not empty.
- Shape the timeline with instrumental structure tags rather than trying to describe staticness in
  prose. Prose arguing for "no dynamics" does not work; structure tags are the documented
  control surface.
- Caption should combine ≥4 dimensions and lean on **texture words** (warm, airy, soft) and
  **production style** (lo-fi, intimate) — these move mixing, which is what keeps a bed out of the
  vocal range.
- **Never write a conflict.** "static but evolving", "energetic yet calm" — the docs say the model
  fuses these badly, especially with the LM on.
- `temperature` 0.7 and a fixed seed for a reproducible bed; raise it only when hunting variants.
- 30–180 s duration; generate several takes and select, because the model is explicitly built for
  iterate-and-select rather than one-shot.

## Sources

- [ACE-Step 1.5 — Tutorial.md ("Ultimate Guide")](https://github.com/ace-step/ACE-Step-1.5/blob/main/docs/en/Tutorial.md)
- [ACE-Step 1.5 — INFERENCE.md](https://github.com/ace-step/ACE-Step-1.5/blob/main/docs/en/INFERENCE.md)
- [ACE-Step 1.5 — Musician's Guide](https://github.com/ace-step/ACE-Step-1.5/blob/main/docs/en/ace_step_musicians_guide.md)
- [ComfyUI ACE-Step native example](https://docs.comfy.org/tutorials/audio/ace-step/ace-step-v1)
- [deAPI — ACE-Step 1.5 prompting guide](https://deapi.ai/blog/ace-step-1-5-prompting-guide-how-to-write-tags-structure-lyrics-and-generate-better-music)
- [Ambience AI — ACE-Step prompt guide](https://www.ambienceai.com/tutorials/ace-step-music-prompting-guide)
