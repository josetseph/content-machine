> **Retired.** This describes the LTX-2.5 image-to-video flow, which was removed. The live pipeline is MiniMax H3 reference-to-video — no stills, no first frame, plates as identity. See `shot-prompting.md`. Kept for the measurements.

# Stills to motion — LTX-2.5 image-to-video

**Model: LTX-2.5-Distilled-Q4_K_M** via ComfyUI 0.33.0, image-to-video, on an M3 with 24 GB.
Every figure below was measured on that machine. Run-to-run variance across three full clips was
1.4%, so treat differences under 10% as inconclusive.

Status: **built and run end to end.** One complete 44-second video, 15 clips, landscape profile.

## Measured on the first full run

15 clips / 44 s of finished video at 1280×704, `anime-cel`, 24 fps. Total wall-clock **9h 00m**,
against a 9.8 h prediction from the per-clip figures below — the estimate held.

| Phase | Measured | Per clip | Note |
| --- | --- | --- | --- |
| text | **24m 48s** | 1.6 min | 16 prompts (15 + shared negative), one Gemma load |
| sample | **7h 11m** | **28.4 min** | 80% of the run |
| decode | **1h 18m** | 5.2 min | tiled, no transformer resident |
| music + mix + assemble | ~20 min | — | includes demuxing and placing 15 foley tracks |

Clips averaged 2.9 s rather than 5 s, which is why per-clip times sit below the 5-second
measurements in the next section. Stills (a separate stage) were **10.5 min each**, 2.8 h for 16 —
worth knowing before deciding to render a second profile.

### What it showed

* **The mechanism works.** Frame counts land exactly (`clip_0002` = 113 frames, as planned), foley
  is present and in sync, and the latent hand-off between phases is intact.
* **Identity drifts on crowds, not on principals.** Over 4.7 s a distinct silhouette held perfectly
  — pose, markings, linework. A dense cluster of near-identical background characters degraded into
  mush. This is the `motion:` rating in `styles/` showing up exactly where predicted: flat cel colour
  gives diffusion nothing to hide warping behind, and a crowd is the worst case for it.
* **Characters swap actions between scenes.** Distinct from the drift above — a scene shows the wrong
  character performing another's action. That is a *scene planning* problem (still prompts), not a
  motion one, since the still is what the clip starts from. Open.
* **Audio must be normalized at the mux.** Qwen3-TTS emits 24 kHz mono and it propagated untouched
  into the final AAC. That is legal but plenty of players decode sub-32 kHz mono as *silence*, which
  presents as "the video has no sound" with a perfectly healthy mix behind it. `AUDIO_ARGS` in
  `video_assembler` now forces 48 kHz stereo, and the mux cache key includes the format so a re-run
  actually re-muxes.

## Where it slots in

Nothing here is a new pipeline. The assembler already writes `clips/<motion_mode>/segment_NNNN.mp4`
and stitches them; today those segments come from `_hold_image`. The whole integration is producing
the same segments from LTX clips instead, for every beat.

| | `motion_mode: scene` | `motion_mode: motion` |
| --- | --- | --- |
| every beat | holds its still | plays its generated clip |
| `_hold_image` | the design | failure recovery only |
| extra stages | — | `plan-motion`, `generate-clips` |

The still is the clip's **first frame**, so the scene planner keeps forbidding motion in still
prompts: a still that describes movement renders mid-stride and makes a bad first frame.

## What the measurements settled

Measured on one 5-second clip at 1280×704:

| Stage | Time | Share |
| --- | --- | --- |
| sampling — both passes | 33.5 min | 68% |
| VAE decode + mux | 13.7 min | 28% |
| model loading | 3.8 min | 8% |
| **full clip, as configured** | **49.5 min** | — |
| with decode tiling fix | 47.3 min | −4.5% |
| with phase batching (18 clips) | **39.3 min** | −17% |

| Question | Answer | Evidence |
| --- | --- | --- |
| I2V or T2V? | **I2V** | 35.8 vs 43.2 min — and T2V discards the character sheets, `style.yaml` and every approved composition |
| Clip length? | **5 s ceiling** | 8 s OOMs |
| Phase batching? | **Yes** | −59% on the text phase |
| Decode tiling? | **1024/32/64/8** | −24.6% on decode |
| Keep narration? | **Yes** — it is the clock | cue resolution |
| LTX audio? | **Keep, demuxed** | sub-frame sync |
| Mid-graph unloading? | **No** | 49.5 min either way; macOS pages the idle encoder out |

### The 5-second ceiling is hard

PyTorch's MPS allocator caps a single allocation at **17.76 GiB**. At 193 frames the second pass
asks for more and raises. Disabling the cap lets it finish, but at **9.7 min** per second of output
against **7.2** at 5 seconds — longer clips become *worse*, not just slower. Below the ceiling
sampling is sublinear; above it, swap dominates. A 5-second clip sits exactly on the boundary.

`video.motion.max_seconds: 5.0` and `scene_planner.max_hold_sec: 5.0` are the same number for that
reason. `max_hold_sec` is a **ceiling with no floor**: each clip is generated at the length its cue
window actually needs (`cue_timing.motion_frame_count`), so nothing is padded and nothing freezes.

Frame counts must satisfy `n % 8 == 1` — 49f (2 s), 73f (3 s), 97f (4 s), 121f (5 s) at 24 fps.
Windows round **up** to the next valid length: the leftover is at most a third of a second either
way, and the assembler trims an over-long clip invisibly at the cut, where padding a short one
would freeze a frame on screen. The one remaining freeze case is a beat the cue splitter could not
break below five seconds; `_encode_clip` clones its last frame rather than going black.

### Short clips cost more per frame

Measured pass-1 cost per frame rises as clips shorten — **5.43 s** at 241 frames, **6.11** at 193,
**7.28** at 121. Finished video is a fixed frame count either way, so a densely-cut edit of many
short clips runs roughly **15–20%** above a sparser one for the same duration. That is the accepted
price of letting the edit decide, rather than a floor forcing beats to merge. The trend is measured
going up from 121 frames and **extrapolated** going down; sub-121 lengths are unmeasured.

## The phase split

`video_client.py` mirrors `comfy_client._run_phases` and `music_client`: each heavy model loads
once per phase instead of once per clip.

| Phase | Loads | Writes |
| --- | --- | --- |
| `ltx_text.json` | `CLIPLoader` Gemma (**14.6 GB**) | one conditioning per clip + one shared negative |
| `ltx_sample.json` | `UnetLoaderGGUF` + upsampler + video VAE + audio VAE | video and audio latents |
| `ltx_decode.json` | video VAE + audio VAE | mp4 with picture and foley |

Confirmed on LTX: one load at **2.96 min**, then five encodes; three chained samplers shared one
`UnetLoaderGGUF` with no allocator failure.

Keep ComfyUI's `--cache-none`. It frees each latent as it is saved, which is what stops long
sampler chains accumulating toward the ceiling.

### Why three phases and not four

The original plan had a fourth phase encoding start frames to latents. **It cannot work with the
save/load nodes this pipeline has.**

* `LTXVImgToVideoInplace` returns `{"samples", "noise_mask"}`. The mask is *what makes it
  image-to-video*: it marks the first frames as given rather than noise.
* The joint AV latent is a `comfy.nested_tensor.NestedTensor`.
* `SaveLatentAtomic` writes `samples["samples"]` and nothing else, and `LoadLatentUpload` returns
  `{"samples": …}`.

So a saved encode latent would come back mask-free and un-nested, and every clip would quietly
ignore its start frame — a failure that costs 40 minutes per clip to notice. The encode is folded
into the sample phase instead, at the cost of one single-frame VAE encode per clip; the video VAE
is already loaded there for the upsampler and for the second pass, which needs the same
preprocessed still anyway.

The latents that **do** cross a phase boundary are the two plain tensors out of the final
`LTXVSeparateAVLatent`. Those round-trip exactly: `downscale_ratio_spacial` is only read by
samplers (and popped from their output), and `LTXVAudioVAEDecode` reads nothing but `samples`.
`test_workflow_json.py` asserts both saves come from a Separate node, so a future edit cannot
reintroduce the bug by wiring a Concat into a save.

### Resume

Sampling was **7h11m of a 9h run**. Losing that because the decode phase failed is unacceptable, so
resume is per *artifact*, not per run:

* every conditioning and latent is harvested into `{project}/comfy/motion/<profile>/` and stamped
  with the signature it was made from; the finished clip is stamped the same way in
  `motion/<profile>/`;
* a conditioning depends only on its prompt, a latent on prompt + still + frames + seed + size +
  strength, so a re-run re-derives exactly what changed and no more;
* Comfy scratch is snapshotted at phase start (`_PhaseArtifacts`), because ComfyUI appends a counter
  rather than overwriting — resolving by "newest" alone would decode a failed run's latent into the
  wrong clip.

**This was got wrong first time round.** The pending set was read from the finished mp4s alone, so a
decode-phase crash would have re-sampled every clip — seven hours thrown away to redo a
ninety-minute phase. Protect the expensive phase directly, not by proxy.

## Text-to-video: the prompt as the whole shot

`video.motion.source` selects where a clip starts from:

| | `image` | `text` |
| --- | --- | --- |
| first frame | that beat's still | nothing — the prompt describes it |
| scene stills | required (10.5 min each) | skipped entirely |
| who is where | the still decided | `blocking` on the beat |
| style | carried by the still's pixels | `style.yaml`'s `medium`, or it renders 3D CGI |
| cost, 44 s video | 11.7 h | **8.3 h** |

Measured head to head at 49 frames: image-first **24.5 min/clip** (n=5), text-only **22.5** (n=4).
The "21% slower" figure from the earlier evaluation does not reproduce at our clip lengths —
plausibly because image-first pays for two VAE encodes of the start frame that text-only skips. Read
it as *no penalty*, not as a reliable win; the saving is the stills stage, near enough whole.

The graph is the same sampler with the start-frame chain removed: drop `LoadImage`,
`ResizeImageMaskNode`, `LTXVPreprocess` and both `LTXVImgToVideoInplace` nodes, then wire the empty
latent and the upsampler output straight into the AV concat. `test_video_client.py` asserts the two
graphs agree node-for-node on everything else, so they cannot drift into two pipelines.

### Style must name the medium, not the genre

**The single most expensive finding here.** All four clips of the first text-only test rendered as
3D CGI, ignoring a `style.yaml` that asked for "vibrant cel-shaded anime art" — including a 65-word
caption with the style sitting prominently in it. Three arms at a fixed seed found the cause:

| arm | change | result |
| --- | --- | --- |
| 1 | negative prompt swapped, prompt byte-identical | **still 3D** |
| 2 | style declared first, medium-anchored | **2D cel recovered** |
| 3 | as arm 2 but a 94-word caption | 2D, staging degraded |

The negative was not the cause. What fixed it was saying what the picture physically **is** — "2D
hand-drawn cel animation, painted by hand and photographed on film" — because a genre name never
tells a video model the image is drawn. Every template in `styles/` therefore carries a `medium:`
field, and it has to be per-style: the four `photoreal` templates are the ones rated `motion: good`,
and a blanket "2D hand-drawn" clause would wreck exactly those.

Arm 3 also settles the prompt-length question: the short caption held the style but lost the
staging, so the long blocked document earns its length.

### Blocking is what stops the character swaps

With no still, the prompt places the figures. Each beat carries a `blocking` list — handle,
character, screen position, depth plane, body facing, gaze, physical anchor — and the action refers
to figures by **handle**, never by name alone. A letter is bound to a position the model can see; a
name is bound to nothing.

Positions and depths come from a closed vocabulary and are validated, because blocking is only worth
having if it can be checked. Proximity words (`near`, `beside`, `around`) are rejected outright:
they cannot place a figure. Adapted from Higgsfield's staging method — their map-image layer needs
multi-reference and does not transfer, but the text discipline underneath it does.

The negative prompt is a **duplicate guard, not a style lever**: arm 1 measured it as having no
visible effect on the look, so it names a second copy of each staged character and leaves the style
to the medium.

### What text-to-video costs you

No cheap review gate. With stills you could look at fifteen pictures and re-roll a bad one for ten
minutes before committing seven hours. Here the first thing you see costs half an hour, so
`generate-clips --preview` renders a **spread sample** of beats (`video.motion.preview_beats`,
default 3) — spread rather than the first N, because consecutive beats share a location and cast and
would answer the same question three times. Previewing *every* beat costs 85% of the run and is not
a gate.

Coarse identity holds across independent clips — same silhouette, palette and proportions. The
**fine identity anchor does not**: the stork's heart-shaped throat patch appeared in one clip, on the
flank rather than the throat, and was absent from another. Good enough for one stork; an open
question for two similar characters. The fix is image references, which this hardware cannot run.

## Audio

LTX samples foley jointly with the picture, so it lands sub-frame accurate — better placement than
tag-matched library hits, at no extra cost. **That is why there is no SFX library in this
pipeline.**

Baked-in audio you cannot level is the real objection to it, so `music_mixer.build_sfx_bed` demuxes
each clip's track, places it at its beat's cut-in, and sums it with the music *before* the
`sidechaincompress` that ducks under narration. One compressor, three sources, every level in
config (`music.sfx_gain_db`).

Two prompting rules from the LTX docs are load-bearing and non-obvious:

1. name the continuous ambient bed **and** the effects tied to the action, or the model invents its
   own;
2. always say **"no music"**, or LTX scores the scene against the ACE-Step bed that is about to be
   mixed under it. `MotionBeat.prompt` appends it rather than trusting the LLM, so the rule applies
   to plans already on disk.

## Profiles

One pipeline, two shapes of video, both first-class and chosen per run (`--profile`, stored in the
project's `profile.txt`). They differ only in resolution, aspect, target duration, caption size,
end card on/off and upload metadata — all config, merged into `video`/`thumbnail` by
`profiles.apply_profile_overlay` so nothing downstream learns that profiles exist.

The one part that **is not** config is composition: a 16:9 frame cropped to 9:16 loses its subject.
Each profile carries a `framing` clause that `prompt_builder` appends to every still prompt, so
switching shape does not mean replanning scenes.

`motion_resolution` must divide by 64 on both axes — pass 1 samples at half size and the upsampler
doubles it, so an odd dimension silently renders a size the profile did not promise. Validated when
the profile loads.

## The budget you are committing to

| | |
| --- | --- |
| clip length | 2–5 s |
| per clip, tuned | **39.3 min** |
| 90-second Short | **~11.8 h** |
| 5-minute chapter | **~39 h** |

An overnight run buys a Short. A chapter does not fit in a night, which is the strongest argument
for keeping videos short — and it matches what the retention data already says, since nothing in
the catalogue holds attention past about 1:40 regardless of length.

**The remote-GPU seam already exists.** `comfyui.host` and `port` are config and `comfy_client`
builds every call off `base_url`, so pointing at a rented GPU is a two-line change — same graphs.
It also unlocks the cost curve this machine cannot reach: below the memory ceiling, longer clips
are cheaper per second, so 10-second clips would run ~25% more efficiently than 5-second ones.

## Style matters more than usual

`styles/` records a `motion:` field per template. The `graphic` family is all **poor** — flat colour
and clean linework give diffusion nothing to hide warping behind. All four `photoreal` styles are
**good**. Do not pair a motion build with a flat vector style.

## Deliberately not built

| | Why |
| --- | --- |
| multi-shot clips | need 385–961 frames; 193 already fails. Not viable locally at any speed. |
| ~~text-to-video~~ | **Built.** The 21% did not reproduce, and the comparison ignored the stills stage it deletes — see above. Character sheets are text and carry over; what is genuinely lost is the pixel-exact identity and the cheap review gate. |
| SFX library | LTX's own audio is sub-frame synced and free |
| mid-graph unloading | tested: 49.5 min either way. Batching pays; unloading does not. |
| watermark override | at 121 frames the cap never binds. A fast failure beats a silent 3× slowdown inside an 11-hour phase. |
| Ken Burns | rejected on preference. Noted so nobody re-proposes it. |
