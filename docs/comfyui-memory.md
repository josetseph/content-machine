# ComfyUI model residency on Apple Silicon — investigation

**Outcome: no fix needed. No code changed.** This is a record of a wrong diagnosis and the
measurement that overturned it, kept so nobody re-derives it from the same misleading log lines.

## The question

The three image workflows deliberately separate the heavy models so they never need to be
resident at once:

| workflow | loads | size (observed) |
| --- | --- | --- |
| `krea2_clip.json` | `CLIPLoader` → `CLIPTextEncode` → `SaveConditioning` | `Krea2TEModel_` **4999 MB** |
| `krea2_diffusion.json` | `UnetLoaderGGUF` → `KSampler` → `SaveLatent` | `Krea2` **8840 MB** |
| `krea2_vae.json` | `VAELoader` → `VAEDecode` → `SaveImage` | small |

None contains an unload node, and `comfy_client.py` only ever posts to `/prompt`. An image run
showed wild per-sample variance on an identical 8-step workload — a ~55 s/it baseline against
multi-hour outliers — alongside repeated `0 models unloaded.` log lines. The hypothesis was that
the ~5 GB text encoder stayed resident through the diffusion phase and the machine swapped.

## What is true

Both code-level facts check out:

```python
# free_memory() — a model is unloaded only when it is short of memory
memory_to_free = 0 if device is None else memory_required - get_free_memory(device)
if memory_to_free > 0 and current_loaded_models[i].model_unload(memory_to_free):

# get_free_memory() — on MPS, "free VRAM" is macOS available memory
if hasattr(dev, 'type') and (dev.type == 'cpu' or dev.type == 'mps'):
    mem_free_total = psutil.virtual_memory().available
```

macOS `available` counts pages it can reclaim by compressing or swapping, so it stays high
exactly when the machine is under real pressure. On CUDA this path reads
`torch.cuda.mem_get_info`, a true physical figure.

## What is false

**ComfyUI already frees models at prompt boundaries.** Measured across the encode → sample
transition of an audio-model run, sampling `vram_free` every 30 s:

```
01:26:33  free =  2.81 GiB    <- mid-prompt, 8.7 GB model resident
01:27:07  free = 11.11 GiB    <- prompt completed: +8.3 GiB released unaided
01:27:09  POST /free          -> 11.11 -> 11.11 GiB  (+0 MB)
```

A second run showed the same signature (3.5 → 13.5 GiB, `/free` then reclaiming nothing), and
tightening the completion poll from 5 s to 1 s did not change it. ComfyUI's worker runs
`gc.collect()` + `soft_empty_cache()` immediately after each prompt, and that is enough.

**Where the misreading came from:** the `0 models unloaded.` lines appear **mid-prompt**, between
KSampler runs *inside* the single diffusion prompt — not at the boundary between the CLIP prompt
and the diffusion prompt. They show `free_memory()` declining to evict during a prompt. They
never showed the text encoder surviving into the next one.

`POST /free {"unload_models": true, "free_memory": true}` does work as documented (the queue flag
is consumed by the worker loop, and `set_flag` notifies its condvar so an idle worker wakes
immediately) — it is simply redundant here. The `free_models()` / `_free_between_phases()` code
written against this hypothesis has been removed.

## So what causes the image slowdowns?

Not resident text encoders. The likelier explanation is ordinary macOS memory pressure: an
8.8 GB Krea2 model plus 1080p latents on a 24 GB machine that was carrying **14–22 GB of swap
throughout**, most of it from processes unrelated to ComfyUI. Free memory sat at 29–52% for
entire runs.

If those spikes are worth chasing, look at total machine load before looking at ComfyUI.

## A caveat on the timings in those logs

The per-sample tqdm bars are **not trustworthy**. One image run reported
`Prompt executed in 09:40:34` while its individual bars sum to roughly 15 h. An audio run's AR
bar claimed `[5:56:49, 14.26s/it]` inside a prompt that finished in `04:36:49`. ComfyUI reuses
tqdm instances across a batch and the elapsed field accumulates.

Measure with the `Prompt executed in` line per phase, and watch Activity Monitor's swap. Both
were reliable; the bars were not.

## What the phase split is still good for

Splitting a model's stages across separate prompts remains useful for **resume granularity** —
a crashed VAE phase does not re-run diffusion — which is what `ModelPhaseSync` was built for and
why the pipeline caches `conditionings/` and `latents/` per project. That value is unaffected by
any of the above. It is only the *memory* rationale that did not survive contact with a
measurement.
