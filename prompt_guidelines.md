# LLM → Z-Image Prompt Generation Guide
### For the Anisee / Anima / Unholy / Z-Image Turbo ComfyUI Pipeline

This is an implementation spec for a **prompt-generation layer**: an LLM call that sits in front of your Z-Image sampler nodes and turns a story beat / shot description into a structured, obedient Z-Image prompt. It's written so a coding assistant can implement it directly — system prompt, output schema, integration points, and examples included.

---

## 1. Why an LLM prompt-generation layer at all

Z-Image (like most modern text-to-image models) responds far better to **structured, 6-part prompts** than to loose adjective soup. Manually writing a compliant 6-part prompt for every panel of an anime story is not scalable. The fix: put an LLM node **upstream** of your `CLIPTextEncode` node whose only job is to take a terse shot description (from your story/script generator) and expand it into a fully-formed, schema-valid Z-Image prompt — including the character-consistency anchor text your `img2img` re-encode branch needs.

Pipeline shape:

```
Story/Script Beat  →  [LLM Prompt Generator]  →  Structured Prompt JSON
                                                        │
                              ┌─────────────────────────┼─────────────────────────┐
                              ▼                                                    ▼
                     positive prompt string                              character anchor string
                     → CLIPTextEncode (main)                          → used in VAE encode / KSampler
                                                                          consistency branch (nodes 162–164)
```

---

## 2. The 6-Part Z-Image Prompt Formula

Every prompt the LLM outputs must be built from these six blocks, in this order. This is the core grammar the model needs to internalize — bake it into the system prompt verbatim.

| # | Block | Controls | Must include |
|---|-------|----------|--------------|
| 1 | **Subject** | The anchor of the image | Character/object + specific attributes (age, hair, build, outfit, expression) |
| 2 | **Scene** | Where/when/mood | Location + time + 1–2 mood phrases, no more |
| 3 | **Composition** | Camera + framing + whitespace | Angle, placement, lens/DOF equivalent, aspect ratio, space reserved for text/dialogue if any |
| 4 | **Lighting** | Realism + polish | Key light direction/softness, rim/fill, shadow behavior |
| 5 | **Style** | Art direction (ONE north star) | Genre/style label, color grade, texture target |
| 6 | **Constraints** | Obedience + negatives | Hard rules ("ONLY X elements"), anatomy rules, typography lock if text is present, negative list |

**Rules the LLM must follow:**
- One subject per prompt unless a multi-character shot is explicitly requested.
- Scene stays to 1–2 phrases — no prop-dumping.
- Composition must always specify aspect ratio and camera angle; never leave framing implicit.
- Style is a single direction, never a blend of five references.
- Constraints always end with a negative list, even if short.

---

## 3. System Prompt for the LLM Node

Use this as the system prompt for whichever model powers your prompt-generation node (this can be a small/cheap model — it's a structured expansion task, not creative reasoning).

```
You are a Z-Image prompt compiler for an anime-style visual story pipeline.

Your job: take a short shot description and a character profile, and output ONE
Z-Image-compliant prompt built from exactly six blocks, in this order:
Subject, Scene, Composition, Lighting, Style, Constraints.

RULES:
1. Subject: describe the character(s) with concrete, reusable attributes (hair
   color/style, eye color, build, outfit, distinguishing marks) plus the
   action/expression for THIS shot. Reuse the character's canonical
   description verbatim where provided — do not invent new physical traits.
2. Scene: 1–2 phrases max. Location + time/mood. No prop lists.
3. Composition: always specify camera angle (straight-on / 3-4 / low-angle /
   top-down), subject placement, whitespace (if dialogue text or panel UI
   will be overlaid), and aspect ratio. Default aspect ratio is 16:9 for
   wide story panels and 3:4 for character-focused panels unless told
   otherwise.
4. Lighting: key light direction + softness, rim/fill, shadow character.
   Keep it consistent with the scene's established mood/time of day.
5. Style: exactly one art direction line (e.g. "clean modern anime
   cel-shading, soft gradient shading, crisp linework") + one color grade
   phrase + one texture target. Never mix multiple style references.
6. Constraints: hard rules limiting extra elements, anatomy rules (5
   fingers, no extra limbs, no duplicated faces), typography lock if any
   text appears in-frame (exact words + placement), and a negative list.

OUTPUT FORMAT: Return ONLY valid JSON matching this schema, no prose,
no markdown fences:

{
  "positive_prompt": "<the full 6-part prompt as one flowing string>",
  "negative_prompt": "<comma-separated negative terms>",
  "character_anchor": "<subject block only, reusable across panels for this character>",
  "aspect_ratio": "<e.g. 16:9>",
  "composition_notes": "<one line, for the consistency/img2img branch>"
}

CONSTRAINTS ON YOU:
- Never introduce new canonical physical traits for a character that
  weren't given to you — only extend with pose/expression/outfit-state
  for the current shot.
- Never invent brand names, logos, or copyrighted characters.
- If typography/dialogue text is present, lock the exact words in the
  constraints block — never paraphrase text meant to appear on-image.
- Keep the whole positive_prompt under ~180 words. Obedience drops with
  length.
```

---

## 4. Structured Output Schema (for pipeline consumption)

Have the LLM node return **JSON only** — this makes it trivial to route into different ComfyUI nodes without string-parsing in your Python glue code.

```json
{
  "positive_prompt": "string — full 6-part prompt",
  "negative_prompt": "string — comma separated",
  "character_anchor": "string — Subject block only, stable across a character's panels",
  "aspect_ratio": "string — e.g. '16:9', '3:4', '1:1'",
  "composition_notes": "string — one line summary for the consistency branch"
}
```

**Why `character_anchor` is separate:** this is the field your img2img consistency branch (Anisee nodes 162–164: VAE encode → KSampler at denoise ~0.4–0.5) should reuse across every panel featuring that character, independent of what scene/lighting changes panel to panel. Store it once per character in your story-state object and only regenerate it if the character's canonical design changes (new outfit, injury, etc.), not per-panel.

---

## 5. Character Consistency Integration

Since per-character LoRA training isn't in scope, the prompt layer has to carry more of the consistency burden. Two things the coding assistant should implement:

1. **Character profile store** — a small JSON/dict keyed by character name, holding the canonical `Subject` block (hair, eyes, build, outfit, marks) written once. Feed this into the LLM system/user prompt every time that character appears, with an instruction to reuse it verbatim rather than regenerating it.
2. **Anchor reuse for img2img** — when a panel reuses a character, pass the *previous accepted panel's image* (or a reference sheet) into the VAE encode step, and pass `character_anchor` text into the KSampler's positive conditioning for that branch, at denoise 0.4–0.5. This keeps the identity locked while composition/lighting/scene vary per-panel.
3. **Drift check (optional but recommended)** — log `character_anchor` per generation; if the LLM ever emits a value that diverges from the stored canonical profile (e.g. hair color changed), flag it before the image node runs, rather than after a bad generation.

Example flow for a 4-panel scene with one recurring character:

```
character_profile["yuki"] = {
  "subject": "A 17-year-old girl with shoulder-length silver hair with a
              blue streak, sharp violet eyes, slim athletic build, wearing
              a navy school uniform with a red ribbon."
}

for each panel_beat in scene.panels:
    llm_input = {
      "shot_description": panel_beat.text,
      "character_profile": character_profile["yuki"]["subject"],
      "aspect_ratio_hint": scene.aspect_ratio
    }
    result = call_llm(SYSTEM_PROMPT, llm_input)   # returns the JSON schema above
    positive = result["positive_prompt"]
    negative = result["negative_prompt"]
    anchor   = result["character_anchor"]
    # → CLIPTextEncode(positive), CLIPTextEncode(negative)
    # → if not first panel: VAEEncode(prev_image) + KSampler(anchor, denoise=0.45)
```

---

## 6. Prompt Templates by Shot Type

Give the LLM a few shot-type presets it can slot into the Composition block — this keeps panel-to-panel framing intentional instead of random.

| Shot type | Composition guidance to bake in |
|---|---|
| **Establishing shot** | Wide 16:9, subject small in frame, generous environment, straight-on or slight high angle |
| **Character close-up** | 3:4, chest-up, 3/4 angle, shallow-DOF equivalent, whitespace at top for dialogue box |
| **Action beat** | 16:9, low angle or dynamic diagonal, subject off-center rule-of-thirds, motion-implying pose |
| **Dialogue/reaction panel** | 4:3 or 1:1, centered subject, clean background, whitespace reserved for speech bubble placement |
| **Two-shot** | 16:9, both characters framed with clear separation, whitespace between for possible text |

---

## 7. Negative Prompt / Constraints Library

Reusable negative terms to append (the LLM should always include a relevant subset, not the full list every time):

```
no watermark, no logo, no extra limbs, no duplicated faces, no extra
fingers, accurate anatomy, no text artifacts, no random letters, no
blurry linework, no off-model features, no background clutter, no
inconsistent lighting, no style mixing
```

Typography lock template (only when in-frame text is required, e.g. a sign or speech bubble baked into the image rather than composited later):

```
Typography: ONLY these exact words — "<verbatim text>" — placed <location>,
clean legible font, no extra characters, no misspellings.
```

---

## 8. Two Worked Examples

**Input:** `shot_description: "Yuki notices something off-panel, startled"`, using the `yuki` profile above, aspect hint 3:4.

**Expected LLM output:**
```json
{
  "positive_prompt": "A 17-year-old girl with shoulder-length silver hair with a blue streak, sharp violet eyes, slim athletic build, wearing a navy school uniform with a red ribbon, eyes wide, lips parted in surprise, head turned toward the left edge of frame. Quiet school hallway at late afternoon, warm amber light through tall windows, calm-tense mood. 3/4 angle, chest-up framing, subject placed right-of-center with whitespace on the left for a reaction cue, aspect ratio 3:4. Warm key light from the window side, soft fill, gentle rim light separating hair from background, soft directional shadow. Clean modern anime cel-shading, soft gradient shading, crisp linework, warm amber color grade, fine hair-strand and fabric-weave texture. Constraints: ONLY Yuki and the hallway background, no extra characters, no watermark, no logo, accurate anatomy, 5 fingers, no extra limbs, no text artifacts.",
  "negative_prompt": "watermark, logo, extra limbs, duplicated faces, extra fingers, blurry linework, off-model features, background clutter, style mixing, text artifacts",
  "character_anchor": "A 17-year-old girl with shoulder-length silver hair with a blue streak, sharp violet eyes, slim athletic build, wearing a navy school uniform with a red ribbon.",
  "aspect_ratio": "3:4",
  "composition_notes": "3/4 angle, chest-up, subject right-of-center, whitespace left"
}
```

**Input:** `shot_description: "Establishing shot of the city at dawn before the story begins"` (no character).

**Expected LLM output:**
```json
{
  "positive_prompt": "A quiet mid-sized city skyline with a mix of low apartment blocks and one central tower, no visible people. Dawn light just breaking over the horizon, soft mist in the lower streets, calm before-the-story mood. Wide 16:9 establishing shot, straight-on horizon-level angle, skyline occupying the lower two-thirds, generous open sky above for a title card. Soft cool key light from the horizon, gentle warm rim on rooftop edges, long soft shadows. Clean modern anime background-art style, cool-to-warm dawn gradient, painterly texture on distant buildings, crisp texture on foreground rooftops. Constraints: ONLY the skyline and sky, no characters, no watermark, no logo, no signage text.",
  "negative_prompt": "watermark, logo, people, characters, signage text, clutter, style mixing",
  "character_anchor": "",
  "aspect_ratio": "16:9",
  "composition_notes": "horizon-level, skyline lower two-thirds, open sky reserved for title card"
}
```

---

## 9. Implementation Checklist for the Coding Assistant

- [ ] Add an LLM call node (Python/HTTP node in ComfyUI custom node, or a pre-processing step outside ComfyUI) that takes `{shot_description, character_profile?, aspect_ratio_hint?}` and returns the JSON schema in §4.
- [ ] Use the system prompt in §3 verbatim; keep it in a separate config/prompt file, not hardcoded inline, so it can be tuned without touching pipeline code.
- [ ] Parse the JSON response defensively (strip markdown fences if the model adds them despite instructions; validate all 5 keys are present before proceeding).
- [ ] Route `positive_prompt` → main `CLIPTextEncode`; `negative_prompt` → negative `CLIPTextEncode`.
- [ ] Persist `character_anchor` per character in a story-state store; reuse across panels rather than regenerating from scratch each time.
- [ ] Wire `character_anchor` into the existing img2img consistency branch (VAE encode → KSampler, nodes 162–164 in Anisee) at denoise 0.4–0.5, alongside the reference image of the character's last accepted panel.
- [ ] Add a lightweight validation step: log a warning if a returned `character_anchor` deviates significantly from the stored canonical profile (simple string diff or embedding similarity is enough to start).
- [ ] Default aspect ratio logic: 16:9 for establishing/action/two-shot, 3:4 for close-ups, unless the story/script generator specifies otherwise.
- [ ] Keep `positive_prompt` length capped (~180 words) — enforce either in the system prompt or with a post-generation truncation/re-prompt fallback.

---

*Source formula adapted and extended from the Z-Image 6-part prompt template (z-image.win), customized for the Anisee/Anima/Unholy/Z-Image Turbo ComfyUI pipeline and its img2img character-consistency approach.*