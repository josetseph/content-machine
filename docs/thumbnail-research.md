# Thumbnail research → planning rules

Source notes behind `THUMBNAIL_PLANNING_RULES` / `THUMBNAIL_CRAFT_RULES` in
`src/content_machine/llm_instructions.py`. Read this before changing those prompts.

## The problem this fixes

Every thumbnail this pipeline produced looked the same, for two structural reasons:

1. `harden_thumbnail_positive()` hardcoded one typography treatment — **yellow sans-serif,
   thick black outline, upper-left sky area** — into every single prompt. Same colour, same
   corner, every video.
2. The planning prompt gave no art direction beyond "scroll-stopping" + the project style, so
   the LLM defaulted to the same safe medium two-shot each time.

The fix is to make the *treatment* a per-video decision the LLM must justify — shot type,
emotion, and a free-form `typography` design brief — while the project `style_prompt` stays the
single art-direction north star so thumbnails still read as the same channel.

## Findings

### 1. Simplicity wins — one subject, one message, one second

- Thumbnails with **more than three distinct visual elements average 23% lower CTR**.
- The working rule: one subject, one message, understood in one second.
- Implication: no prop dumps, no crowds, no composite collages. A thumbnail is *not* a
  scene still with text on it — it is a single focal beat.

### 2. Fewer words is measurably better

- Best-performing 2026 thumbnails use **3 words or fewer**.
- **Under 4 words → ~30% higher click rate.**
- The title carries the explanation; the thumbnail carries the intrigue. They must not say
  the same thing.
- Implication: our old 1–5 word allowance was too loose. Tighten to **1–3 words**, 4 only
  when the fourth word is very short.

### 3. Expressive faces drive clicks

- Strong, authentic emotional expressions lift **CTR by 20–30%**.
- Faces are processed pre-attentively — the brain locks onto them before reading anything.
- One clear, unambiguous emotion beats a subtle one. Shock, fear, grief, smug triumph,
  dawning horror — not "thoughtful".
- Eyes must be visible and readable at ~120px wide (mobile feed size).
- For faceless/animation channels the same job is done by a dramatic result shot or a
  curiosity-gap image — but our content has characters, so use them.

### 4. Curiosity gap: show the consequence, hide the cause

- The curiosity gap is the tension between what the viewer knows and wants to know. Carnegie
  Mellon's information-gap work shows this creates a predictable drive toward resolution —
  and on YouTube resolution means clicking.
- Practical form: **show the aftermath/result without the explanation.** Pair an expressive
  face with an unexplained object or an outcome that shouldn't have happened.
- Anti-pattern: a thumbnail that fully summarises the story. Nothing left to resolve → no click.

### 5. Contrast has to survive both YouTube themes

- Bold, high-contrast colour that pops against **light mode and dark mode** backgrounds.
- Text needs a thick outline (or a hard drop shadow) so it never dissolves into the art —
  this is what makes a colour choice safe rather than the colour itself.
- Choose text colour **against the backdrop it actually sits on**, not by habit:
  - dark / night / interior backdrop → warm yellow or white
  - bright sky / snow / pale backdrop → deep navy, black, or crimson
  - warm sunset / fire backdrop → white or pale cyan
  - green forest / foliage backdrop → warm yellow or white

### 6. Layout: safe zones are non-negotiable

- Canvas **1280×720**, 16:9, ≤2 MB, JPG/PNG.
- Keep key content within the **centre 1100×620** (roughly the centre 60–70%).
- **Bottom-right ~15% is destroyed by the duration timestamp.** Never put text or a face there.
- The **bottom 15% band** can be covered by the title overlay on mobile.
- The **left side and the top two-thirds are the safe text regions.**
- Place the focal point and text on **rule-of-thirds intersections**, not dead centre —
  text on one third, face on the other.

### 7. Type spec

- Bold, heavy sans-serif (Impact / Bebas Neue / Montserrat ExtraBold class).
- Headline **~150–200px** at 1280×720 so it survives downscaling to the mobile feed.
- ALL CAPS, short common words. Avoid apostrophes and rare spellings — the image model
  misspells long words, so cap words at 7 letters.

### 8. Directional cues

- Arrows and circles can lift clicks up to **25%**, but they read as cheap on narrative
  animation. Prefer the in-world equivalent: **eyeline direction and pointing/reaching**
  aimed at the thing the viewer is not being shown.

## What must vary per video (the "dynamic" part)

The planner now picks and justifies each of these, so consecutive videos don't collide:

| Field | Options |
| --- | --- |
| `shot_type` | `extreme_closeup`, `closeup_reaction`, `two_shot_confrontation`, `wide_dramatic`, `over_shoulder_reveal` |
| `emotion` | one dominant, unambiguous emotion, named concretely |
| `typography` | free-form design brief: placement, scale, colour(s), letterform, finish — no fixed menu, because a menu is what made them all look alike |
| placement | seeded per project from a 10-entry rotation, because "free choice" still lands on upper-left every time |
| `curiosity_gap` | what is deliberately withheld from the frame |

## What must stay constant

- The project `style_prompt` is the only art direction — thumbnails are the same channel.
- Character sheets are injected from `characters/*.yaml`; the planner only sets pose,
  expression and placement.
- A spelling lock on the overlay text (probabilistic, not guaranteed).
- Cast-count lock and anatomy constraints.

## Caption rendering: designed by the model (reverted 2026-08-17)

**Compositing was tried and abandoned.** Drawing the caption in Pillow guaranteed spelling but
made every thumbnail look the same: one font, one flat colour, one of five boxes. Compared against
real high-CTR thumbnails, that is the wrong trade — on those, the words are *graphic design welded
into the composition*: huge, often two-coloured, angled, outlined, sometimes 3D or chrome, placed
wherever the art leaves room, occasionally split either side of the subject.

Worse, telling the image model to reserve a clear region backfired: it satisfied "no face beneath
the letters" by **removing the face from the frame entirely**, losing the strongest CTR element
there is.

So the model renders the lettering, and the planner **art-directs** it via a free-form
`typography` field — placement, scale, colour(s), letterform, finish — rather than choosing from
fixed enums. Validation requires that field to be a real design brief (≥12 words), and
`harden_thumbnail_positive` preserves it, appending only a spelling lock.

**Freedom alone was not enough.** The first baked render still put the text in the upper left —
planners have a strong positional prior for "thumbnail text", and every thumbnail on the old
channel shows the same habit. So `placement_suggestion` rotates a starting placement per project
(hashed from the project name: stable on replan, varied across videos) and the prompt says plainly
why. The planner may override it, but only away from the upper left.

Same lesson as elsewhere in this pipeline: don't ask the model to be varied, vary the input.

Spelling is now probabilistic again. That is the accepted cost of dynamic design; retry with
`generate-thumbnail --seed` when a render mangles the words.

`thumbnail.text_mode: composite` still exists and keeps the Pillow path (plus its auto-anchor,
which measures the rendered image and moves the caption to the emptiest safe region) for anyone
who wants guaranteed spelling instead.

## The old compositing path (kept, off by default)

Image models spell probabilistically — a letter-perfect prompt lock reduces misspellings but
never eliminates them. So the caption is **not** rendered by the diffusion pass:

1. `plan-thumbnail` asks the model to leave the chosen `text_anchor` region as a **clean
   uncluttered plate** (open sky, plain wall, soft mist) and to put no lettering anywhere.
2. ComfyUI renders that art to `thumbnail_raw.png`.
3. `thumbnail_text.composite_overlay_text()` draws the caption onto it in a real font
   (Impact → Arial Black → Arial Bold → DejaVu Sans Bold), writing `thumbnail.png`.

Spelling is correct by construction, and the type spec from §7 is enforced rather than
requested: auto-fit targets ~30% of canvas height (≈216px at 720p) down to a floor of 8.5%,
balanced 2-line wrap when a hook is too wide, and stroke width at 11% of font size.

Keeping the raw render separate means re-running never double-draws the caption, and the
caption can be restyled without paying for another diffusion pass.

Set `thumbnail.text_mode: baked` in config to go back to asking the image model for lettering.

## Sources

- [Pictiny — Thumbnail Best Practices 2026](https://www.pictiny.dev/blog/thumbnail-best-practices)
- [AmpiFire — Best YouTube Thumbnail Guide 2026](https://ampifire.com/blog/best-youtube-thumbnail-guide-examples-best-practices-2026-for-high-ctr/)
- [GrowthOS — Thumbnail Best Practices for Higher CTR](https://growthos.in/blog/youtube-thumbnail-best-practices)
- [Touhfa — High CTR Thumbnail Design](https://touhfa.art/blog/thumbnails/high-ctr-thumbnails-guide/)
- [InfluenceFlow — Thumbnails & Titles 2026 Guide](https://influenceflow.io/resources/creating-compelling-video-thumbnails-and-titles-the-complete-2026-guide-to-maximizing-ctr/)
- [Content Guaranteed — The Psychology of YouTube Thumbnails](https://www.contentguaranteed.com/?p=1285)
- [NexLev — Thumbnail Types That Boost Views](https://www.nexlev.io/youtube-thumbnail-types)
- [Kubes — Thumbnail Size, Dimensions & Safe Zones](https://kubes.in/guides/youtube-thumbnail-size)
- [Thumix — Thumbnail Safe Zone 2026](https://www.thumix.com/blog/youtube-thumbnail-safe-zone)
- [ThumbnailCreator — Text Placement Mistakes](https://www.thumbnailcreator.com/blog/thumbnail-text-placement-mistakes)
