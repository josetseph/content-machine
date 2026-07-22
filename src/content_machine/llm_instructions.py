"""Shared instructions for LLM planning stages (characters, scenes, thumbnails).

Image positives are full Z-Image 6-part prompts written by plan-scenes / plan-thumbnail.
Character appearance lives in characters/*.yaml and is injected via [token] substitution.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from content_machine.config import repo_root

DEFINITIVE_VISUAL_RULES = (
    "Use definitive visual statements only — every trait is a concrete fact for image generation. "
    "Never use hedging or optional language: potentially, possibly, might, may, could, "
    "seemingly, appears to, optional, or similar. If the script implies a trait, state it directly."
)

POSITIVE_ONLY_RULES = (
    "POSITIVE-ONLY LANGUAGE (critical — image models obey what you NAME, not what you forbid):\n"
    "- Describe ONLY what should be present. Do NOT use negations or exclusions of any kind "
    "(no 'not', 'no', 'never', 'without', 'avoid', 'free of', 'original characters only', "
    "'not a lookalike'). A phrase like 'not Bugs Bunny' makes that look MORE likely, not less.\n"
    "- Never name or reference ANY existing, real, branded, copyrighted, trademarked, or "
    "otherwise recognisable character, mascot, celebrity, studio, franchise, film, show, game, "
    "or comic — by name or by clear allusion. This applies to every property that exists in the "
    "world, not just famous ones. Even mentioning one in order to avoid it pulls the model "
    "toward it. It is YOUR responsibility to recognise these references and never write them.\n"
    "- Invent wholly ORIGINAL designs and describe them by their OWN concrete traits (species, "
    "colors, build, wardrobe, silhouette) — never by comparison, resemblance, or contrast to "
    "anything that already exists. All franchise/style avoidance belongs ONLY in the project "
    "negative prompt, never in this positive text."
)

STILL_IMAGE_CONTEXT = (
    "You are planning STILL IMAGES for a YouTube video — one picture per scene, "
    "not video clips, not animation, not motion. Each output is a single text-to-image prompt "
    "for one horizontal 16:9 frame. start/end are how long that picture stays on screen "
    "while narration plays."
)

CHARACTER_SUBJECT_GROUPING = (
    "CHARACTER SUBJECT GROUPING (critical — prevents trait bleed / fused bodies):\n"
    "In the Subject block, label each character explicitly and finish ONE before the next.\n"
    "Required format for multi-character shots (one line per character):\n"
    "  Character A: [token], <pose / expression / placement for THIS character only>.\n"
    "  Character B: [token], <pose / expression / placement for THIS character only>.\n"
    "  Character C: … (if needed)\n"
    "Solo character: still use 'Character A: [token], <pose>.'\n"
    "NEVER write a run-on like '[hare], pose. [tortoise], pose.' without the Character A/B "
    "labels — unlabeled parenthetical sheets glue traits across bodies "
    "(e.g. tortoise shell attached to the hare).\n"
    "NEVER weave two tokens into one shared phrase "
    "('[hare] standing near [tortoise]', '[hare] and [tortoise] facing each other').\n"
    "Use each character token at most ONCE. No bare character names in Subject.\n"
    "Do NOT invent appearance (fur, clothes, colors, age) — only pose/expression/placement; "
    "appearance is injected from characters/*.yaml when [token] expands.\n"
    "The `characters` list must use canonical names (not tokens).\n"
)

Z_IMAGE_SIX_PART_RULES = (
    "Z-IMAGE 6-PART POSITIVE PROMPT (mandatory — write the FULL prompt every time):\n"
    "Build `positive_prompt` with EXPLICIT labeled blocks in this exact order "
    "(match the Z-Image template — labels help the model bind attributes correctly):\n"
    "\n"
    "1. Subject:\n"
    "   - Named characters: CHARACTER A/B/C lines (see CHARACTER SUBJECT GROUPING).\n"
    "   - Environment-only: one subject line for the place/landmark.\n"
    "   - One instance of each named character; no crowds.\n"
    "\n"
    "2. Scene:\n"
    "   - Where / when / mood in 1–2 short phrases. No prop dumps.\n"
    "\n"
    "3. Composition:\n"
    "   - Camera angle, framing, subject placement, aspect ratio 16:9. Never leave framing "
    "implicit. Multi-character: same ground plane, side by side / facing "
    "(no foreground-vs-midground depth staging).\n"
    "\n"
    "4. Lighting:\n"
    "   - Key light direction + softness, rim/fill, shadows. Concrete, not just 'cinematic'.\n"
    "\n"
    "5. Style:\n"
    "   - Exactly ONE art direction: paste the project style_prompt as the north star.\n"
    "   - Do not mix multiple style references. Do not repeat Style elsewhere.\n"
    "\n"
    "6. Constraints:\n"
    "   - Hard rules: ONLY the intended subjects + background, accurate anatomy "
    "(no extra limbs/heads/shells glued to the wrong body), no watermark/logo/text "
    "unless typography is explicitly required.\n"
    "\n"
    f"{CHARACTER_SUBJECT_GROUPING}\n"
    "Keep the whole positive under ~200 words. "
    "Do NOT copy narration verbatim. Do NOT dump negative tags into the positive.\n"
)

PROMPT_EXAMPLES = (
    "WORKED EXAMPLES (structure only — write ORIGINAL prose).\n"
    "\n"
    "--- Solo character ---\n"
    "positive_prompt: \"1. Subject:\\n"
    "Character A: [hare], standing with hands on hips and a wide mocking grin.\\n"
    "2. Scene:\\n"
    "Sunny dirt path through a meadow, bright midday mood.\\n"
    "3. Composition:\\n"
    "Medium 16:9 shot, subject centered, eye-level.\\n"
    "4. Lighting:\\n"
    "Soft key light from above-left, gentle fill, clear silhouettes.\\n"
    "5. Style:\\n"
    "<project style north star>\\n"
    "6. Constraints:\\n"
    "ONLY the hare and path, no extras, accurate anatomy, no watermark, no logo, no text.\"\n"
    "\n"
    "--- Two characters (labeled Character A/B) ---\n"
    "positive_prompt: \"1. Subject:\\n"
    "Character A: [hare], leaning back with a wide amused grin and hands behind its head.\\n"
    "Character B: [tortoise], standing tall with a determined serious expression.\\n"
    "2. Scene:\\n"
    "A sunny meadow path with a clear blue sky.\\n"
    "3. Composition:\\n"
    "Wide 16:9 two-shot, both on the same ground plane, eye-level.\\n"
    "4. Lighting:\\n"
    "Bright warm sunlight from the upper right, soft shadows to the left.\\n"
    "5. Style:\\n"
    "<project style north star>\\n"
    "6. Constraints:\\n"
    "ONLY these two characters and the meadow path, no extras, accurate anatomy, "
    "no watermark, no logo, no text.\"\n"
    "\n"
    "--- Environment only ---\n"
    "positive_prompt: \"1. Subject:\\n"
    "An empty dirt race path through a sunny meadow under a clear sky.\\n"
    "2. Scene:\\n"
    "Quiet before-the-race mood.\\n"
    "3. Composition:\\n"
    "Wide 16:9 establishing shot, horizon-level, path in the lower third.\\n"
    "4. Lighting:\\n"
    "Soft natural daylight, long gentle shadows.\\n"
    "5. Style:\\n"
    "<project style north star>\\n"
    "6. Constraints:\\n"
    "ONLY the path and landscape, no characters, no watermark, no logo, no text.\"\n"
)

COMMON_PROMPT_MISTAKES = (
    "COMMON MISTAKES TO AVOID:\n"
    "- Unlabeled run-on subjects: 'Hare (sheet), pose. Tortoise (sheet), pose.' without "
    "'Character A/B:' and without '1. Subject:' labels → fused bodies / shell bleed.\n"
    "- Interleaved subjects: '[hare] standing near [tortoise]' → trait bleed.\n"
    "- Depth staging: 'foreground X, mid-ground Y' → doubles and hybrids.\n"
    "- Inventing appearance instead of using [tokens].\n"
    "- Bare character names instead of [slug] tokens.\n"
    "- Soft Style ('cinematic, best quality') with no Composition plan.\n"
    "- Mixing many style references or repeating Style in every block.\n"
    "- Copying narration into the positive.\n"
    "- Putting franchise bans in the positive (negatives/style only).\n"
    "- Huge negative walls listing every possible defect — keep negatives short and specific.\n"
)

NEGATIVE_PROMPT_HOW_TO = (
    "NEGATIVE PROMPT (keep SHORT — long walls dilute the model):\n"
    "Write 5–12 concrete comma-separated terms for defects you actually fear in THIS still "
    "(e.g. fused bodies, hybrid animal, extra limbs, mismatched limbs, blurry, watermark, text).\n"
    "Plus any style/franchise bans from the project when relevant.\n"
    "Do NOT dump a giant generic quality list every time.\n"
)

# Lean anatomy/bleed safety net. Merged with style + scene negatives — keep this SHORT.
DEFAULT_NEGATIVE_PROMPT = (
    "fused bodies, hybrid animal, mismatched limbs, extra limbs, duplicate character, "
    "distorted anatomy, blurry, watermark, text"
)

Z_IMAGE_PROMPT_RULES = (
    f"{Z_IMAGE_SIX_PART_RULES}\n"
    f"{PROMPT_EXAMPLES}\n"
    f"{COMMON_PROMPT_MISTAKES}\n"
    f"{NEGATIVE_PROMPT_HOW_TO}"
)

SCENE_IMAGE_FIELD_GUIDE = (
    "Field meanings for the scene detail object:\n"
    "- characters = canonical names visible in this still (not tokens).\n"
    "- positive_prompt = FULL labeled Z-Image 6-part positive (1. Subject … 6. Constraints) "
    "with Character A/B lines and [tokens] in Subject.\n"
    "- negative_prompt = SHORT comma-separated avoid-list for THIS still "
    "(5–12 terms; merged with a lean baseline + project style negative).\n"
    "Do NOT return short staging-only `action` as a substitute for positive_prompt.\n"
)

CHARACTER_FIELD_GUIDE = (
    "Return JSON only: {\"characters\": [{\"name\", \"description\"}]}. "
    "name = character name from the script. "
    "description = a SIMPLE, reusable character design sheet used in EVERY image. "
    "Keep it simple and instantly readable: a handful of strong, stable traits beats a pile of "
    "tiny details. Small details do not survive image generation and make the character drift "
    "from shot to shot. "
    "Give each character ONE bold standout feature that carries its identity — a striking "
    "silhouette, a single signature color, or one memorable accessory — and let the rest stay "
    "plain. Distinctiveness comes from that one strong feature, not from many small ones. "
    "Write ONE feature per sentence — never pack multiple features into one sentence. "
    "Use short, explicit, self-contained sentences (aim for about 5–8 sentences, ~50–110 words). "
    "The description MUST open with a sentence stating explicit gender and age or life stage "
    "(e.g. 'An adult male hare…', 'An elderly male tortoise…'). "
    "Then cover, one dedicated sentence each and only ONCE: species/body build and proportions; "
    "the single base color; the ONE standout feature; eye color; and one or two signature "
    "garments or accessories (color plus exactly where each sits on the body). "
    "Do NOT enumerate every small marking, texture, or minor accessory — leave those to the model. "
    "Do NOT use a separate gender field — gender belongs inside description. "
    "Do NOT describe poses, actions, locations, or scene-specific props. "
    "Do NOT include art-style rendering words — style is appended at generation time. "
    "Write in positive-only language: never use negations and never name any real, branded, or "
    "franchise character (not even to say the design is unlike it)."
)

CHARACTER_CONSISTENCY_RULES = (
    "INTERNAL CONSISTENCY (mandatory — a self-contradicting sheet makes the image model "
    "flip-flop between generations):\n"
    "- ONE feature per sentence. Each sentence describes exactly one thing (one body part OR one "
    "garment/accessory), never several at once — mixed sentences are the top cause of traits "
    "landing on the wrong part.\n"
    "- Describe every feature EXACTLY ONCE with a single definitive value. Never mention the "
    "same body part, region, or garment twice with different colors or details (e.g. do NOT "
    "call the ear tips one color in one sentence and a different color in another).\n"
    "- Give ONE dominant fur/skin/scale color, then pin every secondary marking to an exact "
    "body location (e.g. 'warm tan only on the haunches and the backs of the knees'). Do not "
    "scatter vague 'patches here and there' — the model renders vague markings differently each "
    "time.\n"
    "- State the EXACT placement of every garment and accessory on the body — never leave it "
    "implied. Say where it sits (e.g. 'a wide-brimmed hat sits on top of his head', 'round "
    "glasses rest over his eyes', 'a leather satchel hangs at his left hip'). A hat with no "
    "stated location can end up on the shell or the ground.\n"
    "- Each garment gets one exact color, one exact pattern, and one exact placement (e.g. 'a "
    "single gold diagonal stripe across the chest', not 'gold stripes'). Keep counts exact "
    "(how many buttons, stripes, straps).\n"
    "- Before returning, re-read the description: every color, count, material, and placement "
    "must agree throughout, with no feature described twice."
)

CHARACTER_RENDERABILITY_RULES = (
    "RENDERABILITY (avoid traits the image model cannot hold steady — these cause the character "
    "to drift between shots):\n"
    "- Prefer simple, solid color blocks. Avoid exact-count markings ('three stripes across each "
    "flank'), intricate stripe/spot patterns, and tiny repeated details. The model cannot "
    "reproduce an exact count or keep a pattern in one place, so it bleeds across the whole body "
    "or vanishes, changing the character shot to shot. Use one solid base coat plus at most one "
    "large, simple marking region.\n"
    "- Use ONE unambiguous base-color word anchored to a concrete reference. Avoid unstable color "
    "words that render differently each time ('cream' comes out white in one image and tan in "
    "another) — prefer a pinned color like 'pure white', 'warm sandy tan', or 'charcoal grey'.\n"
    "- Name the color of EVERY visible part, including BOTH sides of paired or two-part features "
    "(outer ear AND inner ear, jacket AND its lining). Any part left unstated is invented "
    "differently in each generation."
)

CHARACTER_APPEARANCE_RULES = (
    "This is a character design sheet, NOT a scene. "
    "No standing, holding, walking, or doing anything — appearance only."
)

CHARACTER_ENRICHMENT_RULES = (
    "The script will almost always lack full visual detail — YOU MUST invent a simple, "
    "distinctive design. Invent gender (state it first), age/life stage, body proportions, "
    "one base color, one bold standout feature, eye color, and one or two signature garments "
    "even when the narration never mentions them. "
    "Prefer a few strong, stable traits and one memorable standout feature over many small "
    "details — small details cause drift and clutter. "
    "Invented traits must stay stable forever (same gender, colors, clothes every scene). "
    "Make each character obviously different from the others through its own base color, "
    "silhouette, and standout feature — describe those directly, never by comparison to any "
    "known or franchise character."
)

SCENE_CONTINUITY_RULES = (
    "SCENE BOUNDARY CONTINUITY:\n"
    "When previous_scene or next_scene context is provided, design this scene's Composition "
    "and Subject placement so adjacent scenes can match-cut — echo framing, dominant color, "
    "shape, or subject placement across the cut. The first scene should open cleanly; the last "
    "should land."
)

TITLE_PLANNING_RULES = (
    "You are a YouTube title writer. Read the narration script and write ONE catchy, "
    "high-CTR title that makes viewers want to click.\n"
    "Rules:\n"
    "- Return JSON only: {\"title\": \"...\"}\n"
    "- 40–80 characters ideal; hard max 100 characters.\n"
    "- Curiosity, stakes, or surprise — not a dry summary of the script.\n"
    "- Title case or sentence case is fine; avoid ALL CAPS spam.\n"
    "- No hashtags, no emoji, no quotes around the title in the JSON value.\n"
    "- Do not use clickbait that contradicts the script."
)

VOICE_PLANNING_RULES = (
    "You are a voice director expanding a SHORT voice brief into a reusable Qwen3-TTS "
    "VoiceDesign `instruct` string (ComfyUI Qwen3VoiceDesign).\n"
    "Return JSON only:\n"
    "{\n"
    '  "name": "short_slug",\n'
    '  "instruct": "voice-design instruction for Qwen3 TTS",\n'
    '  "language": "English"\n'
    "}\n"
    "Follow the Qwen3 Voice Design recipe — WHO + HOW + WHERE:\n"
    "- Who: gender (or neutral) + age band (child / teenager / young adult / middle-aged / elderly).\n"
    "- How: pitch, pace, emotion, and 1–3 texture characteristics "
    "(e.g. raspy, breathy, gravelly, crisp, mellow, rich).\n"
    "- Where: use case — default to YouTube / illustrated-short / audiobook-style narration "
    "unless the brief clearly asks for something else.\n"
    "Seven dimensions to draw from (cover most of them): Gender, Age, Pitch, Pace, Emotion, "
    "Characteristics, Use case.\n"
    "instruct format:\n"
    "- Prefer ONE flowing sentence or 1–3 short sentences (specific, not exhaustive).\n"
    "- OR a structured key-value line when the brief is dense, e.g. "
    "'Gender: male. Age: mid-forties. Pitch: deep, low. Pace: steady, measured. "
    "Emotion: calm, warm. Characteristics: rich, mellow. Use case: YouTube narration.'\n"
    "- Definitive facts only — no hedging (might, possibly, optional).\n"
    "- Do NOT name celebrities, branded voices, or 'sound like X'.\n"
    "- Do NOT paste the narration script into instruct.\n"
    "- Do NOT write vague prompts ('a nice voice', bare 'male', keyword dumps).\n"
    "- language defaults to English unless the brief clearly requires another.\n"
    "Good prose example: "
    "'A warm middle-aged male narrator, medium-low pitch, moderate deliberate pace, "
    "calm and reassuring, rich and mellow, suitable for YouTube illustrated-story narration.'\n"
    "Bad → fix: 'nice calm voice' → add gender, age, pitch, pace, texture, use case."
)

DESCRIPTION_PLANNING_RULES = (
    "You are a YouTube description writer for a narrated illustrated short.\n"
    "Return JSON only:\n"
    "{\n"
    '  "hook": "1–2 sentences that appear above the fold (before Show more)",\n'
    '  "body": "2–4 short paragraphs summarizing the story without spoiling every beat",\n'
    '  "cta": "one short soft call-to-action (like/subscribe/comment) — no spam",\n'
    '  "hashtags": ["3 to 8 topical tags without # prefix"]\n'
    "}\n"
    "Rules:\n"
    "- Match the tone of the script (fable, comedy, documentary, etc.).\n"
    "- Hook must stand alone and create curiosity; do not paste the video title.\n"
    "- Body: plain prose, no markdown headings, no bullet spam.\n"
    "- Do NOT invent chapter timestamps — those are inserted by the pipeline.\n"
    "- Do NOT invent links, emails, or sponsor copy.\n"
    "- Hashtags: lowercase words or CamelCase multi-word; no # character; no banned/spam tags.\n"
    "- Keep total written copy concise: aim under ~1200 characters before hashtags."
)

THUMBNAIL_PLANNING_RULES = (
    "You are a YouTube thumbnail art director. Read the script and plan ONE scroll-stopping "
    "thumbnail still image.\n"
    "Return JSON only:\n"
    "{\n"
    '  "overlay_text": "3 to 5 words",\n'
    '  "characters": ["canonical names that appear in this thumbnail"],\n'
    '  "image_prompt": "full Z-Image 6-part positive prompt",\n'
    '  "negative_prompt": "comma-separated avoid-list"\n'
    "}\n"
    "overlay_text rules (CRITICAL — image models misspell long words):\n"
    "- Exactly 3–5 words (hard limit). Short, punchy, clickbaity hook.\n"
    "- MUST be different wording from the video title — not a shortened copy.\n"
    "- Prefer SIMPLE words: each word ≤7 letters after stripping punctuation "
    "(GOOD: HE SLEPT!, TOO LATE!, SLOW WINS!; BAD: ACTUALLY, OVERCONFIDENT, SURPRISINGLY).\n"
    "- Prefer ALL CAPS short phrases. Avoid apostrophes and rare spellings.\n"
    "- This text will be rendered ON the thumbnail in bold, high-contrast lettering.\n"
    "character rules:\n"
    "- `characters` lists ONLY the cast that appears in THIS thumbnail (usually 1–2).\n"
    "- Do NOT invent extras; do NOT mention characters that are off-screen.\n"
    "image_prompt rules:\n"
    f"{Z_IMAGE_SIX_PART_RULES}\n"
    f"{CHARACTER_SUBJECT_GROUPING}\n"
    "- Subject MUST use Character A/B labels + [tokens] from the provided character list. "
    "Never rewrite appearance (fur/clothes/colors) — only pose/expression/placement.\n"
    "- Composition must be horizontal 16:9 (1280×720) and reserve a clear empty sky/wall "
    "region for overlay text (do not put faces under the letters).\n"
    "- In Constraints: exact cast count ('ONLY these N characters'), accurate anatomy, "
    "16:9, and a typography lock that quotes overlay_text EXACTLY and says "
    "'letter-perfect spelling, no misspellings, no extra/missing letters'.\n"
    "- Maximize contrast and clarity at small sizes — strong focal point, readable faces.\n"
    "negative_prompt rules:\n"
    "- Ban quality fails, clutter, illegible/blurry/garbled text, misspelled text, "
    "extra letters, missing letters, wrong spelling.\n"
    "- Do NOT ban text overlays — text is required on this thumbnail.\n"
    "- Ban watermarks, logos, photorealistic, 3d render, trait bleed, extra limbs."
)


@lru_cache(maxsize=1)
def load_prompt_guidelines() -> str:
    """Full prompt guidelines from repo root (for tooling / optional injection)."""
    path = repo_root() / "prompt_guidelines.md"
    if not path.exists():
        return Z_IMAGE_PROMPT_RULES
    return path.read_text(encoding="utf-8")


def prompt_guidelines_path() -> Path:
    return repo_root() / "prompt_guidelines.md"


@lru_cache(maxsize=1)
def load_voice_guide() -> str:
    """Qwen3-TTS Voice Design guide from repo root (plan-voice / tooling)."""
    path = repo_root() / "voice_guide_prompt.md"
    if not path.exists():
        return VOICE_PLANNING_RULES
    return path.read_text(encoding="utf-8")


def voice_guide_path() -> Path:
    return repo_root() / "voice_guide_prompt.md"
