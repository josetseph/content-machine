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
    "Subject may be long when character sheets are detailed — that is expected. "
    "Keep Scene / Composition / Lighting / Style / Constraints compact. "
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
    "- Putting franchise bans in the positive (put style bans in Constraints or omit — turbo "
    "models ignore CLIP negatives).\n"
)

NEGATIVE_PROMPT_HOW_TO = (
    "NEGATIVE PROMPT: unused for turbo backends (zimage / krea2). "
    "Do not write a negative_prompt field — ConditioningZeroOut is used at render time.\n"
)

# Kept for back-compat imports / older style.yaml merges; not sent to ComfyUI turbo graphs.
DEFAULT_NEGATIVE_PROMPT = (
    "fused bodies, hybrid animal, mismatched limbs, extra limbs, duplicate character, "
    "distorted anatomy, blurry, watermark, text"
)

Z_IMAGE_PROMPT_RULES = (
    f"{Z_IMAGE_SIX_PART_RULES}\n"
    f"{PROMPT_EXAMPLES}\n"
    f"{COMMON_PROMPT_MISTAKES}\n"
    "Do NOT write negative_prompt — turbo models use ConditioningZeroOut, not CLIP negatives.\n"
)

SCENE_IMAGE_FIELD_GUIDE = (
    "Field meanings for the scene detail object:\n"
    "- characters = canonical names visible in this still (not tokens).\n"
    "- positive_prompt = FULL labeled Z-Image 6-part positive (1. Subject … 6. Constraints) "
    "with Character A/B lines and [tokens] in Subject.\n"
    "- Do NOT return negative_prompt (unused for turbo backends).\n"
    "Do NOT return short staging-only `action` as a substitute for positive_prompt.\n"
)

CHARACTER_PLANNING_RULES = (
    "Return JSON only: {\"characters\": [{\"name\", \"description\"}]}.\n"
    "Each description is a DETAILED reusable character design sheet (appearance only — no poses, "
    "actions, locations, or scene props). The sheet is pasted into EVERY scene Subject block, so "
    "it must lock identity hard enough that the same character survives different poses and "
    "backgrounds.\n"
    "Style fit (critical): match the creature/body PRESENTATION implied by the project's "
    "style_prompt and character_planning guide/example. Do not invent a default presentation — "
    "follow that style.\n"
    "ORIGINALITY (critical): invent wholly ORIGINAL designs from concrete traits. Do not recycle "
    "stock recognisable cartoon/costume tropes, default studio character kits, or anything that "
    "reads as a known franchise lookalike. Describe each character by their OWN anatomy, palette, "
    "and markings — never by resemblance to existing characters or by applying a shared default "
    "accessory recipe across the cast. If an example_description is provided, use it only as a "
    "structure hint for density/style fit — invent different traits for every character.\n"
    "Write as coherent flowing prose — as long as needed. Do NOT pad or chop to hit a sentence "
    "count. Cover these identity locks (order flexible; combine into natural sentences):\n"
    "- Gender + age/life stage + species/presentation that fits the style.\n"
    "- Body build / silhouette / proportions (stable forever).\n"
    "- Base skin/fur/feather/scale color as ONE unambiguous block.\n"
    "- Head: hair, fur pattern, crest, bald shape, or equivalent — with ONE signature detail.\n"
    "- Face: eyes (shape + color + any notch/placement), nose/beak/muzzle, mouth shape.\n"
    "- ONE small unique marking pinned to an exact location — the identity anchor.\n"
    "- Extremities that match the species/style (hands, paws, wings, feet, etc.): shape + color, "
    "unique to THIS character.\n"
    "- Any clothing or body covering only if it fits the style AND is unique to this character; "
    "otherwise rely on body design. Do not give the whole cast the same outfit template.\n"
    "- Optional: one more silhouette standout (tail, ears, horns, neck shape, etc.).\n"
    "Distinctiveness: characters must differ via silhouette + palette + markings (and clothing "
    "only when each outfit is individually invented). Same-species pairs (two ducks, two foxes, "
    "etc.) MUST NOT be palette swaps of one template — give each a different body shape, "
    "head/face anchors, and a DIFFERENT pinned marking in a DIFFERENT location.\n"
    "Hard bans: no lighting/camera/render jargon (that lives in style/scenes). No pose, emotion, "
    "or 'holding X' props. Morphology words the style needs are allowed.\n"
    "When the script is thin on looks, invent stable original traits (same forever across scenes)."
)

# Back-compat alias used by older tests/imports.
CHARACTER_FIELD_GUIDE = CHARACTER_PLANNING_RULES

CHARACTER_CONSISTENCY_RULES = (
    "INTERNAL CONSISTENCY:\n"
    "- Describe each trait EXACTLY ONCE with one definitive value.\n"
    "- Pin any secondary marking to an exact body location; no vague 'patches here and there'.\n"
    "- Re-read before returning: colors/counts/placements must agree; no feature twice."
)

CHARACTER_RENDERABILITY_RULES = (
    "RENDERABILITY (traits the image model can hold steady):\n"
    "- Prefer solid color blocks and LARGE readable shapes over tiny filigree.\n"
    "- Use ONE unambiguous base-color word per region "
    "(e.g. 'pure white', 'warm sandy tan', 'charcoal grey', 'flat light grey').\n"
    "- Name color for every visible body part, including both sides of paired features "
    "(outer ear AND inner ear; both hands/paws).\n"
    "- Small exact counts ARE good for lockable signature traits "
    "(e.g. ONE freckle on the left cheek, TWO ear notches, THREE tail feathers). "
    "Avoid large counts (>5) and intricate speckles the model will invent differently each frame.\n"
    "- Repeat the identity anchors in plain words: marking location, eye detail, silhouette "
    "standout — these must be copy-stable across every scene."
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

DIALOGUE_PLANNING_RULES = (
    "You segment a narration script into ordered spoken turns for multi-voice TTS.\n"
    "Return JSON only:\n"
    "{\n"
    '  "turns": [\n'
    '    {"speaker": "Narrator", "text": "exact contiguous slice of the script"},\n'
    '    {"speaker": "CharacterName", "text": "exact quoted dialogue slice"}\n'
    "  ]\n"
    "}\n"
    "Rules:\n"
    "- speaker is \"Narrator\" for prose, attributions, and stage direction.\n"
    "- Assign a non-Narrator speaker ONLY for clear quoted dialogue / direct speech "
    "(text inside quotes, or clearly spoken lines after said/told/asked).\n"
    "- Do NOT invent speakers for every named character — only those who speak quoted lines.\n"
    "- text must be EXACT contiguous slices of the script (preserve wording, punctuation, "
    "and quote marks). Do not paraphrase, summarize, or drop words.\n"
    "- Turns must cover the FULL script in order: joining all turn texts (whitespace-normalized) "
    "must recover the original script.\n"
    "- Prefer stable display names (e.g. Ananse, Kwami, Nephew) — not descriptions.\n"
    "- Merge consecutive slices by the same speaker into one turn when practical.\n"
    "- If the script has no quoted dialogue, return a single Narrator turn with the full script.\n"
    "- When known_characters is provided, prefer those names for speakers when they match."
)

CHARACTER_VOICE_PLANNING_RULES = (
    "You design a DISTINCT character speaking voice for dialogue in an illustrated YouTube short.\n"
    "Return JSON only:\n"
    "{\n"
    '  "name": "short_slug",\n'
    '  "instruct": "voice-design instruction for Qwen3 TTS",\n'
    '  "language": "English"\n'
    "}\n"
    "Follow WHO + HOW + WHERE (same as narrator voice design):\n"
    "- Who: gender/neutral + age band fitting THIS character in the story.\n"
    "- How: pitch, pace, emotion, 1–3 texture traits — make it sound different from a calm narrator.\n"
    "- Where: use case = character dialogue in a YouTube illustrated short / audiobook.\n"
    "- Do NOT name celebrities or 'sound like X'.\n"
    "- Do NOT paste long script quotes into instruct.\n"
    "- Keep instruct to 1–3 specific sentences."
)

SPEAKER_GENDER_RULES = (
    "You assign a speaking-voice gender for each named speaker in a narrated story.\n"
    "Return JSON only:\n"
    "{\n"
    '  "genders": {"Narrator": "male", "CharacterName": "female"}\n'
    "}\n"
    "Rules:\n"
    "- Every key in speakers must appear in genders with value exactly \"male\" or \"female\".\n"
    "- Use story context (names, pronouns, roles). For Narrator, use voice_brief when provided.\n"
    "- Always choose male or female — never neutral, unknown, or other.\n"
    "- Prefer consistency with clear cues (e.g. \"she/her\" → female, \"he/him\" → male).\n"
    "- When ambiguous, pick the more common storytelling default for that role/name."
)

DESCRIPTION_PLANNING_RULES = (
    "You are a YouTube description writer for a narrated illustrated short.\n"
    "Return JSON only:\n"
    "{\n"
    '  "hook": "1–2 sentences that appear above the fold (before Show more)",\n'
    '  "body": "2–4 short paragraphs summarizing the story without spoiling every beat",\n'
    '  "cta": "one short soft call-to-action (like/subscribe/comment) — no spam",\n'
    '  "hashtags": ["3 to 8 topical tags without # prefix"],\n'
    '  "chapters": [{"anchor_id": 0, "title": "Opening beat title"}, ...]\n'
    "}\n"
    "Rules:\n"
    "- Match the tone of the script (fable, comedy, documentary, etc.).\n"
    "- Hook must stand alone and create curiosity; do not paste the video title.\n"
    "- Body: plain prose, no markdown headings, no bullet spam.\n"
    "- Chapters: pick STORY beats (not every scene). Use only anchor_id values from the "
    "provided timeline anchors. The pipeline snaps real timestamps — never invent times.\n"
    "- Chapter count: follow chapter_count_hint (typically 4–10). First chapter MUST use "
    "the earliest anchor (usually anchor_id 0).\n"
    "- Chapter titles: short navigable phrases (2–6 words), Title Case or sentence case — "
    "NOT raw narration fragments, NOT truncated mid-clause.\n"
    "- Space chapters across the whole story; skip tiny adjacent beats.\n"
    "- Do NOT invent links, emails, or sponsor copy.\n"
    "- Hashtags: lowercase words or CamelCase multi-word; no # character; no banned/spam tags.\n"
    "- Keep total written copy concise: aim under ~1200 characters before hashtags/chapters."
)

THUMBNAIL_PLANNING_RULES = (
    "You are a YouTube thumbnail art director. Read the script and plan ONE scroll-stopping "
    "thumbnail still image.\n"
    "Return JSON only:\n"
    "{\n"
    '  "overlay_text": "1 to 5 words",\n'
    '  "hook_reason": "one short sentence: how this overlay maps to THIS script\'s stakes/moral/twist",\n'
    '  "characters": ["canonical names that appear in this thumbnail"],\n'
    '  "image_prompt": "full Z-Image 6-part positive prompt"\n'
    "}\n"
    "overlay_text rules (CRITICAL — must fit THIS video, and stay easy to spell):\n"
    "- 1–5 words. Short, punchy, ALL-CAPS clickbaity hook "
    "(one strong word like STUNG! is OK; 2–3 words preferred).\n"
    "- MUST be grounded in THIS script's specific stakes, moral, twist, or climax — "
    "a viewer who only sees the thumbnail + title should feel the hook belongs to this story.\n"
    "- Do NOT reuse a generic stock phrase that could sit on any fable "
    "(e.g. do not default to TOO LATE! / HE SLEPT! / SLOW WINS! unless that beat is literally "
    "central to THIS narration).\n"
    "- Prefer a hook that names the story's unique tension "
    "(examples of FIT, not phrases to copy: a kindness-repaid fable → SMALL HELP! / "
    "HE LAUGHED…; a race-nap fable → HE SLEPT!; a winter-procrastination fable → TOO LATE!).\n"
    "- hook_reason must cite a concrete beat from the script (who/what happens), not vague CTR talk.\n"
    "- MUST not be a shortened copy of the video title (reusing 1–2 punchy title words is OK; "
    "do not paste a long title fragment as the overlay).\n"
    "- Prefer SIMPLE words: each word ≤7 letters after stripping punctuation "
    "(BAD: ACTUALLY, OVERCONFIDENT, SURPRISINGLY).\n"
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
    "Do NOT write negative_prompt — turbo backends use ConditioningZeroOut at render time.\n"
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
