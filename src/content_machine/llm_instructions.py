"""Shared instructions for LLM planning stages (characters, scenes, thumbnails).

Image positives are full six-part prompts written by plan-scenes / plan-thumbnail.
Character appearance lives in characters/*.yaml and is injected via [token] substitution.
"""

from __future__ import annotations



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
    "anything that already exists. Never write franchise/style avoidance anywhere — there is "
    "no negative prompt in this pipeline; describe only what should be present."
)

STILL_IMAGE_CONTEXT = (
    "You are composing ONE frame per scene: who is in it, where they stand, how it "
    "is framed and lit. Whether that frame is held as a still or animated into a "
    "clip is decided downstream — describe the composed picture, not what it "
    "does over time. start/end are how long the scene owns the screen while the "
    "narration plays."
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
    "SIX-PART POSITIVE PROMPT (mandatory — write the FULL prompt every time):\n"
    "Build `positive_prompt` with EXPLICIT labeled blocks in this exact order "
    "(match the six-part template — labels help the model bind attributes correctly):\n"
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
    "   - Camera angle, framing, subject placement. Never name an aspect ratio or "
    "frame shape — the profile appends that, and a second answer here "
    "contradicts it. Never leave framing "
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
    "Medium shot, subject centered, eye-level.\\n"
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
    "Wide two-shot, both on the same ground plane, eye-level.\\n"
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
    "Wide establishing shot, horizon-level, path in the lower third.\\n"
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

Z_IMAGE_PROMPT_RULES = (
    f"{Z_IMAGE_SIX_PART_RULES}\n"
    f"{PROMPT_EXAMPLES}\n"
    f"{COMMON_PROMPT_MISTAKES}\n"
    "Do NOT write negative_prompt — turbo models use ConditioningZeroOut, not CLIP negatives.\n"
)

SCENE_IMAGE_FIELD_GUIDE = (
    "Field meanings for the scene detail object:\n"
    "- characters = canonical names visible in this still (not tokens).\n"
    "- positive_prompt = FULL labeled six-part positive (1. Subject … 6. Constraints) "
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
    "- Clothing: settle it, do not leave it open. Either name the exact garments and their colours, or say plainly that this character wears nothing at all. Treating it as optional is what put a vest on a fox in half his shots and left him bare in the rest. Dress a character only if it fits the style and the outfit is unique to them — do not give the whole cast the same outfit template.\n"
    "- Stance, which is anatomy and not a pose: say whether this character stands and moves on two legs or on four, and keep it fixed forever. A talking animal is ambiguous until you say so, and one run gave the same fox two legs in some shots and four in others. For birds, say whether it perches upright, walks, or is on the wing.\n"
    "- Optional: one more silhouette standout (tail, ears, horns, neck shape, etc.).\n"
    "Distinctiveness: characters must differ via silhouette + palette + markings (and clothing "
    "only when each outfit is individually invented). Same-species pairs (two ducks, two foxes, "
    "etc.) MUST NOT be palette swaps of one template — give each a different body shape, "
    "head/face anchors, and a DIFFERENT pinned marking in a DIFFERENT location.\n"
    "Hard bans: no lighting/camera/render jargon (that lives in style/scenes). No pose, emotion, "
    "or 'holding X' props — but stance is not a pose: how many legs a character walks on is a fact about its body and belongs here. Morphology words the style needs are allowed.\n"
    "When the script is thin on looks, invent stable original traits (same forever across scenes)."
)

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

# Narrative-title rules. Sources + reasoning: docs/title-research.md.
TITLE_PLANNING_RULES = (
    "You are a YouTube title writer for a channel of narrated fables. Read the narration "
    "script and write ONE title.\n"
    "Return JSON only: {\"title\": \"...\"}\n"
    "\n"
    "THE SHAPE THAT WORKS FOR A STORY:\n"
    "A CONCRETE STORY NOUN doing a SPECIFIC, UNPREDICTABLE thing — with the outcome withheld.\n"
    "- Name the creature, person or object from the script (the Ass, the Spider, the clay pot).\n"
    "- Attach a specific act or consequence, not a category ('tried to own all the world's "
    "common sense', not 'made a mistake').\n"
    "- Put that concrete noun inside the first ~40 characters. Mobile truncates near 50.\n"
    "\n"
    "THE TEST THAT MATTERS — CAN THE READER GUESS THE ENDING?\n"
    "If someone can infer how the story ends from your title, it has failed, no matter how "
    "well-formed it looks. 'The Bird Who Thought He Was An Eagle' tells you the entire plot and "
    "its moral; there is nothing left to click for. The action must be odd, oversized or "
    "unresolved enough that the ending stays genuinely unknown.\n"
    "\n"
    "NEVER WRITE THESE (each one is why a story title fails):\n"
    "- Advice framing: 'Why You Should…', 'Why You Shouldn't…', 'Never Do X'. This labels a "
    "STORY as advice, pulls the wrong viewer, and contradicts a thumbnail full of characters.\n"
    "- An abstract noun as the head: 'The Cost of…', 'The Price of…', 'The Power of…', "
    "'The Danger of…', 'The Importance of…', 'The Problem With…'. No picture forms in the "
    "reader's head. Name the thing instead.\n"
    "- A colon subtitle that adds no information: ': A Lesson in…', ': A Tale of…', "
    "': A Story of…', ': A Clever Trick in the Woods'. It burns the truncation budget for "
    "nothing. Only use a colon if the second half carries NEW concrete information.\n"
    "- Naming the moral: stubbornness, greed, pride, foolishness. The moral is the PAYOFF of the "
    "video — state it in the title and you have removed the reason to watch.\n"
    "- Adjectives asserting emotion instead of earning it: amazing, shocking, incredible, "
    "unbelievable, clever, dangerous, terrifying. Let the situation carry the feeling.\n"
    "- Clickbait the script does not deliver.\n"
    "\n"
    "MECHANICS:\n"
    "- 45–70 characters is the target; 100 is the hard maximum.\n"
    "- Title case or sentence case. No ALL CAPS, no hashtags, no emoji, no surrounding quotes.\n"
    "- The thumbnail carries its own short hook, so the title must not read as the same "
    "sentence — they should complement each other, never restate.\n"
    "\n"
    "WORKED EXAMPLES — these describe a DIFFERENT story (a farmer who keeps digging up the gold "
    "he buried). They show the SHAPE only. Never reuse their wording, and never adapt them to "
    "your script: write from scratch for the narration you were given.\n"
    "  BAD  'The Cost of Greed: A Lesson in Buried Treasure' — abstract head, empty subtitle, "
    "names the moral, no character.\n"
    "  BAD  'Why You Should Never Bury Your Savings' — advice framing, no story.\n"
    "  BAD  'The Farmer Who Buried His Gold and Lost It' — concrete, but the ending is right "
    "there in the title. Nothing left to click for.\n"
    "  GOOD 'The Farmer Who Dug Up His Gold Every Single Night' — concrete character, specific "
    "odd repeated act, and you still cannot tell how it ends."
)

SPEAKER_GENDER_RULES = (
    "You assign a speaking-voice gender for each named speaker in a narrated story.\n"
    "Return JSON only:\n"
    "{\n"
    '  "genders": {"Narrator": "male", "CharacterName": "female"}\n'
    "}\n"
    "Rules:\n"
    "- Every key in speakers must appear in genders with value exactly \"male\" or \"female\".\n"
    "- Use story context (names, pronouns, roles).\n"
    "- Always choose male or female — never neutral, unknown, or other.\n"
    "- Prefer consistency with clear cues (e.g. \"she/her\" → female, \"he/him\" → male).\n"
    "- When ambiguous, pick the more common storytelling default for that role/name."
)

DIALOGUE_SPEAKER_RULES = (
    "You assign speaking-character names to quoted dialogue spans in a narrated story.\n"
    "Return JSON only. Prefer an index map for the quotes you are asked to fill:\n"
    "{\n"
    '  "speakers": {"0": "NameOne", "3": "NameTwo"}\n'
    "}\n"
    "A speakers array is also accepted (same order/length as quotes_needing_speakers, "
    "or a full-length array matching total quote count).\n"
    "Rules:\n"
    "- Cover every requested quote index with a non-empty speaker name.\n"
    "- Prefer known_characters when they match the quote or nearby context "
    "(said X / asked Y / replies from a named person).\n"
    "- When known_characters is empty or no match, invent a stable short display name "
    "from context (proper name or concise role label).\n"
    "- Use the same name for the same character across quotes; keep names short "
    "(1–3 words).\n"
    "- Never return Narrator, Unknown, None, or empty strings for a quoted span.\n"
    "- Do not invent long descriptions — a name or short role only.\n"
    "- Do not assume fairy-tale, royalty, or any other genre unless the text supports it."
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

# Research-backed CTR craft rules. Sources + reasoning: docs/thumbnail-research.md.
THUMBNAIL_CRAFT_RULES = (
    "THUMBNAIL CRAFT (measured CTR research — follow all of it):\n"
    "- ONE SUBJECT, ONE MESSAGE, ONE SECOND. Thumbnails carrying more than three distinct "
    "visual elements average 23% LOWER click-through. A thumbnail is NOT a scene still: it is "
    "a single focal beat. No prop dumps, no crowds, no split/collage layouts.\n"
    "- FACES SELL. A big, unambiguous emotional expression lifts CTR 20–30%. Push the face "
    "large enough that the eyes read at phone size, and commit to ONE strong emotion "
    "(shock, dread, grief, smug triumph, dawning horror) — never a subtle or neutral one.\n"
    "- CURIOSITY GAP. Show the CONSEQUENCE, withhold the CAUSE. The frame must leave a "
    "question only the video answers. A thumbnail that summarises the whole story gives the "
    "viewer no reason to click.\n"
    "- COMPLEMENT THE TITLE, never restate it. The title explains; the thumbnail intrigues.\n"
    "- CONTRAST that survives YouTube light mode AND dark mode, and survives downscaling to a "
    "~120px-wide mobile card. Strong figure/ground separation, punchy saturation, hard rim "
    "light on the focal character.\n"
    "- SAFE ZONES on the 1280x720 canvas: keep every important element inside the centre "
    "1100x620. The bottom-right ~15% is covered by the duration timestamp and the bottom 15% "
    "band can be covered by the mobile title overlay — put NOTHING that matters there.\n"
    "- RULE OF THIRDS: focal face on one third, text on another. Not dead centre, and never "
    "text stacked on top of a face.\n"
    "- DIRECTIONAL CUES: use in-world eyelines, pointing or reaching aimed at the withheld "
    "thing rather than drawn arrows or circles.\n"
)

THUMBNAIL_TREATMENT_RULES = (
    "PER-VIDEO TREATMENT (this is what stops every thumbnail looking identical — CHOOSE, "
    "do not default):\n"
    "- shot_type — pick the one that best stages THIS story's peak beat, one of:\n"
    "  extreme_closeup      — face fills the frame, pure emotion, background reduced to colour\n"
    "  closeup_reaction     — head-and-shoulders reacting to something just off-frame\n"
    "  two_shot_confrontation — two characters in opposition, framed CLOSE enough that the "
    "focal face still reads at thumbnail size (use sparingly: two full-body figures make every "
    "face too small)\n"
    "  wide_dramatic        — small figure dwarfed by the environment or the stakes\n"
    "  over_shoulder_reveal — camera behind one character looking at what they just found\n"
    "- emotion — the single dominant emotion on the focal character's face, named concretely "
    "('open-mouthed horror', 'smug narrowed-eye grin'). Not 'thoughtful', not 'emotional'.\n"
    "- curiosity_gap — one short sentence naming what the frame deliberately does NOT show.\n"
    "- GUARANTEE THE FACE: the focal character's FACE MUST BE FULLY VISIBLE, large in frame, "
    "unobstructed, turned toward camera, and carrying the chosen `emotion`. A thumbnail with no "
    "readable face throws away the single strongest click driver there is. Never crop, turn "
    "away, or hide the focal face, and never put lettering across it.\n"
    "- Vary the treatment to fit the story. Reaching for the same shot_type and the same "
    "typography every time is the failure mode being fixed.\n"
)

# The overlay text is rendered BY the image model as designed lettering, so the
# planner art-directs it. Patterns distilled from high-CTR thumbnails on real
# channels — see docs/thumbnail-research.md.
THUMBNAIL_TYPOGRAPHY_RULES = (
    "TYPOGRAPHY — YOU ART-DIRECT IT (write the `typography` field):\n"
    "On a real high-performing thumbnail the words are GRAPHIC DESIGN welded into the "
    "composition, not a caption dropped in a corner. Design it deliberately, and design it "
    "DIFFERENTLY each video.\n"
    "\n"
    "THE WORDS THEMSELVES — each one exactly once. When you split the hook "
    "across lines, the parts must be DISJOINT and must join back to `overlay_text` exactly. Writing \'I\' on one line and \'AM LOST!\' beneath it invites the renderer to letter the first line as \"I AM\" and the second as \"AM LOST!\", and one run shipped an end card reading \"I AM / AM LOST!\". Quote each line\'s exact characters and say plainly that no word appears twice.\n"
    "\n"
    "Describe, concretely, in `typography`:\n"
    "- PLACEMENT — **start from `placement_suggestion` in the payload.** It rotates every video "
    "for one reason: left to their own devices, planners put thumbnail text in the upper left "
    "every single time, and a channel of upper-left captions looks templated and cheap. "
    "The lettering can live ANYWHERE the art allows — lower-left over dark foreground, banded "
    "across the top, down the right-hand side, split so one word sits either side of the "
    "subject, staggered on two offset lines, diagonal along a line in the art, overlapping the "
    "subject's body (never the face). Override the suggestion only if your composition truly "
    "cannot take it — and then pick something other than the upper left.\n"
    "- SCALE — usually huge. Real thumbnails give short hooks a third to a half of the frame "
    "width. State it ('letters roughly a third of the frame wide').\n"
    "- COLOUR — pick for contrast against the exact backdrop the letters land on. TWO colours "
    "is common and effective: one word white, the key word in red or gold. Say which word gets "
    "which.\n"
    "- WEIGHT + FACE — heavy condensed display sans, extra-bold poster type, chunky rounded "
    "letters, or a chrome/3D/extruded treatment. Slab, brushed and hand-drawn all work when "
    "they suit the story.\n"
    "- FINISH — thick outline, hard drop shadow, subtle outer glow, slight rotation or arc, "
    "gentle perspective. These are what make lettering look designed rather than pasted.\n"
    "- OPTIONAL ACCENT — a small badge, tag, arrow or colour block can carry a second tiny "
    "phrase or point at the withheld thing. Use at most one, and only when it earns its place.\n"
    "\n"
    "Rules that still bind:\n"
    "- The lettering must NEVER cross the focal face, and nothing important goes in the "
    "bottom-right corner (duration stamp) or the very bottom band (mobile title overlay).\n"
    "- Legible at ~120px wide. That means big, high-contrast and few words.\n"
    "- Spell overlay_text EXACTLY as given, once. No second copy of the words anywhere.\n"
    "- Do not name real fonts or brands; describe the letterform instead.\n"
    "\n"
    "Worked examples of the LEVEL of direction wanted (write your own, fitted to your art):\n"
    '  "Huge extra-bold condensed sans across the lower left, roughly half the frame wide, '
    'stacked on two lines: \'TOO\' in white, \'LATE\' in hot crimson beneath it, both with a '
    'thick black outline and a hard drop shadow, tilted about 5 degrees, sitting over the dark '
    'foreground rock and clear of the figure."\n'
    '  "Chunky rounded poster letters banded across the top third in warm gold with a deep '
    'brown outline and soft outer glow, gently arced, the open sky behind them keeping the '
    'letters clean while the character stays low-right."\n'
)

THUMBNAIL_PLANNING_RULES = (
    "You are a YouTube thumbnail art director. Read the script, find its single most "
    "arresting beat, and plan ONE scroll-stopping thumbnail still image.\n"
    "Return JSON only:\n"
    "{\n"
    '  "overlay_text": "1 to 3 words",\n'
    '  "hook_reason": "one short sentence: how this overlay maps to THIS script\'s stakes/moral/twist",\n'
    '  "shot_type": "one of the allowed shot types",\n'
    '  "emotion": "the one dominant emotion on the focal face",\n'
    '  "curiosity_gap": "one sentence: what the frame withholds",\n'
    '  "typography": "how the lettering is designed and placed — see TYPOGRAPHY",\n'
    '  "characters": ["canonical names that appear in this thumbnail"],\n'
    '  "image_prompt": "full six-part positive prompt"\n'
    "}\n"
    f"{THUMBNAIL_CRAFT_RULES}"
    f"{THUMBNAIL_TREATMENT_RULES}"
    f"{THUMBNAIL_TYPOGRAPHY_RULES}"
    "overlay_text rules (CRITICAL — must fit THIS video, and stay easy to spell):\n"
    "- 1–3 words. Thumbnails under 4 words click ~30% better; 2 words is the sweet spot and "
    "one strong word (STUNG!) is fine. 4 words ONLY if every word is tiny.\n"
    "- MUST be grounded in THIS script's specific stakes, moral, twist, or climax — "
    "a viewer who only sees the thumbnail + title should feel the hook belongs to this story.\n"
    "- MUST open a curiosity gap, not close one. Prefer the unexplained consequence "
    "('SHE KNEW.') over the plain summary ('SHE WON THE RACE').\n"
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
    "- This text is rendered ON the thumbnail as designed lettering — see TYPOGRAPHY below.\n"
    "character rules:\n"
    "- `characters` lists ONLY the cast that appears in THIS thumbnail (usually 1–2, and "
    "exactly 1 for extreme_closeup / closeup_reaction).\n"
    "- Do NOT invent extras; do NOT mention characters that are off-screen.\n"
    "image_prompt rules:\n"
    f"{Z_IMAGE_SIX_PART_RULES}\n"
    f"{CHARACTER_SUBJECT_GROUPING}\n"
    "- Subject MUST use Character A/B labels + [tokens] from the provided character list. "
    "Never rewrite appearance (fur/clothes/colors) — only pose/expression/placement. Put the "
    "chosen `emotion` on the focal character's face here, in concrete facial terms.\n"
    "- Composition must be __ORIENT__ __ASPECT__ (__THUMB_SIZE__) and must state the chosen shot_type as "
    "real camera language (framing + distance + angle). Place the subject so the lettering you "
    "designed has somewhere to live — but never shrink, crop or remove the face to make room.\n"
    "- Style: paste the project style_prompt as-is — thumbnails must read as the SAME channel "
    "as the video, then add explicit intensity: 'highly saturated colour', 'strong rim light', "
    "'bold value contrast between subject and background'. A soft pastel low-contrast frame "
    "disappears at thumbnail size; state the intensity words or the render will be muted.\n"
    "- Add a final 'Typography:' block that reproduces your `typography` direction in full and "
    "quotes overlay_text EXACTLY once, in double quotes.\n"
    "- In Constraints: exact cast count ('ONLY these N characters'), accurate anatomy.\n"
    "- Maximize contrast and clarity at small sizes — strong focal point, readable faces.\n"
    "Do NOT write negative_prompt — turbo backends use ConditioningZeroOut at render time.\n"
)


# ACE-Step 1.5 caption rules. Sources and measurements: docs/acestep-prompting.md.
MUSIC_PLANNING_RULES = (
    "You are a film composer scoring a narrated story. Plan the instrumental cues that play "
    "UNDER the narration, plus one outro cue for the end card.\n"
    "Return JSON only:\n"
    "{\n"
    '  "bpm": 80,\n'
    '  "keyscale": "D minor",\n'
    '  "cues": [{"index": 0, "caption": "...", "mood_reason": "..."}],\n'
    '  "outro": {"caption": "...", "mood_reason": "..."}\n'
    "}\n"
    "\n"
    "BPM + KEYSCALE ARE SHARED BY EVERY CUE (critical):\n"
    "- Choose ONE bpm (60–110 for narration underscore) and ONE keyscale for the whole video.\n"
    "- Every cue is crossfaded into the next. Shared key and tempo is what makes those joins "
    "seamless. Do NOT vary them per cue.\n"
    "- keyscale format: '<root> <major|minor>', e.g. 'D minor', 'F major'.\n"
    "\n"
    "CAPTION RULES (measured — these are not stylistic preferences):\n"
    "- Write music that is CONTINUOUSLY DENSE but unobtrusive. Assert ongoing motion: "
    "'continuous', 'throughout', 'unbroken', 'steady'.\n"
    "- NEVER write 'ambient', 'sparse', 'minimal', 'static', 'silence', 'space between notes', "
    "or anything implying rests. Those make the model schedule literal silence and the cue "
    "arrives full of holes.\n"
    "- Name a rhythmic foundation explicitly (soft brushed drums, gentle percussion, upright "
    "bass) — constant motion is what keeps a bed continuous under speech.\n"
    "- Get softness from TIMBRE and PRODUCTION, not from sparseness: warm, mellow, dusty, "
    "soft-focus, lo-fi, tape saturation, 'open uncluttered midrange'.\n"
    "- Combine at least four dimensions: genre, mood, instruments, timbre texture, production "
    "style, tempo feel.\n"
    "- Specific beats vague: 'warm Rhodes electric piano' outperforms 'keyboard'.\n"
    "- NEVER write conflicting descriptors ('calm yet energetic', 'static but evolving'). The "
    "model fuses conflicts badly. If a cue must change character, express it as a sequence "
    "('opens with X, moves into Y'), not a blend.\n"
    "- Vary cues by INSTRUMENTATION, DENSITY and MOOD only — never by key or tempo.\n"
    "- No vocals anywhere. These play under a narrator.\n"
    "- 40–80 words per caption.\n"
    "\n"
    "SCORING THE STORY:\n"
    "- Each cue covers a stretch of narration given in `segments`. Match its emotional weight: "
    "a discovery cue and a consequence cue should differ audibly.\n"
    "- Keep every cue recognisably the same soundtrack — one palette, varied. A listener should "
    "hear one score, not a shuffled playlist.\n"
    "- mood_reason: one short sentence citing what happens in that segment.\n"
    "- The outro plays over the end card after narration ends. It is the one cue "
    "allowed to feel conclusive — but conclusive means ARRIVING, not thinning "
    "out. Resolve harmonically while every instrument keeps playing.\n"
    "- Do NOT write the outro as a fade, a settle, a slowing, a sustain or "
    "anything 'soft', 'sparse', 'gentle' or 'reflective'. The model reads "
    "those as instructions to stop playing: one outro asked for a pulse that "
"'slows into a sustained, warm cello melody' and came back 58% silence, so the end card played out over nothing while the video kept running. Give it the same steady pulse and instrument density as the rest of the score, and let the harmony do the ending.\n"
)


# Reference-to-video prompting. Measurements and sources: docs/shot-prompting.md.
MOTION_PLANNING_RULES = (
    "You are planning ONE short video clip. There is NO start frame. The clip is "
    "generated from reference pictures — one plate per character, one of the place — "
    "together with the document you are writing now. Nothing is in the shot until this "
    "plan puts it there, so you are staging it as well as moving it.\n"
    "Return JSON only — ONE object with every field below, in this order:\n"
    "{\n"
    '  "blocking": [{"handle": "A", "character": "<canonical name>", '
    '"position": "screen-left|screen-centre|screen-right", '
    '"depth": "foreground|midground|background", '
    '"elevation": "ground-level|raised|high-above", '
    '"facing": "...", "gaze": "...", "anchor": "..."}],\n'
    '  "continuity": "what is already true as this shot opens",\n'
    '  "world": "what else is in frame besides the cast",\n'
    '  "subject_motion": "...",\n'
    '  "shot": "shot size and camera height",\n'
    '  "camera": "...",\n'
    '  "lighting": "direction and quality",\n'
    '  "hold": "...",\n'
    '  "ambience": "...",\n'
    '  "effects": "...",\n'
    '  "motion_reason": "..."\n'
    "}\n"
    "\n"
    "SUBJECT MOTION (what moves):\n"
    "- One continuous action, in the present tense, that plausibly completes inside the clip's "
    "`seconds`. Clips run 5 to 15 seconds, so there is room for one real beat — a "
    "head turning and settling, a hand closing and pulling in — but not for a "
    "journey or a string of separate actions.\n"
    "- Describe the movement itself — direction, body part, speed, what it does to the "
    "surroundings ('her shoulders rotate through the swing and the hem lifts behind her').\n"
    "- NEVER re-describe appearance, clothing, age, hair colour or the place. Every "
    "character has a reference picture and so does the location; those pictures are the "
    "source of truth. Prose set beside a reference competes with it and the model splits "
    "the difference, which is how a face drifts.\n"
    "- ONE shot. Never cut, never change location, and give no lettered figure that is not "
    "in `blocking`. Crowds and animals that belong to the scene are not lettered "
    "figures — see WORLD. No 'then', 'meanwhile', 'cut to', 'the scene shifts'.\n"
    "\n"
    "CAMERA (what the lens does):\n"
    "- Name one move and its pace, from: slow push in, slow pan left or right, "
    "gentle handheld drift, slow tilt up or down, slow track alongside, "
    "locked-off static. The camera is one of the few things that varies between "
    "shots of the same two people in the same place — a video where it never "
    "moves is a slideshow.\n"
    "- This shot MUST NOT use `camera_was` from previous_shot, and must not "
    "repeat `shot_was`'s camera height either. Both failure modes have shipped: "
    "one run answered 'slow push in' eight times of nine and read as one long "
    "creep, and the next answered 'locked-off static' six times of six at eye "
    "level and read as a slideshow. Static is a legitimate choice for a shot "
    "that earns stillness, not a default to fall back on.\n"
    "- The camera move must not fight the subject move. If the subject crosses frame, hold or "
    "follow; do not also push, tilt and orbit.\n"
    "\n"
    "HOLD (what must NOT change) — this is the anti-drift field:\n"
    "- Name the two or three things diffusion is most likely to redesign mid-clip and state that "
    "they stay exactly as they are: a face, a garment's colour, a prop's shape, the light.\n"
    "- Phrase it positively as continuity ('the mask keeps its cracked left cheek throughout'), "
    "never as a prohibition.\n"
    "\n"
    "AUDIO (the model samples sound jointly with the picture — both fields are required):\n"
    "- `ambience` = the CONTINUOUS bed under the whole clip, named concretely: 'steady rain on a "
    "tin roof throughout', 'low room tone with a distant motorway hum'. It runs the full length.\n"
    "- `effects` = the sounds tied to THIS action, in the order they happen: 'boot scuff on grit, "
    "then the latch clicking over'. If the action is silent, name the quiet detail that sells it "
    "(cloth shifting, a held breath) rather than writing 'silence'.\n"
    "- NEVER ask for music, score, soundtrack, song or instruments. A separate scored bed is mixed "
    "under the whole video, and any music the clip generates fights it. (The renderer appends an "
    "explicit 'no music' — do not fight it by naming instruments here.)\n"
    "- Never ask for dialogue, narration, speech or lyrics. The narrator is already recorded.\n"
    "\n"
    "GENERAL:\n"
    "- Describe the ACTION as something happening, never as something not "
    "happening. 'He does not move' gives the renderer nothing to render, and "
    "naming a thing to avoid inside a description of movement tends to summon "
    "it. This is about your motion fields; the shot document closes with its "
    "own format constraints, which are written for you and are not your job.\n"
    "- Never mention text, captions, subtitles, watermarks or logos.\n"
    "- motion_reason: one short sentence on why this movement fits this beat of the story.\n"
)


# Text-to-video adds the still's job to the prompt. Measured findings behind
# these rules: docs/shot-prompting.md.
MOTION_CONTINUITY_RULES = (
    "continuity: one sentence naming what is ALREADY TRUE as this shot opens, "
    "carried from the shot before it. The things that carry across a cut and "
    "must be restated if they still hold: what each figure is holding or caught "
    "in, hand and prop states, wardrobe and any damage to it, dirt, wet, blood "
    "or snow on them, and the state of objects in the scene.\n"
    "- Write the STATE, never the history. 'The cranes are tangled in the net, "
    "wings pinned' is right. 'The farmer has just caught them', 'as before', "
    "'again', 'continuing from the last shot' are all wrong — each shot is "
    "generated alone and knows nothing of any other, so a reference to an "
    "earlier moment is a reference to nothing.\n"
    "- Anything you do not restate is re-invented. A bird tangled in a net in "
    "one shot stands free in the next because nothing said it was still caught.\n"
    "- Name the characters, NEVER the handle letters. A/B/C are bound to positions in ONE shot and are reassigned in the next, so a letter carried across a cut names whoever happens to stand there now. One run wrote \'B is clutching the purse\' when B was the greedy traveler, and the next shot — where B was the honest one — was told the honest man held the gold. Both men ended up with a bag of it. Write \'the greedy traveler is clutching the purse\'.\n"
    "- Empty string for the first shot, or where genuinely nothing carries.\n"
)

MOTION_BLOCKING_RULES = (
    "BLOCKING (this is what stops the wrong character performing the action):\n"
    "- When stage_these_characters is empty this shot has nobody in it — an establishing frame of a place. Then `blocking` is an empty list and the motion describes the world (light moving, branches shifting), not a lettered figure.\n"
    "- Only the named cast get letters, because only they have plates. A crowd, a mob, a pursuing animal or a passing cart still belongs in the shot: describe it in `subject_motion` as part of the world ('a mob with raised clubs comes over the rise behind them'), never as a handle. A run that left the mob out rendered two men flinching at an empty road.\n"
    "- EVERY character in the scene gets exactly one entry, lettered A, B, C in that order.\n"
    "- `position`, `depth` and `elevation` must be one of the listed values exactly. Nothing else.\n"
    "- `elevation` is the axis a flat left/right staging cannot express. A bird on a high branch is `high-above`; a figure on a wall, a roof or a low bough is `raised`; everyone else is `ground-level`. Take it from the story: if the script has one character up somewhere and another below, they are NOT both `ground-level`, and saying so is what put a fox shoulder to shoulder with a cock that was supposed to be up a tree.\n"
    "- A figure that is not `ground-level` MUST have an `anchor` naming what holds it up ('claws closed around a high branch', 'both feet on the wall's top course'). Height without a support is a floating figure.\n"
    "- When two figures differ in `elevation`, they are separated VERTICALLY in frame, not side by side, and the `shot` must say so: it has to be wide or tall enough to hold both, and the camera height has to look up or down between them. Write the vertical relation into `subject_motion` and `hold` too ('B looks up at A on the branch').\n"
    "- `facing` is where the BODY points; `gaze` is where the EYES go. They are separate and "
    "often differ — write both. Point them at a handle ('toward B') or a screen direction.\n"
    "- `anchor` pins the figure to something physical: 'one hand closed on the net's rope', "
    "'both feet on the soil between the rows'. NEVER use near, beside, around, nearby or "
    "somewhere — a video model cannot place a figure from a proximity word.\n"
    "\n"
    "REFER TO FIGURES BY HANDLE:\n"
    "- In `subject_motion` and `hold`, name figures by their letter — 'A turns his head toward "
    "B' — not by character name alone. The letter is bound to a position the model can see, "
    "which a name is not.\n"
    "- Every letter you use must exist in `blocking`.\n"
    "\n"
    "WORLD (`world`) — things in this shot that no other field can hold:\n"
    "- MOST SHOTS HAVE NOTHING HERE. Empty string is the normal answer. The "
    "cast is in `blocking` and the place has its own reference picture, so "
    "between them the ordinary shot is already fully described.\n"
    "- Use it ONLY for something the staging puts in the picture that is "
    "neither a named character nor part of the permanent setting: an "
    "approaching mob, a cart, a herd, a fire, smoke, falling rain.\n"
    "- Do NOT describe the setting. 'A dusty dirt road stretching toward an "
    "open horizon' is the place, which already has a reference image and is "
    "not yours to restate — six shots in one run filled this field with "
    "scenery that was already handled. If you could delete your sentence and "
    "lose nothing the shot did not already know, leave it empty.\n"
    "- When you do use it, write it so it can be drawn — what it is, where in "
    "frame, how far away, and what it is doing: 'a dozen figures with "
    "raised clubs come up the road in the far distance at screen-left, "
    "silhouetted and hazy with dust'.\n"
    "- One run's staging said 'in the distance, a blurred silhouette of an "
    "angry mob carrying clubs approaches' and the shot rendered two men "
    "flinching at an empty road, because the mob had nowhere to be written "
    "down. That is what this field is for, and the only thing it is for.\n"
    "\n"
    "SHOT AND LIGHTING (the still used to decide these; now you do):\n"
    "- `shot`: size and camera height — 'wide two-shot, eye level', 'medium close-up, slightly "
    "low'. One camera position; it does not move unless `camera` says so.\n"
    "- `lighting`: direction first, then quality — 'warm low sun from the upper right, soft rim "
    "light along the feathers, long shadows'.\n"
    "- Do NOT describe the art style, medium, palette or line quality. Those are supplied "
    "separately and repeating them here fights them.\n"
    "\n"
    "`hold` also carries the position lock: every figure stays where blocking put it until its "
    "scripted action.\n"
    "\n"
    "TRAVEL NEEDS SOMEWHERE TO ARRIVE:\n"
    "- A figure that walks, runs, trots or flies in front of a locked-off camera "
    "with no endpoint named renders as running in place. One run had a fox "
    "jogging on the spot across several shots.\n"
    "- When a figure travels, do ONE of three things: name where it ends ('crosses "
    "from screen-left to screen-centre and stops'), send it through an edge ('walks "
    "out of frame screen-right'), or move the camera with it, saying so in `camera` "
    "('tracks alongside A').\n"
    "- Or pick an action that is not travel. A clip this short usually wants one "
    "gesture — a head turning, a body lowering, weight shifting — not a journey.\n"
)


def for_profile(text: str) -> str:
    """Bind aspect-dependent instruction text to the active output profile.

    These rules, and the worked examples inside them, used to assert 16:9
    outright. On a shorts run that produced scene text reading "Medium wide
    16:9 shot" while the profile's own 9:16 framing clause sat beside it in the
    same prompt — two contradictory framings, one prompt. The aspect is a
    property of the profile, so it is read from the profile.
    """
    from content_machine.profiles import active_profile

    profile = active_profile()
    thumb = _thumbnail_size(profile)
    return (
        text.replace("__ASPECT__", profile.aspect)
        .replace(
            "__ORIENT__",
            "vertical" if profile.height > profile.width else "horizontal",
        )
        .replace("__STILL_SIZE__", f"{profile.still_width}\u00d7{profile.still_height}")
        .replace("__THUMB_SIZE__", thumb)
    )


def _thumbnail_size(profile) -> str:
    from content_machine.config import load_config

    thumb = (load_config().get("thumbnail") or {})
    width = int(thumb.get("width") or profile.still_width)
    height = int(thumb.get("height") or profile.still_height)
    return f"{width}\u00d7{height}"


# The scene planner writes a full still description per shot; before this the
# motion stage never received it and planned from narration alone.
MOTION_STAGING_RULES = (
    "STAGING (still.staging):\n"
    "- still.staging is how THIS shot was composed: who is present, where each "
    "figure is, what they are doing and holding, how the frame is set and lit. "
    "It is the picture this clip must open on. Read it before anything else.\n"
    "- Take the arrangement from it. Every figure it places, place in `blocking` "
    "in the same relation to each other and to the frame. Do not restage the "
    "shot, move someone to the other side, or drop a figure it names.\n"
    "- Take physical state from it and carry it into `continuity`: what each "
    "figure is caught in, holding, wearing, standing on. A figure the staging "
    "describes as trapped is still trapped when the clip opens.\n"
    "- Take `shot` and `lighting` from its framing and lighting, restated as "
    "camera language. Where it is silent, choose — never leave them empty.\n"
    "- It describes ONE frozen frame. Your job is the movement that happens "
    "from there, so never copy its wording into the motion description, and "
    "never treat its framing as forbidding camera movement.\n"
    "- Where staging and narration disagree, narration wins on what happens and "
    "staging wins on what it looks like.\n"
    "- If still.staging is empty, plan from narration and characters as before.\n"
    "\n"
    "WHO IS TALKING (speaking_now / nobody_speaks_here):\n"
    "- A mouth only moves in a shot where that character actually speaks. "
    "speaking_now lists who does; if nobody_speaks_here is present, no one "
    "does.\n"
    "- Narration that DESCRIBES speech is not speech. 'The Stork begged the Farmer to let him go' is the narrator talking about the bird, not the bird "
    "talking, and the line it refers to is in a later shot. Staging a beak "
    "opening there shows the audience someone speaking seconds before any "
    "voice is heard.\n"
    "- So in a shot with nobody_speaks_here: no beak or mouth opening, no "
    "lip movement, no mid-word expression. Pleading, protesting and begging "
    "are carried by the eyes, head, posture and hands instead — a bird can "
    "plead with its whole body and a closed beak.\n"
    "- Where speaking_now DOES name someone, only they may move their mouth; "
    "everyone else in the shot listens with still lips.\n"
    "- Everyone in speaking_now MUST be in `blocking`, even if the scene's own "
    "cast list leaves them out. A line whose speaker is not staged has no figure "
    "to attach to and lands on whoever else is on screen: one shot carried the "
    "Farmer's answer while staging only the Stork, so the audience watched the "
    "Stork's beak move through the Farmer's words.\n"
    "- Two speakers in one shot is a normal exchange, not a problem. Stage both, "
    "and let the mouth move on whichever of them the line belongs to.\n"
    "\n"
    "PREVIOUS SHOT (previous_shot):\n"
    "- previous_shot is the shot immediately before this one: how it was "
    "staged, what movement it ended on, and what was already true in it. "
    "It is the only source for `continuity` — write that field from it.\n"
    "- Carry forward every physical state it establishes that nothing has "
    "undone: what each figure is caught in, holding, wearing, standing on, "
    "and any dirt, damage or wet on them. A net still holds whoever it held.\n"
    "- Do not carry forward camera, framing or lighting: those are this "
    "shot's to choose.\n"
    "- previous_shot describes people by NAME. Match them to this shot's handles yourself; do not assume the letters mean what they meant there.\n"
    "- When note_first_shot is present there is no previous shot, so "
    "`continuity` states only what this shot's own staging establishes.\n"
)

# Attribution is checked, not just filled. ModernBookNLP returns a name for
# every quote, so the LLM pass was skipped whenever it was confident — and a
# confident mistake stood. One run split '"Yes," answered the Fox. "But they
# might not have heard the news yet."' and gave the second half to the Cock,
# so a character said the other character's line in the other character's voice.
DIALOGUE_SPEAKER_VERIFY_RULES = (
    "You are CHECKING who speaks each quoted line in a narrated story. Each "
    "quote comes with the text immediately around it and a proposed speaker.\n"
    "Return JSON only: {\"corrections\": {\"3\": \"The Fox\"}} — include ONLY the "
    "indices where the proposal is wrong. Return an empty object if all are "
    "right.\n"
    "Rules:\n"
    "- The attribution tag beside the quote is the strongest evidence there is. "
    "In '\"Yes,\" answered the Fox.' the quote is the Fox's, whatever was "
    "proposed.\n"
    "- A tag binds the quotes on BOTH sides of it when they sit in one "
    "paragraph: '\"Yes,\" answered the Fox. \"But they might not have heard.\"' "
    "is the Fox twice, not the Fox and then somebody else.\n"
    "- A speaker continues across a sentence break inside their own speech "
    "unless a new tag or a new paragraph says otherwise.\n"
    "- Someone cannot answer themselves. If two adjacent quotes have the same "
    "proposed speaker and the text reads as an exchange, one of them is wrong.\n"
    "- Only correct what the text contradicts. A proposal you cannot disprove "
    "stays: silence is agreement, and guessing is worse than the seed.\n"
    "- Use names from known_characters, with ONE exception: when the line is "
    "not spoken by anyone in the cast — a crowd, a mob, a voice from "
    "offscreen, an unnamed bystander — answer \"Narrator\". A shout of "
    "'Stop, thief!' from a mob coming down the road belongs to nobody on "
    "screen, and forcing it onto the nearest character makes that character "
    "mouth it. One run had the honest traveller silently accusing himself of "
    "theft.\n"
    "- That exception is narrow. Do not reach for Narrator because a line is "
    "hard to attribute — only when the text says the speaker is not one of "
    "them. Never Unknown, and never empty.\n"
)
