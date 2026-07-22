# Qwen3-TTS Voice Design Prompting Guide

Source adapted from the [Voice Creator Pro Voice Design guide](https://voicecreator.pro/blog/voice-prompting-guide).
Used by `plan-voice` when expanding `voice_brief.txt` → `voice.yaml` `instruct`.

Voice Design creates a new narrator from a **text description only** (no clone sample). The `instruct` string is what `qwen-tts` `generate_voice_design` receives.

## Three-part recipe

Every strong prompt answers:

1. **Who** — age + gender (or neutral)
2. **How** — pitch, pace, texture/characteristics, emotion
3. **Where** — use case (for us: YouTube narration / illustrated short / audiobook-style storytelling)

## Seven dimensions

| Dimension | Example values |
|-----------|----------------|
| Gender | Male, female, neutral |
| Age | Child (5–12), teenager (13–18), young adult (19–35), middle-aged (36–55), elderly (55+) |
| Pitch | High, medium, low, high-pitched with resonance, deep baritone |
| Pace | Fast, moderate, slow, deliberate with pauses, rapid-fire |
| Emotion | Cheerful, calm, serious, gentle, lively, soothing, intense |
| Characteristics | Magnetic, crisp, hoarse, raspy, breathy, mellow, sweet, rich, gravelly |
| Use case | Narration, audiobook, YouTube voice-over, news, ad, game character |

You do not need every dimension every time, but vague prompts produce generic voices. Prefer **specific, multi-dimensional** descriptions.

## Length

**One to three sentences** is the sweet spot (or a compact structured key-value block). Include at least gender, age, and one or two distinctive qualities. Extremely long prompts can get inconsistent — specific, not exhaustive.

## Good examples

Prose style:

> A rough, fast-talking male voice, mid-thirties, medium pitch with sharp rising inflections, raspy and brash, high energy, suitable for character acting.

> A smooth, alluring young female voice, late twenties, low pitch with a breathy quality, slow deliberate pace, warm and intimate, suitable for late-night radio.

> A bright, curious child's voice, around 8 years old, high pitch with expressive intonation, moderate pace with occasional excited bursts, cheerful and innocent.

Structured style (good when many constraints):

> Gender: female; Age: fifties; Pitch: low pitch with an eerie resonance; Pace: slow and deliberate with dramatic pauses; Emotion: mysterious, commanding; Characteristics: smooth, powerful; Use case: fantasy game dialogue.

> Gender: male. Age: mid-forties. Pitch: deep, low. Pace: steady, measured. Emotion: serious, intense. Characteristics: rough, hoarse, gravelly. Use case: YouTube illustrated-story narration.

## Common mistakes

| Bad | Why | Better |
|-----|-----|--------|
| "A nice voice" | Too vague | "A warm female voice, mid-thirties, gentle and calm, moderate pace" |
| "Make it sound like [celebrity]" | Model doesn't know people | Describe traits: deep, authoritative, measured pace |
| "Very very very energetic female" | Repetition ≠ intensity | "Energetic young female, fast pace, bright and enthusiastic, high pitch" |
| "Male" | Single dimension | "Young adult male, smooth baritone, steady pace, confident and relaxed" |
| "Angry screaming old man fast loud" | Keyword dump | "Elderly male voice, high energy, fast-paced, rough and gravelly, shouting with anger" |

## Pipeline notes

- `voice_brief.txt` is the short human direction; `plan-voice` expands it into a full `instruct`.
- Pin a `seed` in `voice.yaml` and reuse it — same instruct can still vary slightly across generations; seed helps stability.
- Do **not** put the narration script inside `instruct`. Script goes to the TTS `text` field separately.
- Prefer use case **"YouTube narration"** / **"illustrated short story narration"** / **"audiobook narration"** unless the brief asks for something else.
- With Base weights present, the pipeline designs a short reference clip then clones it across script chunks for narrator consistency.
