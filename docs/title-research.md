# Title research → planning rules

Source notes behind `TITLE_PLANNING_RULES` in `src/content_machine/llm_instructions.py`.

## Most published advice does not apply to us

Nearly all 2026 title guidance is written for tutorial, listicle and creator-advice content:
"7 Things That Doubled My Views", "The exact setup I used to fix X in Y minutes", odd numbers
outperforming even ones by ~20%. None of that transfers to narrated fables — there is no number to
promise and no transformation to sell.

Three findings **do** transfer:

### 1. Length and front-loading

- **55–70 characters** is the optimal band; hard cap is 100.
- Mobile truncates around **50–60 characters**, desktop around 60–70.
- So the hook must land in the **first ~50 characters**; detail trails after.

### 2. Specificity beats vague intrigue — this is the 2026 shift

The advice has moved *against* pure mystery. "You won't believe this…" underperforms "the exact
setup I used to fix X". Replace abstract words with concrete ones; when there is no number to
anchor with, anchor with a named object, a place, or a specific action.

For us that means a **concrete story noun** — the creature, the object, the act — not an abstract
noun like *cost*, *price*, or *lesson*.

### 3. Emotion and power words

Titles with strong emotional triggers measure up to **+20% CTR**; power words about **+34%**. But
emotion has to come from the *situation*, not from adjectives asserting it ("amazing", "shocking").

## No usable channel data yet

An earlier draft of this doc ranked the channel's own titles by views and drew conclusions from a
39,000-view outlier. **That video was paid-promoted**, so its views say nothing about its title, and
the comparison it anchored — two titles sharing the same `The [Character] Who [Action]` shape
landing 39,000 and 8 views — is meaningless.

What remains organic is 45 / 25 / 8 / 6 / 2 views across five videos. That is too small a range, on
too new a channel, to differentiate anything: those numbers are governed by having no subscriber
base and no distribution, not by wording.

**So every rule below rests on the published research, not on this channel.** Revisit once there is
real organic data — a few dozen videos with meaningful impression counts — because channel-specific
evidence would beat general advice if it existed.

## Anti-patterns, and why

These are discouraged by the research above, or follow from it. They are **not** validated against
this channel's performance — see the note above.

| Pattern | Example | Problem |
| --- | --- | --- |
| Advice-lecture framing | "Why You Should Never Speak Unless You Mean It" | Labels a *story* as advice. Attracts the wrong viewer, and clashes with a thumbnail full of animals — title and thumbnail must tell one story. |
| Abstract noun head | "The Dangerous Price of…", "The Cost of Stubbornness" | Abstract where the research demands concrete. No image forms in the reader's head. |
| Empty colon subtitle | "…: A Lesson in Foolish Choices", "…: A Clever Trick in the Woods" | Adds characters without adding information, and eats the mobile truncation budget. |
| Naming the moral | "The Cost of Stubbornness" | The moral is the payoff. Stating it up front removes the reason to watch. |
| Asserted emotion | "clever", "amazing", "dangerous", "shocking" | Emotion must come from the situation. Adjectives claiming it are filler. |
| Inferable ending | "The Bird Who Thought He Was An Eagle" | Closes the curiosity gap instead of opening one — the reader already knows the whole plot. |

The current project's title — **"The Cost of Stubbornness: A Lesson in Foolish Choices"** — hits
four of the six at once, which is what prompted this pass.

## Rules encoded

**Require:**
- A concrete story noun (creature, person, object) inside the first ~40 characters
- A specific action or consequence attached to it
- The outcome left unresolved — a reader must not be able to infer the ending
- 45–70 characters preferred, 100 hard max
- Wording distinct from the thumbnail overlay, which opens its own gap; the pair should complement,
  never restate each other

**Reject (validated, with retry feedback):** advice-lecture openings, abstract-noun heads, empty
colon subtitles, moral-naming, asserted-emotion adjectives.

`plan-title` previously raised on the first validation failure. It now retries three times with the
rejection reason fed back, matching `plan-thumbnail` — otherwise stricter rules would abort a whole
pipeline run.

## Sources

- [Postlia — YouTube title length: character limit & CTR sweet spot](https://postlia.com/blog/youtube-title-length)
- [Fluxnote — YouTube title character limit 2026](https://fluxnote.io/guides/youtube-title-character-limit-2026)
- [TitleGen — How to fix low YouTube CTR: the clarity-first blueprint](https://titlegen.ai/articles/how-to-fix-low-youtube-ctr)
- [Automateed — Optimizing YouTube titles for clicks](https://www.automateed.com/optimizing-youtube-titles-for-clicks)
- [Humble & Brag — 12 rules for higher CTR](https://humbleandbrag.com/blog/youtube-title-best-practices)
- [Overseeros — Title formulas from high-performing videos](https://www.overseeros.com/blog/youtube-title-formulas-that-actually-get-clicks)
- [InfluenceFlow — YouTube SEO 2026: titles & descriptions](https://influenceflow.io/resources/optimized-video-titles-and-descriptions-the-complete-2026-youtube-seo-guide/)
