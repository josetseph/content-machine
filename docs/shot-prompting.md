# What the shot document says, and why

Rules taken from the Higgsfield skill set (`higgsfield stuff/content skills/`)
and MiniMax's own prompting guide, kept here so the reasons survive the code.

## The two that fix faults we actually hit

**Dialogue starts at the top of the shot.** "If immediate speech is required:
the line begins within the first 0.3 seconds of the main shot." MiniMax's known
failure is reading a reference audio from 0 s regardless of where silence says
the line starts — so a track padded with leading silence produces a mouth that
moves at the wrong time. State the timing instead of encoding it.

**Say what is already true.** The continuity list is explicit about what carries
across a cut: wardrobe, wounds, props, *hand states*, blood/snow/dirt/water,
*object states*, emotional progression. A bird tangled in a net stands free in
the next shot because nothing restated that it was caught.

Note the tension with context isolation: never write "again", "as before",
"continues", "from last shot". State the **state**, not the history.

## Blocking

Per figure: screen position, world position, distance from a landmark or another
character, body facing, gaze direction, movement direction, and depth plane.

Body direction and eye direction are separate and both get written.

Banned when accuracy matters: near, around, beside, somewhere, nearby. Replaced
by: within 1 metre · touching · both feet on the soil · hand on the handle ·
back against the wall.

## Optics

"Responds better to observable lens results than to camera metadata." Do not use
millimetres, f-stops, ISO or lens brand names as the primary control. Use
diagonal field of view in degrees, physical camera distance, and the visible
optical outcome.

Anchors: 8° · 18° · 29° · 47° · 84° · 107°.

Content must match the lens — face portrait, environmental action, detail and
distant observation are different classes, and mixing them in one beat causes
lens drift. Each choice carries a stack of observable phrases (background
compressed flat, razor focus, deep edge-to-edge focus) rather than a number
alone.

## Lighting

A priority constraint, not decoration. Define the primary source, its direction,
which side of it the camera is on, which side of the subject is rim or shadow,
and what the exposure is for.

## Density

Dense where control matters: the plate's role (its prose anchor is dropped when a
plate exists — the picture is the anchor), blocking, first frame, gaze,
landmark proximity, hand and prop states, timed action, optics, lighting,
physics, dialogue. Lean everywhere else. "Improvement comes from stronger
signal, not more bloat."

## Negatives

No trailing block of them. Positive control is stronger: write the desired state,
and put the forbidden failure locally next to the rule it protects — "faces
remain in deep shadow; no flat front light" rather than a list at the end.

## References

The reference image is the source of truth for face, body, proportions, costume,
identity. Do not overwrite it with prose. The anchor is
`age/role + body type + current state + critical visible anchors + action-critical
prop or body state`, and nothing else.
