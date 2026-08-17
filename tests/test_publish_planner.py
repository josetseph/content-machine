import pytest

from content_machine.description_planner import (
    _assemble_description,
    _chapter_count_hint,
    _clean_chapter_title,
    _format_chapter_time,
    _normalize_hashtags,
    _resolve_chapter_lines,
    _validate_description,
)
from content_machine.models import ThumbnailPlan, VideoDescriptionPlan, VideoTitlePlan
from content_machine.thumbnail_generator import build_thumbnail_job
from content_machine.thumbnail_planner import (
    _assemble_thumbnail,
    _validate_thumbnail,
    harden_thumbnail_positive,
)
from content_machine.title_planner import _validate_title


def test_validate_title_rejects_empty():
    with pytest.raises(RuntimeError, match="empty title"):
        _validate_title(VideoTitlePlan(title=""))


def test_validate_title_rejects_too_long():
    with pytest.raises(RuntimeError, match="100 characters"):
        _validate_title(VideoTitlePlan(title="x" * 101))


def test_validate_title_accepts_good_title():
    _validate_title(VideoTitlePlan(title="The Secret Life of Soil Microbes"))


def test_format_chapter_time():
    assert _format_chapter_time(0) == "0:00"
    assert _format_chapter_time(65) == "1:05"
    assert _format_chapter_time(3661) == "1:01:01"


def test_normalize_hashtags_strips_hash_and_dedupes():
    assert _normalize_hashtags(["#Fables", "fables", "HareAndTortoise", "!!"]) == [
        "Fables",
        "HareAndTortoise",
    ]


def test_assemble_description_with_chapters_and_hashtags():
    plan = _assemble_description(
        {
            "hook": "A race nobody expected to flip.",
            "body": "The Hare mocks the Tortoise, then pays for his nap.",
            "cta": "If you liked this fable, subscribe for more.",
            "hashtags": ["fables", "HareAndTortoise"],
        },
        chapters=["0:00 Hare was making fun", "0:21 So the Fox"],
    )
    assert "A race nobody expected" in plan.description
    assert "Chapters:\n0:00 Hare was making fun" in plan.description
    assert "#fables" in plan.description
    assert plan.hashtags == ["fables", "HareAndTortoise"]
    _validate_description(plan, "Slow And Steady Wins")


def _sample_anchors() -> list[dict]:
    # ~4.5 min story with dense scene starts (like the old one-per-scene bug).
    times = [0.0, 7, 13, 20, 27, 42, 55, 66, 80, 95, 120, 150, 180, 210, 240, 270]
    return [
        {"id": i, "start": float(t), "snippet": f"Narration fragment number {i}"}
        for i, t in enumerate(times)
    ]


def test_chapter_count_hint_scales_with_duration():
    anchors = _sample_anchors()
    hint = _chapter_count_hint(anchors)
    assert 4 <= hint <= 12


def test_clean_chapter_title_trims_junk():
    assert _clean_chapter_title("  and he put it.  ") == "and he put it"
    assert len(_clean_chapter_title("x" * 80)) <= 48


def test_resolve_chapters_snaps_anchor_ids_and_forces_zero():
    anchors = _sample_anchors()
    lines = _resolve_chapter_lines(
        [
            {"anchor_id": 0, "title": "Anansi the spider"},
            {"anchor_id": 5, "title": "Hoarding common sense"},
            {"anchor_id": 10, "title": "Climbing the tree"},
            {"anchor_id": 13, "title": "The boy's advice"},
            {"anchor_id": 15, "title": "Wisdom for everyone"},
        ],
        anchors,
        count_hint=5,
    )
    assert lines[0].startswith("0:00 ")
    assert "Anansi the spider" in lines[0]
    assert any("Hoarding common sense" in line for line in lines)
    assert len(lines) >= 3
    # Not one line per dense scene.
    assert len(lines) <= 8


def test_resolve_chapters_falls_back_when_llm_sparse():
    anchors = _sample_anchors()
    lines = _resolve_chapter_lines(
        [{"anchor_id": 0, "title": "Only one"}],
        anchors,
        count_hint=5,
    )
    assert lines[0].startswith("0:00 ")
    assert len(lines) >= 3


def test_resolve_chapters_drops_too_close_beats():
    anchors = _sample_anchors()
    lines = _resolve_chapter_lines(
        [
            {"anchor_id": 0, "title": "Open"},
            {"anchor_id": 1, "title": "Too soon"},  # 7s — under 10s gap
            {"anchor_id": 5, "title": "Later beat"},
            {"anchor_id": 10, "title": "Climax"},
        ],
        anchors,
        count_hint=4,
    )
    assert not any("Too soon" in line for line in lines)
    assert any("Later beat" in line for line in lines)


def test_validate_description_rejects_title_copy():
    title = "Slow And Steady Wins The Race — A Classic Fable Retold"
    assert len(title) >= 40
    with pytest.raises(RuntimeError, match="identical"):
        _validate_description(
            VideoDescriptionPlan(description=title),
            title,
        )


def test_harden_thumbnail_preserves_the_planners_typography():
    """The lettering is art direction — a fixed override is what made every
    thumbnail identical, so the LLM's own design must survive."""
    design = (
        "Huge extra-bold condensed sans across the lower left, half the frame wide, "
        "'HE' in white and 'SLEPT' in hot crimson, thick black outline, tilted five degrees"
    )
    hardened = harden_thumbnail_positive(
        "1. Subject: Character A: [hare], sleeping. 2. Scene: forest. "
        "3. Composition: wide. 4. Lighting: sunset. 5. Style: cartoon. "
        f"6. Constraints: two characters. Typography: {design}.",
        overlay_text="HE SLEPT!",
        style_prompt="Classic rubber hose.",
        cast_count=2,
    )
    assert "hot crimson" in hardened
    assert "tilted five degrees" in hardened
    assert 'reads EXACTLY "HE SLEPT!"' in hardened
    assert "letter-perfect spelling" in hardened
    assert "no lettering across the face" in hardened
    assert "ONLY these 2 characters" in hardened
    assert hardened.lower().count("typography:") == 1


def test_typography_field_overrides_an_inline_prompt_block():
    """The validated field is the source of truth; a lazy inline block loses."""
    hardened = harden_thumbnail_positive(
        "1. Subject: Character A: [owl]. Typography: small grey text.",
        overlay_text="GONE",
        typography="towering gold slab letters banded across the top",
    )
    assert "towering gold slab letters" in hardened
    assert "small grey text" not in hardened


def test_harden_thumbnail_uses_the_typography_argument_when_the_prompt_omits_it():
    hardened = harden_thumbnail_positive(
        "1. Subject: Character A: [owl], staring. 6. Constraints: one character.",
        overlay_text="TOO LATE",
        typography="towering gold slab letters banded across the top, deep brown outline",
    )
    assert "towering gold slab letters" in hardened
    assert 'reads EXACTLY "TOO LATE"' in hardened


def test_harden_thumbnail_designs_differ_between_videos():
    base = "1. Subject: Character A: [owl]. 6. Constraints: one character."
    a = harden_thumbnail_positive(
        base, overlay_text="TOO LATE",
        typography="navy slab lettering low-left with a thick white outline",
    )
    b = harden_thumbnail_positive(
        base, overlay_text="TOO LATE",
        typography="gold chrome letters arced across the top with a soft glow",
    )
    assert a != b
    assert "navy slab" in a and "gold chrome" in b


def test_harden_thumbnail_composite_mode_asks_for_a_clean_plate():
    """With compositing the model must reserve space, not spell the hook."""
    hardened = harden_thumbnail_positive(
        "1. Subject: Character A: [owl], staring. 6. Constraints: one character.",
        overlay_text="TOO LATE",
        text_color="white",
        text_anchor="upper_center",
        render_text=False,
    )
    assert "clean uncluttered plate" in hardened
    assert "upper-center" in hardened
    assert "no words, no letters" in hardened
    assert "TOO LATE" not in hardened
    assert "letter-perfect" not in hardened


def test_validate_thumbnail_composite_mode_requires_clean_plate():
    plan = _valid_plan(
        image_prompt="1. Subject: Character A: Hare sleeping. 6. Constraints: cast."
    )
    with pytest.raises(RuntimeError, match="clean-plate lock"):
        _validate_thumbnail(plan, "A Totally Different Title", render_text=False)

    ok = _valid_plan(
        image_prompt=(
            "1. Subject: Character A: Hare sleeping. 6. Constraints: cast. "
            "Typography: leave the clear empty upper-left region as a clean "
            "uncluttered plate."
        )
    )
    _validate_thumbnail(ok, "A Totally Different Title", render_text=False)


def test_harden_thumbnail_falls_back_when_no_design_is_supplied():
    """No typography at all still yields a usable, spelled-correctly lock."""
    hardened = harden_thumbnail_positive(
        "1. Subject: Character A: [owl]. 6. Constraints: one character.",
        overlay_text="GONE",
    )
    assert "high-contrast display lettering" in hardened
    assert 'reads EXACTLY "GONE"' in hardened


def test_validate_thumbnail_rejects_long_overlay_words():
    plan = ThumbnailPlan(
        overlay_text="HE ACTUALLY WON?!",
        image_prompt='Typography: EXACT "HE ACTUALLY WON?!" letter-perfect.',
        seed=1,
        hook_reason="Hare finally wins after a late sprint in the race.",
    )
    with pytest.raises(RuntimeError, match="max 7"):
        _validate_thumbnail(plan, "The Mistake That Cost the Hare Everything")


def _valid_plan(**overrides) -> ThumbnailPlan:
    base = dict(
        overlay_text="HE SLEPT HARD",
        image_prompt=(
            '1. Subject: Character A: Hare sleeping. 2. Scene: path. '
            '3. Composition: wide. 4. Lighting: sun. 5. Style: toon. '
            '6. Constraints: cast. Typography: giant crimson slab lettering lower-left. '
            'The lettering reads EXACTLY "HE SLEPT HARD" — letter-perfect spelling, once only.'
        ),
        seed=1,
        hook_reason="Hare naps mid-race while Tortoise keeps walking.",
        shot_type="closeup_reaction",
        emotion="slack-jawed disbelief",
        curiosity_gap="The finish line result is kept out of frame.",
        typography="Huge extra-bold condensed sans stacked two lines across the lower left, roughly half the frame wide, 'HE' in white and 'SLEPT' in hot crimson, thick black outline with a hard drop shadow, tilted five degrees over dark rock.",
        text_color="yellow",
        text_anchor="upper_left",
    )
    base.update(overrides)
    return ThumbnailPlan(**base)


def test_validate_thumbnail_overlay_word_count():
    _validate_thumbnail(
        _valid_plan(),
        "What Happens Beneath Your Feet",
        characters={"Hare": "white fur"},
    )


def test_validate_thumbnail_rejects_five_word_overlay():
    plan = _valid_plan(
        overlay_text="HE SLEPT AND THEN LOST",
        image_prompt='Typography: EXACT "HE SLEPT AND THEN LOST" letter-perfect.',
    )
    with pytest.raises(RuntimeError, match="1–3 words"):
        _validate_thumbnail(plan, "A Totally Different Title")


def test_validate_thumbnail_rejects_unknown_treatment():
    with pytest.raises(RuntimeError, match="shot_type"):
        _validate_thumbnail(
            _valid_plan(shot_type="dutch_angle"),
            "What Happens Beneath Your Feet",
        )
    with pytest.raises(RuntimeError, match="curiosity_gap"):
        _validate_thumbnail(
            _valid_plan(curiosity_gap="unclear"),
            "What Happens Beneath Your Feet",
        )


def test_validate_thumbnail_requires_real_typography_direction():
    """A thin typography field means every thumbnail collapses to the same look."""
    with pytest.raises(RuntimeError, match="art-direct"):
        _validate_thumbnail(
            _valid_plan(typography="big yellow text"),
            "What Happens Beneath Your Feet",
        )


def test_anchor_enums_only_bind_on_the_compositing_path():
    plan = _valid_plan(
        text_anchor="lower_right",
        image_prompt=(
            "1. Subject: Character A: Hare. 6. Constraints: cast. "
            "Typography: leave the clear empty upper-left region as a clean "
            "uncluttered plate."
        ),
    )
    with pytest.raises(RuntimeError, match="text_anchor"):
        _validate_thumbnail(plan, "A Totally Different Title", render_text=False)
    # baked mode does not use anchors at all, so the same plan is fine there
    _validate_thumbnail(_valid_plan(text_anchor="lower_right"), "A Totally Different Title")


def test_validate_thumbnail_rejects_two_characters_in_closeup():
    plan = _valid_plan(
        shot_type="extreme_closeup",
        image_prompt=(
            '1. Subject: Character A: Hare sleeping. Character B: Tortoise walking. '
            '6. Constraints: cast. Typography: crimson slab lettering. '
            'The lettering reads EXACTLY "HE SLEPT HARD" — letter-perfect spelling.'
        ),
    )
    with pytest.raises(RuntimeError, match="single-character frame"):
        _validate_thumbnail(
            plan,
            "What Happens Beneath Your Feet",
            characters={"Hare": "white fur", "Tortoise": "olive shell"},
        )


def test_validate_thumbnail_rejects_missing_hook_reason():
    plan = ThumbnailPlan(
        overlay_text="HE SLEPT!",
        image_prompt='Typography: EXACT "HE SLEPT!" letter-perfect.',
        seed=1,
        hook_reason="",
    )
    with pytest.raises(RuntimeError, match="hook_reason"):
        _validate_thumbnail(plan, "A Totally Different Title")


def test_validate_thumbnail_rejects_title_copy():
    plan = ThumbnailPlan(
        overlay_text="Secret Soil Life",
        image_prompt='Large text "Secret Soil Life" letter-perfect over rich dark earth.',
        seed=1,
        hook_reason="Underground creatures reveal a hidden world in the soil.",
    )
    with pytest.raises(RuntimeError, match="different wording|title fragment"):
        _validate_thumbnail(plan, "Secret Soil Life Revealed")


def test_validate_thumbnail_requires_overlay_in_prompt():
    plan = ThumbnailPlan(
        overlay_text="Hidden World Below",
        image_prompt="A dramatic close-up of soil with worms. letter-perfect.",
        seed=1,
        hook_reason="Camera dives under the dirt into a secret ecosystem.",
    )
    with pytest.raises(RuntimeError, match="overlay_text"):
        _validate_thumbnail(plan, "Underground Mysteries")


def test_assemble_thumbnail_expands_tokens_and_hardens():
    plan = _assemble_thumbnail(
        {
            "overlay_text": "HE SLEPT OFF!",
            "hook_reason": "Hare naps mid-race while Tortoise keeps going.",
            "shot_type": "Two Shot Confrontation",
            "typography": (
                "Towering crimson slab letters across the lower left, a third of the "
                "frame wide, thick cream outline and a hard drop shadow, over dark grass"
            ),
            "emotion": "smug narrowed-eye grin",
            "curiosity_gap": "Who actually crosses the line stays off-frame.",
            "text_color": "Crimson",
            "text_anchor": "Upper Right",
            "characters": ["Hare", "Tortoise"],
            "image_prompt": (
                "1. Subject: Character A: [hare], sleeping on the grass. "
                "Character B: [tortoise], crossing the finish line. "
                "2. Scene: racecourse at sunset. 3. Composition: wide 16:9. "
                "4. Lighting: golden hour. 5. Style: placeholder. "
                "6. Constraints: two characters. Typography: ignore me."
            ),
        },
        "script body",
        "Video Title Here",
        characters={
            "Hare": "An adult male hare with pure white fur and a yellow vest.",
            "Tortoise": "An elderly male tortoise with an olive shell and red bandana.",
        },
        style_prompt="Classic rubber hose animation.",
    )
    assert "Hare (An adult male hare with pure white fur and a yellow vest.)" in plan.image_prompt
    assert (
        "Tortoise (An elderly male tortoise with an olive shell and red bandana.)"
        in plan.image_prompt
    )
    assert "[hare]" not in plan.image_prompt
    assert "letter-perfect spelling" in plan.image_prompt
    assert 'reads EXACTLY "HE SLEPT OFF!"' in plan.image_prompt
    assert "Towering crimson slab letters" in plan.image_prompt
    assert plan.hook_reason.startswith("Hare naps")
    # LLM spelling variants fold onto the vocabulary keys.
    assert plan.shot_type == "two_shot_confrontation"
    # Baked mode leaves the compositing-only fields unset, so the plan cannot
    # imply a fixed colour/corner that nothing reads.
    assert plan.text_color is None
    assert plan.text_anchor is None
    assert plan.typography.startswith("Towering crimson slab")
    _validate_thumbnail(plan, "Video Title Here", characters={"Hare": "x", "Tortoise": "y"})


def test_build_thumbnail_job_uses_thumbnail_dimensions(monkeypatch):
    plan = ThumbnailPlan(
        overlay_text="HE SLEPT!",
        image_prompt='Bold "HE SLEPT!" letter-perfect text on macro earth.',
        seed=42,
    )

    monkeypatch.setattr(
        "content_machine.thumbnail_generator.load_config",
        lambda: {"thumbnail": {"width": 1280, "height": 720}},
    )
    monkeypatch.setattr(
        "content_machine.thumbnail_generator.resolve_image_backend",
        lambda: "zimage",
    )

    job = build_thumbnail_job(object(), plan)
    assert job.width == 1280
    assert job.height == 720
    assert job.filename == "thumbnail"
    assert job.prompt == plan.image_prompt


def test_placement_suggestion_rotates_between_projects():
    """LLMs default thumbnail text to the upper left; rotating the suggestion per
    project is what stops a channel of identical captions."""
    from pathlib import Path

    from content_machine.thumbnail_planner import (
        _PLACEMENT_ROTATION,
        placement_suggestion,
    )

    picks = {placement_suggestion(Path(f"projects/fable-{i:03d}")) for i in range(40)}
    assert len(picks) >= 6, f"rotation is too sticky: {picks}"
    assert picks <= set(_PLACEMENT_ROTATION)


def test_placement_suggestion_is_stable_for_one_project():
    from pathlib import Path

    from content_machine.thumbnail_planner import placement_suggestion

    a = placement_suggestion(Path("projects/current"))
    b = placement_suggestion(Path("some/other/root/projects/current"))
    assert a == b, "same project name must replan to the same placement"


def test_rotation_is_not_dominated_by_the_upper_left():
    from content_machine.thumbnail_planner import _PLACEMENT_ROTATION

    upper_left = [p for p in _PLACEMENT_ROTATION if p.startswith("upper-left")]
    assert len(upper_left) <= 1, "upper-left must not dominate the rotation"
    assert len(_PLACEMENT_ROTATION) >= 8


# --- story-title rules (docs/title-research.md) ---

def _reject(title: str, match: str) -> None:
    with pytest.raises(RuntimeError, match=match):
        _validate_title(VideoTitlePlan(title=title))


def test_title_rejects_advice_framing():
    """A fable labelled as advice pulls the wrong viewer and fights the thumbnail."""
    _reject("Why You Should Never Speak Unless You Mean It", "advice framing")
    _reject("Why You Shouldn't Give Advice You Can't Follow", "advice framing")
    _reject("Never Trust a Hungry Wolf With Your Dinner", "advice framing")


def test_title_rejects_abstract_noun_heads():
    _reject("The Cost of Stubbornness in the Mountains", "abstract noun")
    _reject("The Dangerous Price of Helping a Greedy Wolf", "abstract noun")
    _reject("The Power of Patience on a Long Road", "abstract noun")


def test_title_rejects_empty_colon_subtitles():
    _reject("The Ass and the Cliff: A Lesson in Foolish Choices", "no new information")
    _reject("The Fox and the Crow: A Tale of Two Liars", "no new information")


def test_title_rejects_asserted_emotion():
    _reject("The Shocking Truth About a Donkey on a Cliff", "asserts emotion")
    _reject("An Amazing Story of a Spider and a Web", "asserts emotion")


def test_title_rejects_naming_the_moral():
    _reject("Stubbornness Took the Ass Over the Edge", "names the moral")
    _reject("How Greed Emptied the Wolf's Belly", "names the moral")


def test_title_still_enforces_length_bounds():
    _reject("Ass", "too short")
    _reject("The Ass " + "x" * 100, "100 characters")


def test_title_accepts_a_concrete_unresolved_story_title():
    for good in (
        "The Ass Who Chose the Cliff Over His Master",
        "The Spider Who Tried to Own All the World's Common Sense",
        "A Crow Sang for His Supper and Lost It Mid-Note",
    ):
        _validate_title(VideoTitlePlan(title=good))


def test_colon_is_allowed_when_the_subtitle_carries_information():
    """The rule targets empty subtitles, not colons as punctuation."""
    _validate_title(
        VideoTitlePlan(title="The Ass and the Cliff: He Pulled Until the Rope Went Slack")
    )


def test_title_prompt_examples_use_an_unrelated_story():
    """Worked examples must not be liftable. Using the project's own fable in the
    prompt produced a title that was the example verbatim plus two words."""
    from content_machine.llm_instructions import TITLE_PLANNING_RULES

    assert "DIFFERENT story" in TITLE_PLANNING_RULES
    assert "Never reuse their wording" in TITLE_PLANNING_RULES
    # the example set includes a near-miss, so the ending-inferable rule is shown
    # being applied and not just asserted
    assert "the ending is right there in the title" in TITLE_PLANNING_RULES
