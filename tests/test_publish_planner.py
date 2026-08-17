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


def test_harden_thumbnail_injects_typography_lock():
    hardened = harden_thumbnail_positive(
        "1. Subject: Character A: [hare], sleeping. 2. Scene: forest. "
        "3. Composition: wide. 4. Lighting: sunset. 5. Style: cartoon. "
        "6. Constraints: two characters. Typography: somehow wrong text.",
        overlay_text="HE SLEPT!",
        style_prompt="Classic rubber hose.",
        cast_count=2,
    )
    assert 'EXACT uppercase text "HE SLEPT!"' in hardened
    assert "letter-perfect" in hardened
    assert "H-E / S-L-E-P-T-!" not in hardened
    assert "Spell each character exactly" not in hardened
    assert "ONLY these 2 characters" in hardened
    assert "central 1100x620 safe area" in hardened
    assert hardened.lower().count("typography:") == 1


def test_harden_thumbnail_uses_planned_treatment():
    """Colour/placement come from the plan, so consecutive thumbnails differ."""
    base = (
        "1. Subject: Character A: [owl], staring. 2. Scene: snowfield. "
        "3. Composition: shot. 4. Lighting: overcast. 5. Style: cartoon. "
        "6. Constraints: one character."
    )
    pale = harden_thumbnail_positive(
        base,
        overlay_text="TOO LATE",
        text_color="navy",
        text_anchor="lower_left",
        shot_type="extreme_closeup",
    )
    assert "deep navy blue" in pale
    assert "thick white outline" in pale
    assert "lower-left" in pale
    assert "face filling the frame" in pale

    dark = harden_thumbnail_positive(
        base,
        overlay_text="TOO LATE",
        text_color="yellow",
        text_anchor="upper_right",
        shot_type="wide_dramatic",
    )
    assert "bright golden yellow" in dark
    assert "upper-right" in dark
    assert dark != pale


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


def test_harden_thumbnail_falls_back_on_unknown_treatment():
    hardened = harden_thumbnail_positive(
        "1. Subject: Character A: [owl]. 6. Constraints: one character.",
        overlay_text="GONE",
        text_color="chartreuse",
        text_anchor="lower_right",
    )
    assert "bright golden yellow" in hardened
    assert "upper-left" in hardened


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
            '6. Constraints: cast. Typography: EXACT uppercase text "HE SLEPT HARD" letter-perfect.'
        ),
        seed=1,
        hook_reason="Hare naps mid-race while Tortoise keeps walking.",
        shot_type="closeup_reaction",
        emotion="slack-jawed disbelief",
        curiosity_gap="The finish line result is kept out of frame.",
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
    with pytest.raises(RuntimeError, match="text_anchor"):
        _validate_thumbnail(
            _valid_plan(text_anchor="lower_right"),
            "What Happens Beneath Your Feet",
        )
    with pytest.raises(RuntimeError, match="curiosity_gap"):
        _validate_thumbnail(
            _valid_plan(curiosity_gap="unclear"),
            "What Happens Beneath Your Feet",
        )


def test_validate_thumbnail_rejects_two_characters_in_closeup():
    plan = _valid_plan(
        shot_type="extreme_closeup",
        image_prompt=(
            '1. Subject: Character A: Hare sleeping. Character B: Tortoise walking. '
            '6. Constraints: cast. '
            'Typography: EXACT uppercase text "HE SLEPT HARD" letter-perfect.'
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
    assert "letter-perfect" in plan.image_prompt
    assert 'EXACT uppercase text "HE SLEPT OFF!"' in plan.image_prompt
    assert plan.hook_reason.startswith("Hare naps")
    # LLM spelling variants fold onto the vocabulary keys.
    assert plan.shot_type == "two_shot_confrontation"
    assert plan.text_color == "crimson"
    assert plan.text_anchor == "upper_right"
    assert "deep crimson red" in plan.image_prompt
    assert "upper-right" in plan.image_prompt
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
