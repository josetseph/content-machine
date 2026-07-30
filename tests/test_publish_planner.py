import pytest

from content_machine.description_planner import (
    _assemble_description,
    _format_chapter_time,
    _normalize_hashtags,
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
    assert hardened.lower().count("typography:") == 1


def test_validate_thumbnail_rejects_long_overlay_words():
    plan = ThumbnailPlan(
        overlay_text="HE ACTUALLY WON?!",
        image_prompt='Typography: EXACT "HE ACTUALLY WON?!" letter-perfect.',
        negative_prompt="blurry, lowres",
        seed=1,
        hook_reason="Hare finally wins after a late sprint in the race.",
    )
    with pytest.raises(RuntimeError, match="max 7"):
        _validate_thumbnail(plan, "The Mistake That Cost the Hare Everything")


def test_validate_thumbnail_overlay_word_count():
    plan = ThumbnailPlan(
        overlay_text="HE SLEPT HARD",
        image_prompt=(
            '1. Subject: Character A: Hare sleeping. 2. Scene: path. '
            '3. Composition: wide. 4. Lighting: sun. 5. Style: toon. '
            '6. Constraints: cast. Typography: EXACT uppercase text "HE SLEPT HARD" letter-perfect.'
        ),
        negative_prompt="blurry, lowres, illegible text",
        seed=1,
        hook_reason="Hare naps mid-race while Tortoise keeps walking.",
    )
    _validate_thumbnail(
        plan,
        "What Happens Beneath Your Feet",
        characters={"Hare": "white fur"},
    )


def test_validate_thumbnail_rejects_missing_hook_reason():
    plan = ThumbnailPlan(
        overlay_text="HE SLEPT!",
        image_prompt='Typography: EXACT "HE SLEPT!" letter-perfect.',
        negative_prompt="blurry, lowres",
        seed=1,
        hook_reason="",
    )
    with pytest.raises(RuntimeError, match="hook_reason"):
        _validate_thumbnail(plan, "A Totally Different Title")


def test_validate_thumbnail_rejects_title_copy():
    plan = ThumbnailPlan(
        overlay_text="Secret Soil Life",
        image_prompt='Large text "Secret Soil Life" letter-perfect over rich dark earth.',
        negative_prompt="blurry, lowres",
        seed=1,
        hook_reason="Underground creatures reveal a hidden world in the soil.",
    )
    with pytest.raises(RuntimeError, match="different wording|title fragment"):
        _validate_thumbnail(plan, "Secret Soil Life Revealed")


def test_validate_thumbnail_requires_overlay_in_prompt():
    plan = ThumbnailPlan(
        overlay_text="Hidden World Below",
        image_prompt="A dramatic close-up of soil with worms. letter-perfect.",
        negative_prompt="blurry, lowres",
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
            "characters": ["Hare", "Tortoise"],
            "image_prompt": (
                "1. Subject: Character A: [hare], sleeping on the grass. "
                "Character B: [tortoise], crossing the finish line. "
                "2. Scene: racecourse at sunset. 3. Composition: wide 16:9. "
                "4. Lighting: golden hour. 5. Style: placeholder. "
                "6. Constraints: two characters. Typography: ignore me."
            ),
            "negative_prompt": "blurry, lowres",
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
    assert "misspelled text" in plan.negative_prompt
    assert plan.hook_reason.startswith("Hare naps")
    _validate_thumbnail(plan, "Video Title Here", characters={"Hare": "x", "Tortoise": "y"})


def test_build_thumbnail_job_uses_thumbnail_dimensions(monkeypatch):
    plan = ThumbnailPlan(
        overlay_text="HE SLEPT!",
        image_prompt='Bold "HE SLEPT!" letter-perfect text on macro earth.',
        negative_prompt="blurry, lowres",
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
    assert job.negative_prompt == plan.negative_prompt
