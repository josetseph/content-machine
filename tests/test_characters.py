import pytest

from content_machine.characters import (
    character_token,
    description_overlap,
    validate_character_distinction,
)
from content_machine.models import ImageJob, Scene
from content_machine.prompt_builder import (
    build_scene_prompt,
    collapse_inline_sheets_to_tokens,
    expand_character_tokens,
    find_job_by_filename,
    refresh_baked_character_sheets,
    resolve_negative_prompt,
)


def test_character_similarity_detects_overlap():
    a = "An adult man with short brown hair and a blue linen shirt."
    b = "An adult man with short brown hair and a blue cotton shirt."
    assert description_overlap(a, b) > 0.5


def test_plan_characters_retries_on_distinction_failure(monkeypatch):
    from content_machine.characters import _plan_characters_llm_with_retries

    calls: list[str | None] = []
    distinct = {
        "Duck A": {
            "name": "Duck A",
            "description": (
                "A plump round duck with a short thick neck and wide barrel body. "
                "Feathers are pure white on the chest and cobalt blue on the wings. "
                "Flat tangerine beak with a crooked tip. Round glossy black eyes. "
                "ONE bright scarlet heart marking pinned on the RIGHT cheek. "
                "Short stubby legs with orange webbing. Compact upright silhouette."
            ),
        },
        "Duck B": {
            "name": "Duck B",
            "description": (
                "A lanky tall duck with an elongated S-curve neck and narrow wedge body. "
                "Feathers are charcoal grey on the back and pale gold on the belly. "
                "Long slender mustard beak with a smooth tip. Almond emerald eyes. "
                "ONE jagged white lightning bolt marking pinned on the LEFT wing tip. "
                "Long thin legs with dark grey webbing. Angular leaning silhouette."
            ),
        },
    }
    similar = {
        "Duck 1": {
            "name": "Duck 1",
            "description": (
                "A sleek aerodynamic duck with a long elegant neck and compact body. "
                "Feathers are vibrant teal blue on the wings and soft cream white on the chest. "
                "Flat orange beak with a small notch on the upper left edge. "
                "Sharp almond-shaped glossy black eyes. "
                "A thin bright yellow stripe runs horizontally across its left wing. "
                "Webbed feet are saturated tangerine. Graceful upright posture."
            ),
        },
        "Duck 2": {
            "name": "Duck 2",
            "description": (
                "A sleek aerodynamic duck with a long elegant neck and compact body. "
                "Feathers are deep forest green on the wings and pale lemon yellow on the chest. "
                "Flat orange beak with a small notch on the upper left edge. "
                "Sharp almond-shaped glossy black eyes. "
                "A thin bright yellow stripe runs horizontally across its left wing. "
                "Webbed feet are saturated tangerine. Graceful upright posture."
            ),
        },
    }

    def fake_plan(script, style, *, client=None, feedback=None):
        calls.append(feedback)
        return similar if len(calls) == 1 else distinct

    class FakeClient:
        temperature = 0.3

    monkeypatch.setattr(
        "content_machine.characters._plan_characters_llm", fake_plan
    )
    monkeypatch.setattr(
        "content_machine.characters.LLMClient", FakeClient
    )
    out = _plan_characters_llm_with_retries("script", {"name": "custom"})
    assert set(out) == {"Duck A", "Duck B"}
    assert calls[0] is None
    assert calls[1] is not None
    assert "overly similar" in calls[1]



def test_validate_character_distinction_rejects_short_sheet():
    chars = {
        "Blob": {
            "name": "Blob",
            "description": "A grey pear-shaped rubber hose man with pie eyes.",
        },
    }
    with pytest.raises(RuntimeError, match="too short"):
        validate_character_distinction(chars)


def test_character_token_slugifies_name():
    assert character_token("Hare") == "[hare]"
    assert character_token("Farmer Mybrow") == "[farmer_mybrow]"


def test_expand_character_tokens_substitutes_canonical_name():
    chars = {
        "Hare": "An adult male hare with a red jersey and long floppy ears.",
        "Tortoise": "An elderly male tortoise with a mossy shell.",
    }
    text, used = expand_character_tokens(
        "[hare] leans over [tortoise] with a grin.", chars
    )
    assert text == "Hare leans over Tortoise with a grin."
    assert used == {"Hare", "Tortoise"}


def test_expand_character_tokens_inline_groups_description():
    chars = {
        "Hare": "An adult male hare with pure white fur.",
        "Tortoise": "An elderly male tortoise with an olive shell.",
    }
    text, used = expand_character_tokens(
        "[hare], leaning forward with a mocking grin on the left. "
        "[tortoise], looking up calmly on the right.",
        chars,
        inline=True,
        describe=chars.get,
    )
    assert "Hare (An adult male hare with pure white fur.)" in text
    assert "Tortoise (An elderly male tortoise with an olive shell.)" in text
    assert "[hare]" not in text
    assert used == {"Hare", "Tortoise"}
    # Grouped: hare clause fully before tortoise clause
    assert text.index("Hare (") < text.index("leaning forward") < text.index("Tortoise (")


def test_build_scene_prompt_expands_remaining_tokens():
    scene = Scene(
        id=0,
        start=0.0,
        end=9.0,
        narration="n",
        positive_prompt=(
            "[hare], standing with hands on hips. Sunny meadow. Medium 16:9 shot. "
            "Soft daylight. Bold cartoon cel style. Constraints: ONLY the hare."
        ),
        characters=["Hare"],
    )
    chars = {"Hare": "An adult male hare with pure white fur."}
    prompt = build_scene_prompt(scene, chars)
    assert "Hare (An adult male hare with pure white fur.)" in prompt
    assert "[hare]" not in prompt
    assert "Sunny meadow" in prompt


def test_build_scene_prompt_uses_live_yaml_without_replan():
    scene = Scene(
        id=0,
        start=0.0,
        end=9.0,
        narration="n",
        positive_prompt="[hare], standing. Meadow.",
        characters=["Hare"],
    )
    old = build_scene_prompt(scene, {"Hare": "Old white fur."})
    new = build_scene_prompt(scene, {"Hare": "New golden fur."})
    assert "Old white fur" in old
    assert "New golden fur" in new
    assert "Old white fur" not in new


def test_refresh_baked_character_sheets_updates_legacy_manifest():
    text = "Hare (old fur), running through the meadow."
    refreshed = refresh_baked_character_sheets(
        text, {"Hare": "Updated white fur."}
    )
    assert "Hare (Updated white fur.)" in refreshed
    assert "old fur" not in refreshed


def test_collapse_inline_sheets_to_tokens():
    text = "Hare (white fur), standing near Tortoise (green shell)."
    collapsed = collapse_inline_sheets_to_tokens(
        text,
        {"Hare": "white fur", "Tortoise": "green shell"},
    )
    assert "[hare]" in collapsed
    assert "[tortoise]" in collapsed
    assert "white fur" not in collapsed


def test_build_scene_prompt_requires_positive():
    scene = Scene(id=0, start=0.0, end=1.0, narration="n", positive_prompt="")
    try:
        build_scene_prompt(scene, {})
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "positive_prompt" in str(exc)


def test_resolve_negative_prompt_unused_for_turbo():
    style = {"negative_prompt": "extra fingers, watermark"}
    scene = Scene(
        id=0,
        start=0.0,
        end=1.0,
        narration="n",
        positive_prompt="x",
        negative_prompt="blurry text, franchise lookalike",
    )
    assert resolve_negative_prompt(style, scene=scene) == ""


def test_llm_instructions_use_six_part_and_grouped_subjects():
    from content_machine.llm_instructions import (
        CHARACTER_SUBJECT_GROUPING,
        CHARACTER_PLANNING_RULES,
        DEFAULT_NEGATIVE_PROMPT,
        Z_IMAGE_SIX_PART_RULES,
        Z_IMAGE_PROMPT_RULES,
    )

    assert "Character A:" in CHARACTER_SUBJECT_GROUPING
    assert "Character B:" in CHARACTER_SUBJECT_GROUPING
    assert "1. Subject:" in Z_IMAGE_SIX_PART_RULES
    assert "Composition" in Z_IMAGE_SIX_PART_RULES
    assert "CHARACTER SUBJECT GROUPING" in Z_IMAGE_PROMPT_RULES
    # Lean default — not a giant quality wall
    assert DEFAULT_NEGATIVE_PROMPT.count(",") < 15
    assert "fused bodies" in DEFAULT_NEGATIVE_PROMPT
    guide = CHARACTER_PLANNING_RULES.lower()
    assert "style" in guide and "presentation" in guide
    assert "detailed" in guide
    assert "original" in guide
    assert "glove" not in guide
    # Style-specific morphology belongs in project character_planning, not hardcoded here.
    assert "fox girl" not in guide


def test_default_negative_covers_duplicates_and_hybrids():
    from content_machine.llm_instructions import DEFAULT_NEGATIVE_PROMPT

    neg = DEFAULT_NEGATIVE_PROMPT.lower()
    assert "duplicate character" in neg
    assert "hybrid" in neg
    assert "fused bodies" in neg
    assert "extra limbs" in neg
    assert "fused bodies" in neg


def test_character_consistency_rules_forbid_double_description():
    from content_machine.llm_instructions import (
        CHARACTER_CONSISTENCY_RULES,
        CHARACTER_PLANNING_RULES,
    )

    text = CHARACTER_CONSISTENCY_RULES.lower()
    assert "exactly once" in text
    assert "definitive" in text
    planning = CHARACTER_PLANNING_RULES.lower()
    assert "coherent" in planning or "flowing" in planning
    assert "as long as needed" in planning
    assert "original" in planning
    assert "detailed" in planning
    assert "glove" not in planning
    assert "8–14" not in CHARACTER_PLANNING_RULES
    assert "8-14" not in CHARACTER_PLANNING_RULES
    assert "one trait per sentence" not in planning


def test_character_renderability_rules_prefer_lockable_traits():
    from content_machine.llm_instructions import CHARACTER_RENDERABILITY_RULES

    text = CHARACTER_RENDERABILITY_RULES.lower()
    assert "exact counts" in text or "exact-count" in text or "small exact counts" in text
    assert "base-color" in text or "base color" in text
    assert "outer ear" in text and "inner ear" in text
    assert "freckle" in text or "feathers" in text or "ear notches" in text


def test_find_job_by_filename_prefix():
    jobs = [
        ImageJob(
            scene_id=0,
            prompt="p",
            seed=1,
            filename="0m00s-0m09s_farmer_mybrow_the_edge_of_a_vast_rolling",
        ),
        ImageJob(
            scene_id=1,
            prompt="p",
            seed=2,
            filename="0m09s-0m12s_a_patch_of_rich_dark_earth",
        ),
    ]
    job = find_job_by_filename(jobs, "0m09s-0m12s_a_patch_of_rich_dark_earth")
    assert job.scene_id == 1


def test_project_seed_parsing():
    from content_machine.prompt_builder import _project_seed

    assert _project_seed({"seed": 42}) == 42
    assert _project_seed({"generation": {"seed": 7}}) == 7
    assert _project_seed({"seed": "123"}) == 123
    assert _project_seed({}) is None
    assert _project_seed({"seed": "random"}) is None
    assert _project_seed({"seed": -1}) is None


def test_scene_seed_deterministic_and_varied():
    from content_machine.prompt_builder import _scene_seed

    base = 1000
    a = _scene_seed(base, "scene_001")
    b = _scene_seed(base, "scene_002")
    assert a == _scene_seed(base, "scene_001")
    assert a != b


def test_apply_project_seed_only_fills_missing():
    from content_machine.prompt_builder import _apply_project_seed

    jobs = [
        ImageJob(scene_id=0, prompt="p", filename="scene_001"),
        ImageJob(scene_id=1, prompt="p", seed=99, filename="scene_002"),
    ]
    seeded = _apply_project_seed(jobs, {"seed": 500})
    assert seeded[0].seed is not None and seeded[0].seed >= 500
    assert seeded[1].seed == 99  # explicit seed left untouched


def test_apply_project_seed_noop_without_seed():
    from content_machine.prompt_builder import _apply_project_seed

    jobs = [ImageJob(scene_id=0, prompt="p", filename="scene_001")]
    seeded = _apply_project_seed(jobs, {})
    assert seeded[0].seed is None
