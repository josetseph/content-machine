from content_machine.sanitize import contains_exclusions, sanitize_visual_text


def test_strips_negation_clauses_within_sentence():
    text = "Clean polished finish, no 3d depth or realistic textures."
    assert sanitize_visual_text(text) == "Clean polished finish."


def test_drops_whole_sentence_of_only_exclusions():
    text = "Bold cartoon look. Original characters only — never franchise lookalikes."
    assert sanitize_visual_text(text) == "Bold cartoon look."


def test_removes_negation_tail_that_names_a_character():
    text = (
        "An adult male hare with a teal vest and long ears. "
        "Not Bugs Bunny, not a grey Looney Tunes rabbit."
    )
    out = sanitize_visual_text(text)
    assert out == "An adult male hare with a teal vest and long ears."


def test_leaves_positive_mentions_for_the_llm_to_avoid():
    # We no longer scrub names ourselves; a positive mention is the LLM's job to avoid.
    text = "A sly fox styled like Robin Hood with a green cap."
    assert sanitize_visual_text(text) == text


def test_preserves_hyphenated_words():
    text = "Creamy off-white fur with cel-shading and a high-collared vest."
    assert sanitize_visual_text(text) == text


def test_contains_exclusions_flags_clause_initial_negations():
    assert contains_exclusions("A cream hare. Not the grey one.")
    assert contains_exclusions("A clean finish, no gradients.")
    # mid-clause 'no' is legitimate content, not a leading exclusion clause
    assert not contains_exclusions("A finish with no gradients.")
    assert not contains_exclusions("A cream hare with a teal vest and long ears.")


def test_sanitize_empty_and_whitespace():
    assert sanitize_visual_text("") == ""
    assert sanitize_visual_text("   ") == ""
