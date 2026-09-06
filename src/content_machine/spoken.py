"""The script as it is actually spoken, which is not the script as written.

Two things separate them, and both exist because this is a *multi-voice*
reading rather than one narrator doing all the parts.

A dialogue tag — "he pleaded", "answered the Farmer" — tells a reader who just
spoke. A listener already knows: the voice changed. Reading the tag aloud is
redundant, and worse than redundant here, because it is a two-word fragment
sitting between two other speakers. Synthesised alone it gets its own
utterance-shaped contour and its own rushed delivery, and every attempt to cut
it out of a longer read failed on the same rock: at a mid-sentence speaker
switch there is no silence to cut at. Measured on one line, energy never drops
below -14 dB between "bird," and "answered". The boundary does not exist.

So the tags are dropped, exactly as multi-voice audiobook pipelines do it, and
what remains merges into one continuous run per speaker. Nothing is cut,
because there is nothing left to cut.

The cost is that the spoken script no longer matches script.txt. That is why
this writes script.spoken.txt and why alignment reads it: captions and lip sync
must key off what was said, not what was written.
"""

from __future__ import annotations

import re
from typing import Any

NARRATOR_SPEAKER = "Narrator"

# A narrator turn that is *only* an attribution: a speech verb, optionally a
# pronoun or name, and nothing else. "he pleaded." matches; "he pleaded, and
# the Farmer laughed." does not, because it carries a clause of its own.
_SPEECH_VERBS = (
    "said", "says", "asked", "asks", "replied", "replies", "answered",
    "answers", "pleaded", "pleads", "begged", "begs", "cried", "cries",
    "shouted", "shouts", "whispered", "whispers", "added", "adds",
    "murmured", "murmurs", "muttered", "mutters", "exclaimed", "exclaims",
    "responded", "responds", "continued", "continues",
)
# Who the tag names. Three shapes, and the case rules are load-bearing: an
# uppercase name is a name, but a bare lowercase word after the verb is not a
# speaker. Without that distinction "he said nothing" parses as an attribution
# and a line of narration disappears.
_SPEAKER = (
    r"(?:"
    r"(?:he|she|they|it|another)"           # bare pronoun
    r"|(?:the|his|her|their|its|one)\s+(?:[a-z]+|[A-Z][\w']*)"  # the other, his companion
    r"|[A-Z][\w']*"                         # the Farmer, Aesop
    r")"
)
# The verb may be capitalised when the tag stands as its own sentence, so the
# verb list alone is case-insensitive; nothing around it is.
_TAG = re.compile(
    r"^[\s,.\"“”]*"
    rf"(?:{_SPEAKER}\s+)?"
    rf"(?i:{'|'.join(_SPEECH_VERBS)})"
    rf"(?:\s+{_SPEAKER})?"
    r"(?:\s+\w+ly)?"                        # angrily, quietly
    r"[\s,.!?\"“”]*$"
)


# A run that opens with one of these continues the previous sentence, so the
# comma the tag left behind is correct and must not become a full stop.
_CONJUNCTIONS = ("but", "and", "or", "so", "yet", "for", "nor", "because")


def is_dialogue_tag(text: str, speaker: str = NARRATOR_SPEAKER) -> bool:
    """True when this turn only says who spoke, which the voice already says."""
    if speaker != NARRATOR_SPEAKER:
        return False
    cleaned = " ".join(str(text or "").split())
    if not cleaned or len(cleaned.split()) > 5:
        return False
    return bool(_TAG.match(cleaned))


def _join_across_tag(before: str, after: str) -> str:
    """Rejoin two runs that had a tag between them, repairing the punctuation.

    '"Please spare me," he pleaded. "I belong…' loses its tag and would read
    '"Please spare me, I belong…' — a comma splice. The comma existed only to
    attach the tag, so it becomes a full stop, unless the next run opens with a
    conjunction, where the comma was always correct.
    """
    before = before.rstrip()
    after = after.lstrip()
    if not before:
        return after
    if not after:
        return before

    # The two runs were one quotation before the tag split them, so the quote
    # that closed the first and the one that opened the second both go.
    opened = bool(re.match(r'["“]', before))
    closing = re.search(r'(,|\.|!|\?)?["”]$', before)
    inner_quoted = opened and closing is not None and re.match(r'["“]', after) is not None

    head = re.sub(r'^["“\']', "", after)
    first = head.split()[0].lower().strip(",.\"'“”!?") if head.split() else ""
    ends_comma = re.search(r',["”\']?$', before) is not None

    if ends_comma and first not in _CONJUNCTIONS:
        # the comma existed only to attach the tag
        before = re.sub(r',(["”\']?)$', r".\1", before)
        head = head[:1].upper() + head[1:] if head else head
    elif ends_comma:
        pass  # a conjunction follows: the comma was always right

    if inner_quoted:
        before = re.sub(r'["”]$', "", before).rstrip()
    return f"{before} {head}".strip()



def _close_after_tag(text: str) -> str:
    """Turn the comma a dropped tag left behind into the full stop it needs.

    A quotation that was going to be attributed ends on a comma because the tag
    completes the sentence: '"...on us," said his companion.' Drop the tag and
    the comma is holding open a sentence that nothing finishes.
    """
    return re.sub(r',(["\u201d\']?)$', r".\1", text.rstrip())

def build_spoken_units(
    turns: list[dict[str, Any]],
    *,
    drop_tags: bool = True,
) -> list[dict[str, str]]:
    """Turns as they will be synthesised: tags dropped, same speaker merged.

    Every unit is one speaker speaking continuously, so it can be synthesised
    whole. No unit is ever cut, which is the entire point.
    """
    units: list[dict[str, str]] = []
    after_tag = False

    for turn in turns:
        speaker = str(turn.get("speaker") or "").strip()
        text = " ".join(str(turn.get("text") or "").split())
        if not text:
            continue
        if drop_tags and is_dialogue_tag(text, speaker):
            after_tag = True
            continue
        if units and units[-1]["speaker"] == speaker:
            units[-1]["text"] = (
                _join_across_tag(units[-1]["text"], text)
                if after_tag
                else f"{units[-1]['text']} {text}".strip()
            )
        else:
            # A tag was dropped and the next line belongs to someone else, so
            # there is no merge to repair the punctuation the tag left behind.
            # '"We are lost if they find the purse on us," said his companion.'
            # becomes '..."on us,"' followed by a different voice — read with a
            # trailing, rising comma where the line should land.
            if after_tag and units:
                units[-1]["text"] = _close_after_tag(units[-1]["text"])
            units.append({"speaker": speaker, "text": text})
        after_tag = False

    if after_tag and units:
        # The script ended on an attribution.
        units[-1]["text"] = _close_after_tag(units[-1]["text"])

    for unit in units:
        unit["text"] = re.sub(r"\s+", " ", unit["text"]).strip()
    return units


def spoken_text(units: list[dict[str, str]]) -> str:
    """The whole script as spoken, for alignment and captions to key off."""
    return " ".join(u["text"] for u in units).strip()
