"""Caption-derived vocal metadata; this does not analyze or transcribe audio.

An explicit vocal description means the transcript is unknown (empty lyrics),
not instrumental. Captions without such a description retain the existing
instrumental setting. This conservative heuristic cannot resolve every scope
of negation, metaphor, or incomplete caption; it makes no audio-content claim.
"""
from __future__ import annotations

import re


_TERM = r"(?:vocal(?:s|ists?)?|singing|sung|sings?|singers?|rap(?:s|ping|ped|pers?)?|chant(?:s|ing|ed)?|lyrics?|voices?)"
_VOCAL = re.compile(rf"\b{_TERM}\b", re.IGNORECASE)
_MODIFIER = r"(?:any|audible|human|male|female|lead|backing|background|clear|actual|spoken|discernible|recognizable)"
_NEGATED_ITEM = rf"(?:{_MODIFIER}\s+){{0,4}}{_TERM}\b"
_NEGATED = re.compile(
    rf"\b(?:no|without|neither|nor|lacks?|lacking|not(?:\s+an?)?|absence\s+of)\s+"
    rf"{_NEGATED_ITEM}(?:\s*(?:,\s*(?:(?:and|or|nor)\s+)?|(?:and|or|nor)\s+){_NEGATED_ITEM})*",
    re.IGNORECASE,
)
_ABSENT_SUFFIX = re.compile(
    rf"\b{_TERM}\b(?:[-\s]+free\b|\s+(?:(?:is|are)\s+)?(?:absent|omitted|removed)\b)",
    re.IGNORECASE,
)
_NON_VOCAL = re.compile(r"\bnon[-\s]?vocals?\b|\bsinging\s+bowls?\b", re.IGNORECASE)


def lyrics_for_caption(caption: str) -> str:
    """Return unknown lyrics for affirmative vocal references, else instrumental.

    Never extract quoted snippets or invent a transcript. Common local negatives
    (including ``no vocals or singing`` and ``without a human voice``) do not
    imply vocal presence; a later affirmative clause still does. A lack of an
    explicit vocal reference preserves the pre-existing instrumental default.
    """
    if not isinstance(caption, str):
        raise TypeError("Vocal conditioning requires a caption string")
    text = _NON_VOCAL.sub(" ", caption)
    # Articles are allowed in negative descriptions without broadening the
    # negation scope across unrelated words or an affirmative later clause.
    text = re.sub(r"\b(without|no)\s+an?\s+", r"\1 ", text, flags=re.IGNORECASE)
    text = _NEGATED.sub(" ", text)
    text = _ABSENT_SUFFIX.sub(" ", text)
    return "" if _VOCAL.search(text) else "[Instrumental]"
