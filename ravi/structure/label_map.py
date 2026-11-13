"""PRE-REGISTERED label mappings for structure evaluation.

FROZEN: this mapping was fixed on 2026-10-14, before any tool output was
compared with the human labels. Do not edit it after looking at results. If a
change is ever needed, add a new, separately named mapping and report both;
:func:`fingerprint` is written into every evaluation report so a silent edit
is detectable.

Coarse 4-class scheme: ``intro / body / transition / outro`` (+ ``ignore``).

=============  ===========================  ==============================  ==========================
coarse class   human (Strauss)              allin1 (Harmonix labels)        SongFormer
=============  ===========================  ==============================  ==========================
intro          intro                        intro                           intro
body           verse, chorus, bridge        verse, chorus, bridge, solo     verse, pre-chorus, chorus, bridge
transition     transition                   break, inst                     inst
outro          outro                        outro                           outro
ignore         unlabeled                    start, end                      silence
=============  ===========================  ==============================  ==========================

``bridge`` maps to ``body`` on every side: it is a full contrasting section
in Strauss's labels and in the Harmonix/SongFormer vocabularies alike. Only the
tools' short non-thematic passages (``break``, ``inst``) map to ``transition``.
(Correction made 2026-10-14 before any tool output was scored: an earlier draft
mapped the tools' ``bridge`` to ``transition``, which would have penalised a
tool for labelling a bridge correctly.)

allin1 edge rule (applied by :func:`preprocess_segments` before mapping): a
``start`` segment shorter than :data:`EDGE_ABSORB_S` at the very beginning is
absorbed into the following segment (normally ``intro``), and an ``end``
segment shorter than :data:`EDGE_ABSORB_S` at the very end is absorbed into
the preceding one. Longer ``start``/``end`` segments stay and map to
``ignore``.

Fine scheme: keeps ``intro, verse, chorus, bridge, outro`` as themselves and
maps every other non-ignored label to ``other`` (human ``transition``; allin1
``break, inst, solo``; SongFormer ``pre-chorus, inst``). Labels that are
``ignore`` in the coarse scheme are ``ignore`` in the fine scheme too.

Unknown labels raise ``KeyError``; nothing falls through silently.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping

IGNORE = "ignore"
#: Label given to padding segments that the evaluator inserts to make a
#: segmentation span the reference range. Always ``ignore``.
PAD_LABEL = "__pad__"

COARSE_CLASSES = ("intro", "body", "transition", "outro")
FINE_CLASSES = ("intro", "verse", "chorus", "bridge", "outro", "other")
_FINE_KEEP = frozenset({"intro", "verse", "chorus", "bridge", "outro"})

#: Seconds; allin1 ``start``/``end`` edge segments shorter than this are absorbed.
EDGE_ABSORB_S = 1.0

COARSE: Mapping[str, Mapping[str, str]] = {
    "human": {
        "intro": "intro",
        "verse": "body",
        "chorus": "body",
        "bridge": "body",
        "transition": "transition",
        "outro": "outro",
        "unlabeled": IGNORE,
    },
    "allin1": {
        "start": IGNORE,
        "intro": "intro",
        "verse": "body",
        "chorus": "body",
        "solo": "body",
        "break": "transition",
        "inst": "transition",
        "bridge": "body",
        "outro": "outro",
        "end": IGNORE,
    },
    "songformer": {
        "intro": "intro",
        "verse": "body",
        "pre-chorus": "body",
        "chorus": "body",
        "bridge": "body",
        "inst": "transition",
        "outro": "outro",
        "silence": IGNORE,
    },
}


def _fine_from_coarse(table: Mapping[str, str]) -> dict[str, str]:
    return {
        lab: (IGNORE if c == IGNORE else (lab if lab in _FINE_KEEP else "other"))
        for lab, c in table.items()
    }


FINE: Mapping[str, Mapping[str, str]] = {tool: _fine_from_coarse(t) for tool, t in COARSE.items()}

#: Every raw label each source can emit.
VOCAB: Mapping[str, frozenset[str]] = {tool: frozenset(t) for tool, t in COARSE.items()}

_ALIASES = {
    "songformer": {"prechorus": "pre-chorus", "pre_chorus": "pre-chorus", "pre chorus": "pre-chorus"},
}

SCHEMES = {"coarse": COARSE, "fine": FINE}


def normalize_label(label: str, tool: str) -> str:
    lab = str(label).strip().lower()
    return _ALIASES.get(tool, {}).get(lab, lab)


def map_label(label: str, tool: str, scheme: str = "coarse") -> str:
    """Map one raw ``label`` emitted by ``tool`` under ``scheme``.

    Raises ``KeyError`` for an unknown tool, scheme or label.
    """
    if label == PAD_LABEL:
        return IGNORE
    table = SCHEMES[scheme][tool]
    lab = normalize_label(label, tool)
    if lab not in table:
        raise KeyError(f"label {label!r} not in the pre-registered {scheme} map for {tool!r}")
    return table[lab]


def map_labels(labels: Iterable[str], tool: str, scheme: str = "coarse") -> list[str]:
    return [map_label(lab, tool, scheme) for lab in labels]


def preprocess_segments(segments: list[Mapping[str, Any]], tool: str) -> list[dict[str, Any]]:
    """Apply the pre-registered tool-specific edge rule (allin1 only).

    Returns new dicts; the input is not modified.
    """
    segs = [dict(s) for s in segments]
    if tool != "allin1" or len(segs) < 2:
        return segs
    first = segs[0]
    if normalize_label(first["label"], tool) == "start" and first["end"] - first["start"] < EDGE_ABSORB_S:
        segs[1]["start"] = first["start"]
        segs = segs[1:]
    if len(segs) >= 2:
        last = segs[-1]
        if normalize_label(last["label"], tool) == "end" and last["end"] - last["start"] < EDGE_ABSORB_S:
            segs[-2]["end"] = last["end"]
            segs = segs[:-1]
    return segs


def fingerprint() -> str:
    """Short SHA-256 of the frozen mappings and constants, for reports."""
    payload = json.dumps(
        {"coarse": COARSE, "fine": FINE, "edge_absorb_s": EDGE_ABSORB_S, "aliases": _ALIASES},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]
