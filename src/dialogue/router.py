"""Intent router: split traffic into Buying and Browsing tracks.

The two tracks want different retrieval behaviour. A Buying opener arrives with
a hard constraint, so the exact lane should dominate and the candidate pool can
be truncated aggressively. A Browsing opener carries only a coarse category, so
the dense and prior lanes have to carry the turn and the pool must stay wide
enough to survive until constraints arrive.

Routing is deterministic and evidence-based: the presence of a resolvable
constraint in the opener is a far stronger signal than any phrasing cue, and it
costs nothing. The LLM is consulted only when the opener is genuinely ambiguous.
"""
from __future__ import annotations

from .parser import ParsedTurn

BUYING_CUES = ("key requirement", "i need", "must be", "looking for a specific",
               "has to be", "i want a")
BROWSING_CUES = ("still exploring", "just browsing", "not sure", "ideas",
                 "what do you have", "show me some")


def route(parsed: ParsedTurn, indexed_hits: int) -> tuple[str, float]:
    """Return (route, confidence) for the opening turn.

    Confidence feeds dynamic truncation downstream: a low-confidence route keeps
    a wider candidate pool so an early mistake stays recoverable.
    """
    text = (parsed.raw or "").lower()
    if indexed_hits > 0:
        return "buying", 0.95
    if any(cue in text for cue in BROWSING_CUES):
        return "browsing", 0.9
    if any(cue in text for cue in BUYING_CUES):
        return "buying", 0.7
    if parsed.phrases:
        return "buying", 0.6
    return "browsing", 0.55
