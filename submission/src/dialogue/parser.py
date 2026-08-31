"""Turn parsing: recover structured slots from the customer's utterance.

The simulator speaks from a small set of templates, so a deterministic parser
handles the overwhelming majority of turns at zero cost and zero latency. The
subtlety is segmentation: disclosed constraints are joined with "; " but may
contain that same sequence internally, so a single naive split silently corrupts
a constraint. `segment` instead enumerates every contiguous span and keeps the
ones the catalog actually recognises, longest first.

When the deterministic path recovers nothing -- a reworded or paraphrased turn --
the caller escalates to the LLM extractor in `extract.py`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..catalog import is_synthetic_constraint

OPENER_RE = re.compile(r"i'm looking for (.+?)(?:,\s*but i'm still exploring|\.|$)", re.I)
PAYLOAD_PREFIXES = (
    "A key requirement is:",
    "For that, what matters is:",
    "What I need is:",
)
NO_PREF_RE = re.compile(r"i don't have an additional preference for ([a-z_]+)", re.I)
DEFLECT_RE = re.compile(r"i don't have a preference for ([a-z_]+)", re.I)
OVERRIDE_RE = re.compile(r"ignore my earlier preference", re.I)
NUDGE_RE = re.compile(r"not quite right yet", re.I)

KIND_OPENER = "opener"
KIND_DISCLOSURE = "disclosure"
KIND_NO_PREFERENCE = "no_preference"
KIND_DEFLECT = "deflect"
KIND_OVERRIDE = "override"
KIND_NUDGE = "nudge"
KIND_UNKNOWN = "unknown"


@dataclass
class ParsedTurn:
    kind: str = KIND_UNKNOWN
    category: str | None = None
    phrases: list[str] = field(default_factory=list)
    attribute: str | None = None
    is_override: bool = False
    raw: str = ""
    # True only when the turn matched one of the simulator's literal templates
    # (or its payload resolved to real catalog keys). Anything else is a human
    # speaking freely and must go through the NLU path instead of being force-
    # read as evidence.
    confident: bool = False


def segment(payload: str, resolve) -> list[str]:
    """Split a constraint payload into the pieces the catalog recognises.

    Two passes, and the order matters. Multi-part spans are tested for an
    *exact* key only: a joined pair such as "100% Cotton; Machine Wash" sits
    close enough to the real key "100% cotton; Machine wash/dry" that a fuzzy
    match would invent a constraint and swallow the two true ones. Only after
    exact spans are claimed do leftover single parts get a fuzzy attempt, which
    is where genuine paraphrasing is recovered.

    Longest-first within the exact pass keeps a constraint that legitimately
    contains "; " from being cut into fragments.
    """
    payload = payload.strip().rstrip(".")
    if not payload:
        return []
    parts = payload.split("; ")
    count = len(parts)
    if count == 1:
        if is_synthetic_constraint(payload):
            return [payload.strip()]
        key = resolve(payload)
        return [key] if key else [payload.strip()] if len(payload.strip()) > 2 else []

    spans = [(start, end) for end in range(count, 0, -1) for start in range(0, end)]
    spans.sort(key=lambda span: (-(span[1] - span[0]), span[0]))

    consumed = [False] * count
    found: list[str] = []
    for start, end in spans:
        if any(consumed[start:end]):
            continue
        span_text = "; ".join(parts[start:end])
        if is_synthetic_constraint(span_text):
            continue
        key = resolve(span_text, allow_fuzzy=(end - start == 1))
        if key:
            found.append(key)
            for position in range(start, end):
                consumed[position] = True
    # Anything still unconsumed is a phrase the catalog does not know; hand the
    # raw text back so the lexical and dense lanes can still use it.
    for position, part in enumerate(parts):
        if not consumed[position] and len(part.strip()) > 2:
            found.append(part.strip())
    return found


def parse(message: str, turn: int, resolve) -> ParsedTurn:
    """Parse one customer utterance into a structured turn."""
    result = ParsedTurn(raw=message)
    if not message or not message.strip():
        return result
    lowered = message.lower()

    if turn == 1:
        match = OPENER_RE.search(message)
        if match:
            result.kind = KIND_OPENER
            result.category = match.group(1).strip().rstrip(".").lower()
            # The browsing template ends "...but I'm still exploring"; a bare
            # "I'm looking for X" from a human is handled but not template-
            # confident, so the NLU pass can still enrich it.
            if "still exploring" in lowered:
                result.confident = True

    if OVERRIDE_RE.search(message):
        result.kind = KIND_OVERRIDE
        result.is_override = True
        result.confident = True
    elif NUDGE_RE.search(message):
        result.kind = KIND_NUDGE
        result.confident = True
        return result
    elif (match := NO_PREF_RE.search(message)) is not None:
        result.kind = KIND_NO_PREFERENCE
        result.attribute = match.group(1).lower()
        result.confident = True
        return result
    elif (match := DEFLECT_RE.search(message)) is not None:
        result.kind = KIND_DEFLECT
        result.attribute = match.group(1).lower()
        result.confident = True
        return result

    payload = None
    for prefix in PAYLOAD_PREFIXES:
        position = message.find(prefix)
        if position >= 0:
            payload = message[position + len(prefix) :].strip()
            # No human writes "For that, what matters is:"; a payload prefix is
            # itself a template signature.
            result.confident = True
            break
    if payload is None and result.kind == KIND_OPENER:
        # Override openers read "I'm looking for {cat}. {old_value}" with no
        # marker prefix; everything after the first sentence is the preference.
        tail = message.split(". ", 1)
        if len(tail) == 2 and tail[1].strip():
            payload = tail[1].strip()

    if payload:
        result.phrases = segment(payload, resolve)
        if result.kind not in (KIND_OPENER, KIND_OVERRIDE):
            result.kind = KIND_DISCLOSURE
        if not result.confident:
            # An opener tail with no template marker is trusted only when it
            # resolves to genuine catalog evidence: an exact constraint key or
            # a simulator-derived synthetic filter. Free-form human phrasing
            # resolves to neither and falls through to the NLU path.
            result.confident = any(
                is_synthetic_constraint(phrase)
                or resolve(phrase, allow_fuzzy=False) is not None
                for phrase in result.phrases
            )
    return result
