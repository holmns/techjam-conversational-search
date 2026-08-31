"""Natural-language understanding for turns the template parser cannot read.

The deterministic parser in `parser.py` recognises the simulator's literal
templates and nothing else. Real customers do not speak in templates: they
revise themselves ("go for blue instead"), reject options ("no leather please"),
talk *about* the conversation ("ask me but be specific"), or just chat. Feeding
any of that into the evidence ledger as if it were a product constraint is how
"ask me but be specific" ends up ranked against the catalog.

This module owns the interpretation of such turns. Two implementations share
one output type:

- `interpret_rules` -- deterministic, offline, no dependencies. Handles the
  high-frequency conversational moves (revision cues, negation, meta-requests,
  chitchat, "don't care") with lexical rules. It is both the offline fallback
  and the safety net when the LLM call fails mid-session.
- `LLMStages.interpret` (in `llm.py`) -- the primary path when a key is
  configured. Classifies the turn and extracts typed constraints in one call.

Both return an `Interpretation`; the agent treats the two identically.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .slots import COLORS, MATERIALS

# Intents an interpreted turn can carry. The names are shared with the LLM
# schema in llm.py; keep the two lists in sync.
INTENT_CONSTRAINT = "constraint"        # new product requirement(s)
INTENT_REVISION = "revision"            # replaces an earlier value for an attribute
INTENT_NEGATION = "negation"            # rules something out, states nothing new
INTENT_NO_PREFERENCE = "no_preference"  # customer has nothing to add
INTENT_META = "meta"                    # about the conversation, not the product
INTENT_CHITCHAT = "chitchat"            # greeting / thanks / filler
INTENTS = (
    INTENT_CONSTRAINT, INTENT_REVISION, INTENT_NEGATION,
    INTENT_NO_PREFERENCE, INTENT_META, INTENT_CHITCHAT,
)


@dataclass
class NLConstraint:
    text: str            # normalised constraint text, ready for SlotState.add
    attribute: str       # one of slots.ALLOWED_ATTRIBUTES, best effort
    avoid: bool = False  # True: rule matching products *out*
    replace: bool = False  # True: supersedes the earlier value of `attribute`


@dataclass
class Interpretation:
    intent: str = INTENT_CONSTRAINT
    constraints: list[NLConstraint] = field(default_factory=list)
    category: str | None = None
    wants_specific: bool = False   # customer asked for pointed questions
    done: bool = False             # "that's all" -- nothing more will arrive
    source: str = "rules"          # "rules" or "llm", for tracing

    @property
    def carries_evidence(self) -> bool:
        """Whether this turn should feed the lexical / dense query at all."""
        return self.intent in (INTENT_CONSTRAINT, INTENT_REVISION) and bool(
            self.constraints
        ) or bool(self.category)


# --------------------------------------------------------------------- lexicon
REVISION_CUES = (
    "instead", "actually", "rather", "on second thought", "scratch that",
    "changed my mind", "change it to", "change that to", "switch to",
    "make it", "make that", "go for", "go with", "let's do", "lets do",
    "forget the", "forget what i said", "never mind the", "nevermind the",
)
NEGATION_CUES = (
    "not ", "no ", "without", "don't want", "dont want", "do not want",
    "avoid", "anything but", "except", "hate", "allergic to", "can't stand",
    "cant stand", "don't like", "dont like", "nothing ",
)
META_CUES = (
    "ask me", "be specific", "be more specific", "one question at a time",
    "what do you need to know", "what else do you need", "you decide",
    "up to you", "your call", "surprise me", "you pick", "you choose",
    "help me choose", "help me decide", "narrow it down for me",
    "just show me", "show me what you", "what would you recommend",
    "any suggestions", "what are my options",
)
NO_PREFERENCE_CUES = (
    "don't care", "dont care", "do not care", "no preference", "any is fine",
    "anything is fine", "anything works", "doesn't matter", "doesnt matter",
    "whatever you", "whatever works", "either is fine", "either one",
    "not fussy", "not picky", "no strong feelings",
)
# Stronger than a scoped "don't care": the customer is saying the *whole*
# conversation has everything it is going to get. Maps to exhausted regardless
# of which attribute was asked last.
DONE_CUES = (
    "nothing else", "that's all", "thats all", "that's everything",
    "thats everything", "nothing more", "i'm done", "im done",
    "that covers it", "that's it", "thats it", "no more",
)
CHITCHAT_CUES = (
    "hello", "hi there", "hey", "thanks", "thank you", "cheers", "great",
    "awesome", "perfect", "sounds good", "cool", "ok", "okay", "good morning",
    "good afternoon", "good evening", "how are you",
)

PRICE_RE = re.compile(
    r"(?:under|below|less than|at most|max(?:imum)?(?: of)?|around|about|roughly|"
    r"budget(?: of| is| around)?|up to|no more than)\s*\$?\s*(\d+(?:\.\d+)?)",
    re.I,
)
BARE_PRICE_RE = re.compile(r"\$\s*(\d+(?:\.\d+)?)", re.I)
COLOR_RE = re.compile(r"\b(" + "|".join(COLORS) + r")\b", re.I)
MATERIAL_RE = re.compile(r"\b(" + "|".join(MATERIALS) + r")\b", re.I)

# Words that carry no retrieval signal when the residue of a sentence is used
# as a free-text phrase.
FILLER = {
    "i", "i'm", "im", "id", "i'd", "we", "you", "me", "my", "a", "an", "the",
    "want", "need", "looking", "look", "for", "some", "something", "sort",
    "kind", "of", "please", "would", "like", "love", "prefer", "maybe",
    "really", "just", "to", "get", "buy", "find", "am", "is", "are", "that",
    "this", "it", "in", "with", "and", "or", "so", "very", "quite", "pretty",
    "thanks", "thank", "hey", "hi", "hello", "yeah", "yes", "ok", "okay",
    "can", "could", "do", "does", "have", "has", "there", "be", "on", "at",
    "one", "ones", "them", "then", "well", "also", "too", "instead",
    "actually", "rather", "go", "let's", "lets", "make",
}


def _contains(text: str, cues: tuple[str, ...]) -> bool:
    return any(cue in text for cue in cues)


def _clean_residue(text: str) -> str:
    """Strip filler words; what remains is a usable free-text phrase, or not."""
    words = re.findall(r"[a-z0-9%$&'-]+", text.lower())
    kept = [word for word in words if word not in FILLER]
    return " ".join(kept)


def normalize_constraint(text: str, attribute: str) -> str:
    """Rewrite a constraint into the shape the slot ledger already understands.

    `SlotState._absorb_synthetic` lifts material / colour / price into hard
    filters, but only when they arrive in the simulator's own spelling. Real
    users say "blue" or "under $50"; normalising here lets one code path serve
    both worlds.
    """
    stripped = text.strip().rstrip(".")
    lowered = stripped.lower()
    if attribute == "color":
        match = COLOR_RE.search(lowered)
        if match:
            return f"color: {match.group(1).lower()}"
    if attribute == "material":
        match = MATERIAL_RE.search(lowered)
        if match and len(lowered) <= len(match.group(1)) + 12:
            return match.group(1).lower()
    if attribute == "budget":
        match = PRICE_RE.search(lowered) or BARE_PRICE_RE.search(lowered)
        if match:
            return f"budget around ${match.group(1)}"
    return stripped


def _extract_constraints(text: str, avoid: bool, replace: bool) -> list[NLConstraint]:
    """Pull typed constraints out of free text with the shared lexicons."""
    found: list[NLConstraint] = []
    lowered = text.lower()
    for match in COLOR_RE.finditer(lowered):
        found.append(NLConstraint(
            text=f"color: {match.group(1)}", attribute="color",
            avoid=avoid, replace=replace,
        ))
    for match in MATERIAL_RE.finditer(lowered):
        found.append(NLConstraint(
            text=match.group(1), attribute="material",
            avoid=avoid, replace=replace,
        ))
    price = PRICE_RE.search(lowered)
    if price and not avoid:
        found.append(NLConstraint(
            text=f"budget around ${price.group(1)}", attribute="budget",
            replace=replace,
        ))
    return found


def _split_negated(text: str) -> tuple[str, str]:
    """Best-effort split of a sentence into wanted and unwanted halves.

    "cotton but not white" -> ("cotton but ", "not white"). Only the clause
    introduced by a negation cue is treated as negative; everything before it
    keeps its positive reading.
    """
    lowered = text.lower()
    earliest = len(lowered)
    for cue in NEGATION_CUES:
        position = lowered.find(cue)
        if position >= 0:
            earliest = min(earliest, position)
    return text[:earliest], text[earliest:]


def interpret_rules(message: str, last_asked: str | None = None) -> Interpretation:
    """Deterministic interpretation of a free-form turn. Offline safety net.

    `last_asked` is the attribute the agent requested on the previous turn; a
    bare "no preference" answer is attributed to it.
    """
    result = Interpretation(source="rules")
    text = (message or "").strip()
    if not text:
        result.intent = INTENT_CHITCHAT
        return result
    lowered = text.lower()
    word_count = len(lowered.split())

    # Order matters: the earlier checks are the more specific speech acts.
    if _contains(lowered, DONE_CUES):
        result.intent = INTENT_NO_PREFERENCE
        result.done = True
        return result
    if _contains(lowered, NO_PREFERENCE_CUES):
        result.intent = INTENT_NO_PREFERENCE
        return result

    if _contains(lowered, META_CUES):
        # A meta-turn can still smuggle in a preference ("be specific, and I
        # want it in blue") -- extract before returning.
        result.intent = INTENT_META
        result.wants_specific = _contains(
            lowered, ("specific", "one question", "narrow")
        )
        result.constraints = _extract_constraints(lowered, avoid=False, replace=False)
        if result.constraints:
            result.intent = INTENT_CONSTRAINT
        return result

    is_revision = _contains(lowered, REVISION_CUES)
    positive_half, negative_half = _split_negated(text)
    has_negation = bool(negative_half)

    constraints: list[NLConstraint] = []
    constraints.extend(_extract_constraints(positive_half, avoid=False, replace=is_revision))
    if has_negation:
        constraints.extend(_extract_constraints(negative_half, avoid=True, replace=False))

    if constraints:
        # The typed extractions (colour / material / price) rarely exhaust the
        # sentence: "something warm for hiking, under $80" still owes the soft
        # lanes "warm hiking". Strip what was captured; keep meaningful residue
        # as a free-text phrase.
        residue_source = PRICE_RE.sub(" ", positive_half)
        residue_source = COLOR_RE.sub(" ", residue_source)
        residue_source = MATERIAL_RE.sub(" ", residue_source)
        residue = _clean_residue(residue_source)
        if residue and len(residue.split()) >= 2:
            constraints.append(NLConstraint(
                text=residue, attribute="feature", replace=is_revision,
            ))
        result.constraints = _dedupe(constraints)
        if is_revision:
            result.intent = INTENT_REVISION
        elif all(item.avoid for item in result.constraints):
            result.intent = INTENT_NEGATION
        else:
            result.intent = INTENT_CONSTRAINT
        return result

    # No typed constraint recognised. Short content-free turns are chitchat;
    # anything with substance becomes a free-text phrase for the soft lanes.
    residue = _clean_residue(positive_half if has_negation else text)
    if not residue or (word_count <= 4 and _contains(lowered, CHITCHAT_CUES)):
        result.intent = INTENT_CHITCHAT
        return result

    if has_negation:
        negative_residue = _clean_residue(negative_half)
        if negative_residue:
            result.constraints.append(NLConstraint(
                text=negative_residue, attribute="feature", avoid=True,
            ))
    result.constraints.append(NLConstraint(
        text=residue, attribute="feature", replace=is_revision,
    ))
    result.intent = INTENT_REVISION if is_revision else (
        INTENT_NEGATION if result.constraints and all(c.avoid for c in result.constraints)
        else INTENT_CONSTRAINT
    )
    return result


def _dedupe(constraints: list[NLConstraint]) -> list[NLConstraint]:
    seen: set[tuple[str, bool]] = set()
    kept: list[NLConstraint] = []
    for item in constraints:
        key = (item.text.lower(), item.avoid)
        if key in seen:
            continue
        seen.add(key)
        kept.append(item)
    return kept


def from_llm_payload(payload: dict) -> Interpretation | None:
    """Validate and coerce the LLM's structured reply into an Interpretation.

    The model's output is treated as untrusted: unknown intents fall back to
    `constraint`, unknown attributes to `feature`, and each constraint is
    re-normalised so the slot ledger's synthetic-filter absorption still fires.
    """
    if not isinstance(payload, dict):
        return None
    intent = str(payload.get("intent") or "").strip().lower()
    if intent not in INTENTS:
        intent = INTENT_CONSTRAINT
    result = Interpretation(intent=intent, source="llm")
    result.wants_specific = bool(payload.get("wants_specific_question"))
    result.done = bool(payload.get("customer_is_done"))
    category = str(payload.get("category") or "").strip().lower()
    result.category = category or None

    raw = payload.get("constraints")
    if isinstance(raw, list):
        for item in raw[:8]:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text or len(text) < 2:
                continue
            attribute = str(item.get("attribute") or "feature").strip().lower()
            if attribute not in (
                "category", "material", "color", "size", "style", "brand",
                "budget", "feature", "use_case",
            ):
                attribute = "feature"
            result.constraints.append(NLConstraint(
                text=normalize_constraint(text, attribute),
                attribute=attribute,
                avoid=bool(item.get("avoid")),
                replace=bool(item.get("replace")),
            ))
    result.constraints = _dedupe(result.constraints)

    # Consistency: an intent that claims evidence but carries none degrades to
    # meta rather than polluting the ledger with nothing.
    if intent in (INTENT_CONSTRAINT, INTENT_REVISION, INTENT_NEGATION):
        if not result.constraints and not result.category:
            result.intent = INTENT_META
    return result
