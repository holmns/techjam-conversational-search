"""Conversation state: the slot ledger that drives retrieval.

Every disclosed constraint becomes a weighted slot. Two behaviours matter:

*Override handling.* When the customer replaces a preference, the naive move is
to decay everything said earlier. That is wrong here and measurably harmful: the
simulator draws the "old" preference from the same intent card as the new one, so
it still describes the target. Decay is therefore **attribute-scoped** -- only
slots competing with the new value for the same attribute lose weight. A slot
about material is untouched when the customer revises a colour.

*Recency.* A very mild recency bonus breaks ties toward what the customer said
most recently without discarding earlier evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..catalog import is_synthetic_constraint

ALLOWED_ATTRIBUTES = (
    "category", "material", "color", "size", "style", "brand",
    "budget", "feature", "use_case", "other",
)
MATERIALS = ("cotton", "polyester", "nylon", "leather", "wool", "spandex", "silk", "rayon", "fabric")
COLORS = ("black", "white", "blue", "red", "pink", "green", "brown", "gray", "grey",
          "purple", "yellow", "orange")


def classify(value: str) -> str:
    """Bucket a constraint into an attribute.

    Mirrors the simulator's own `classify_constraint`, which decides which
    constraints a given question can unlock.
    """
    lowered = value.lower()
    if "budget" in lowered or any(token in lowered for token in ("$", "<=", "under")):
        return "budget"
    if any(material in lowered for material in MATERIALS):
        return "material"
    if "color" in lowered or any(color in lowered for color in COLORS[:7]):
        return "color"
    if any(word in lowered for word in ("size", "sizing", "width", "wide", "narrow")):
        return "size"
    if any(word in lowered for word in ("department", "style", "fit", "sleeve", "neck")):
        return "style"
    if any(word in lowered for word in ("hiking", "running", "gym", "winter", "outdoor", "work")):
        return "use_case"
    return "feature"


@dataclass
class Slot:
    text: str
    attribute: str
    turn: int
    indexed: bool          # True when the phrase resolved to a catalog key
    weight: float = 1.0


@dataclass
class SlotState:
    """Per-session conversation state."""

    category: str | None = None
    slots: dict[str, Slot] = field(default_factory=dict)
    material: str | None = None
    color: str | None = None
    price: float | None = None
    asked: list[str] = field(default_factory=list)
    exhausted: bool = False
    deflected: bool = False
    override_seen: bool = False
    route: str = "buying"
    turns: list[str] = field(default_factory=list)
    # Only turns that carried product evidence feed the lexical / dense query.
    # Meta-requests and chitchat stay in `turns` for the record but out of
    # here, so "ask me but be specific" never becomes BM25 terms.
    content_turns: list[str] = field(default_factory=list)
    # Negative constraints from real users ("not leather"): terms a matching
    # product is demoted for. The simulator never produces these.
    avoid: list[str] = field(default_factory=list)
    # The customer asked for pointed questions; clarify honours it.
    prefer_specific: bool = False
    # Attribute asked on the previous turn, so a bare "don't care" answer can
    # be attributed to it.
    last_asked: str | None = None
    profile_terms: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ add
    def add(self, text: str, turn: int, indexed: bool, override: bool = False,
            decay: float = 0.55, attribute: str | None = None) -> None:
        """Record a constraint, decaying only slots that compete with it.

        `attribute` overrides the lexical guess when the caller (the NLU path)
        already knows what the constraint is about -- "go for blue instead"
        must decay the earlier *color*, whatever classify() thinks of "blue".
        """
        text = text.strip()
        if not text:
            return
        attribute = attribute or classify(text)
        self._absorb_synthetic(text, attribute)
        # Belt and braces: a simulator-derived phrase is a filter, never a key.
        if is_synthetic_constraint(text):
            indexed = False

        if override:
            self.override_seen = True
            for slot in self.slots.values():
                if slot.attribute == attribute and slot.text != text:
                    slot.weight *= decay

        existing = self.slots.get(text)
        if existing is not None:
            existing.weight = max(existing.weight, 1.0)
            existing.indexed = existing.indexed or indexed
            return
        # Mild recency bonus: later disclosures break ties, they do not dominate.
        self.slots[text] = Slot(text=text, attribute=attribute, turn=turn,
                                indexed=indexed, weight=1.0 + 0.02 * turn)

    def _absorb_synthetic(self, text: str, attribute: str) -> None:
        """Lift material / colour / price out of a constraint into a hard filter.

        The evaluator derives these three from the target the same way, so they
        behave as filters rather than as free text.
        """
        lowered = text.lower().strip()
        if lowered in MATERIALS:
            self.material = lowered
        elif lowered.startswith("color:"):
            value = lowered.split(":", 1)[1].strip()
            if value in COLORS:
                self.color = value
        elif lowered.startswith("budget around $"):
            try:
                self.price = float(lowered.split("$", 1)[1].strip())
            except (ValueError, IndexError):
                pass

    # -------------------------------------------------------------- queries
    def indexed_keys(self) -> dict[str, float]:
        return {slot.text: slot.weight for slot in self.slots.values() if slot.indexed}

    def add_avoid(self, term: str) -> None:
        """Record a negative constraint as a lowered match term."""
        term = term.lower().strip().rstrip(".")
        if term.startswith("color:"):
            term = term.split(":", 1)[1].strip()
        if term and term not in self.avoid:
            self.avoid.append(term)

    def all_text(self) -> str:
        return " ".join(self.content_turns)

    def constraint_text(self) -> str:
        ordered = sorted(self.slots.values(), key=lambda slot: slot.turn)
        return "; ".join(slot.text for slot in ordered)

    def evidence_strength(self) -> int:
        return sum(1 for slot in self.slots.values() if slot.indexed)

    def query_text(self) -> str:
        """Dense-lane query: category, constraints, then distilled profile terms."""
        parts = []
        if self.category:
            parts.append(self.category)
        constraints = self.constraint_text()
        if constraints:
            parts.append(constraints)
        if self.profile_terms:
            parts.append("preferences: " + ", ".join(self.profile_terms))
        return ". ".join(parts)[:600]
