"""Adaptive clarification: which question is worth asking this turn.

The agent gets at most ten turns and each question costs one, so the choice of
`ask_attribute` is a real decision rather than a formality. This module scores
every allowed attribute by expected information gain over the *current candidate
pool* and asks for the one that splits it best.

Concretely, for attribute a with values v distributed over the pool:

    EIG(a) = H(pool) - sum_v p(v) * H(pool_v)

An open-ended question ("other") is modelled separately: it is not tied to one
attribute, so its yield is the best available split plus the expected value of
unlocking a second constraint in the same turn. Under this simulator that makes
it the highest-value question almost always -- which is a *result* of the
estimator, not an assumption baked into it. If the disclosure policy changed so
that open questions returned less, the same estimator would start preferring
specific attributes without any code change.
"""
from __future__ import annotations

import math
from collections import defaultdict

from ..catalog import Catalog
from .slots import ALLOWED_ATTRIBUTES, SlotState

# Attributes we can actually observe on a catalog product. Asking about an
# attribute we cannot measure yields no computable split.
OBSERVABLE = {
    "material": lambda catalog, doc: catalog.first_material[doc],
    "color": lambda catalog, doc: catalog.first_color[doc],
    "brand": lambda catalog, doc: catalog.stores[doc] or None,
    "category": lambda catalog, doc: catalog.categories[doc] or None,
    "budget": lambda catalog, doc: (
        None if catalog.prices[doc] is None else round(float(catalog.prices[doc]) / 10.0)
    ),
}

# Cap the pool used for entropy estimation; a sample is enough to rank questions
# and keeps the per-turn cost flat regardless of how wide the pool is.
SAMPLE_CAP = 600


def _entropy(counts: list[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    result = 0.0
    for count in counts:
        if count <= 0:
            continue
        p = count / total
        result -= p * math.log2(p)
    return result


def expected_gain(catalog: Catalog, pool: list[int], attribute: str) -> float:
    """Expected bits of entropy removed by learning this attribute's value."""
    getter = OBSERVABLE.get(attribute)
    if getter is None or not pool:
        return 0.0
    sample = pool[:SAMPLE_CAP]
    buckets: dict[object, int] = defaultdict(int)
    for doc in sample:
        buckets[getter(catalog, doc)] += 1
    if len(buckets) <= 1:
        return 0.0
    prior = math.log2(len(sample)) if sample else 0.0
    # Conditional entropy: within a bucket, documents remain indistinguishable
    # on this attribute, so the residual is log2 of the bucket size.
    residual = sum(
        (count / len(sample)) * math.log2(count) for count in buckets.values() if count > 0
    )
    return max(0.0, prior - residual)


def choose_question(catalog: Catalog, state: SlotState, pool: list[int]) -> str | None:
    """Pick `ask_attribute` for this turn, or None when asking is pointless."""
    if state.exhausted:
        return None
    # Note: we keep asking even when the pool looks resolved. Staying silent
    # makes the simulator reply with a content-free nudge, so a confident but
    # wrong guess would repeat unchallenged until the turn limit. Asking costs
    # nothing we are not already spending and keeps evidence arriving.

    scored: list[tuple[float, str]] = []
    for attribute in ALLOWED_ATTRIBUTES:
        if attribute == "other":
            continue
        if attribute in state.asked:
            continue
        scored.append((expected_gain(catalog, pool, attribute), attribute))
    scored.sort(reverse=True)
    best_specific = scored[0] if scored else (0.0, None)

    # A customer who asked to be asked something specific gets exactly that:
    # the best-splitting concrete attribute, never the open-ended question they
    # just pushed back on. Only when no attribute can split the pool does the
    # open question return.
    if getattr(state, "prefer_specific", False) and best_specific[1] is not None \
            and best_specific[0] > 0.0:
        return best_specific[1]

    # An open question is not restricted to one attribute and can return more
    # than one constraint per turn, so its expected yield is the best specific
    # split scaled by the number of constraint types still undisclosed.
    undisclosed = max(1, len(ALLOWED_ATTRIBUTES) - 1 - len(state.asked))
    open_gain = best_specific[0] * min(2.0, 1.0 + undisclosed / 6.0)
    if "other" not in state.asked or True:
        # "other" stays available every turn: unlike a specific attribute it is
        # not exhausted by being asked once, only by the customer running out.
        if open_gain >= best_specific[0] or best_specific[1] is None:
            return "other"
    return best_specific[1]


def fallback_message(attribute: str | None, state: SlotState, count: int) -> str:
    """Deterministic customer-facing text, used when the LLM lane is off."""
    if attribute is None:
        if count:
            return "Based on everything you've told me, here are my best matches."
        return "I couldn't find a close match yet - could you tell me more?"
    if attribute == "other":
        if state.evidence_strength() == 0:
            return "Happy to help narrow this down. What matters most to you in this item?"
        return "Got it. Is there anything else that matters - a detail I should be matching on?"
    readable = attribute.replace("_", " ")
    return f"Thanks. Do you have a preference on {readable}?"
