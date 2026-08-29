"""Runtime-adaptive memory: distil the anonymized profile into query context.

The profile is deliberately weak -- aggregate tags, a rating style, a purchase
frequency band -- and it is never target-specific. Treating it as a hard filter
would be actively harmful. It is used two ways instead:

1. as soft query context for the dense lane, and
2. as a tie-break prior when constraint evidence cannot separate candidates.

The distillation is bounded: only tags that appear in the catalog vocabulary
survive, which keeps a noisy profile from polluting the query.
"""
from __future__ import annotations

# Profile tags that describe shopping posture rather than product attributes.
# These add nothing to retrieval and are dropped.
NON_PRODUCT_TAGS = {
    "value", "price", "quality", "usually positive", "positive", "negative",
    "prior", "purchases", "ratings",
}


def distil(user_profile: dict | None, vocabulary: set[str] | None = None,
           limit: int = 6) -> list[str]:
    """Reduce a user profile to a short list of product-relevant terms."""
    if not isinstance(user_profile, dict):
        return []
    terms: list[str] = []
    for tag in user_profile.get("preference_tags") or []:
        tag = str(tag).strip().lower()
        if not tag or tag in NON_PRODUCT_TAGS:
            continue
        if vocabulary is not None and tag not in vocabulary:
            continue
        if tag not in terms:
            terms.append(tag)
    return terms[:limit]


def rating_bias(user_profile: dict | None) -> float:
    """How much this customer's history skews toward highly rated products.

    Returns a small multiplier in [0, 1] used to scale the average-rating prior.
    A customer who rates generously tells us little, so the bias stays modest.
    """
    if not isinstance(user_profile, dict):
        return 0.0
    try:
        average = float(user_profile.get("average_prior_rating") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if average <= 0:
        return 0.0
    return max(0.0, min(1.0, (average - 3.0) / 2.0))
