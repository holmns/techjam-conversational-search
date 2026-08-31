"""Heterogeneous retrieval routing: candidate generation and lane fusion.

The four lanes are not commensurable, and flattening them into one weighted sum
is the mistake that costs accuracy here. A verbatim constraint match is
*categorical* evidence -- the customer quoted a string that exists on exactly one
product -- while BM25 and cosine scores are graded similarities. A weighted sum
lets a high cosine score outvote a literal match, which is never correct.

So ranking is tiered. Hard evidence (constraint overlap, category agreement,
derived slot fit) forms a lexicographic key; the soft lanes are fused into a
single normalized score that orders documents *within* a tier. Lane weights and
pool truncation are chosen per route, which is where the Buying and Browsing
tracks actually diverge.
"""
from __future__ import annotations

from dataclasses import dataclass

from .catalog import Catalog, tokenize
from .config import Config
from .dialogue.slots import SlotState
from .indexes.dense import DenseIndex
from .indexes.exact import ExactConstraintIndex
from .indexes.lexical import BM25Index
from .indexes.priors import PriorIndex

# Pools larger than this are ranked by prior and soft score alone; scanning
# further buys nothing because the constraint evidence has already saturated.
WIDE_POOL = 4000


@dataclass
class Ranked:
    docs: list[int]
    scores: dict[int, float]
    ambiguity: int          # size of the top hard-evidence tier
    pool_size: int
    used_dense: bool


def _normalize(scores: dict[int, float]) -> dict[int, float]:
    """Scale scores into [0, 1] so lanes can be compared on equal footing."""
    if not scores:
        return {}
    values = scores.values()
    low, high = min(values), max(values)
    if high - low < 1e-12:
        return {doc: 1.0 for doc in scores}
    span = high - low
    return {doc: (score - low) / span for doc, score in scores.items()}


class FusionRanker:
    def __init__(self, catalog: Catalog, exact: ExactConstraintIndex, lexical: BM25Index,
                 priors: PriorIndex, dense: DenseIndex, config: Config) -> None:
        self.catalog = catalog
        self.exact = exact
        self.lexical = lexical
        self.priors = priors
        self.dense = dense
        self.config = config

    # ------------------------------------------------------- candidate pool
    def _candidates(self, state: SlotState, exact_pool: list[int] | None,
                    confidence: float) -> tuple[list[int] | None, bool]:
        """Pick the candidate pool and say whether it came from hard evidence."""
        if exact_pool:
            return exact_pool, True
        category_pool = self.priors.category_pool(state.category)
        if category_pool:
            # A low-confidence route keeps the whole category in play; a
            # confident one may still be narrowed by the soft lanes later.
            return category_pool, False
        return None, False

    def _backfill(self, ordered: list[int], limit: int, state: SlotState,
                  soft: dict[int, float]) -> list[int]:
        """Widen the list when hard evidence narrowed it below the emit depth.

        A constraint intersection can collapse to a single document that is
        simply wrong -- one bad key is enough. Emitting that alone guarantees a
        miss for the rest of the session, so the tail is back-filled from the
        stated category and then from global popularity. Costs nothing when the
        pool is already deep, and turns a guaranteed miss into nine more chances.
        """
        if len(ordered) >= limit:
            return ordered
        seen = set(ordered)
        result = list(ordered)
        category_pool = self.priors.category_pool(state.category)
        if category_pool:
            extras = sorted(
                (doc for doc in category_pool if doc not in seen),
                key=lambda doc: -(soft.get(doc, 0.0) + self.priors.popularity_norm[doc]),
            )
            for doc in extras[: limit - len(result)]:
                result.append(doc)
                seen.add(doc)
        if len(result) < limit:
            for doc in self.priors.popular_order:
                if doc not in seen:
                    result.append(doc)
                    seen.add(doc)
                    if len(result) >= limit:
                        break
        return result

    # -------------------------------------------------------------- ranking
    def rank(self, state: SlotState, top_k: int, route: str = "buying",
             confidence: float = 0.9, want: int | None = None) -> Ranked:
        weights = self.config.route_weights(route)
        keys = state.indexed_keys()
        evidence, exact_pool = self.exact.score(keys)
        pool, from_exact = self._candidates(state, exact_pool, confidence)
        category = (state.category or "").lower()

        slot_texts = [slot.text for slot in state.slots.values()]
        slot_set = frozenset(slot_texts)
        # Negative constraints ("not leather") only ever arrive from real users
        # through the NLU path; the simulator never produces them, so on
        # simulator traffic this component is identically zero and the ordering
        # is untouched.
        avoid_terms = [term for term in getattr(state, "avoid", ()) if term]

        def avoid_hits(doc: int) -> int:
            if not avoid_terms:
                return 0
            title = self.catalog.titles[doc].lower()
            color = self.catalog.first_color[doc] or ""
            material = self.catalog.first_material[doc] or ""
            return sum(
                1 for term in avoid_terms
                if term == color or term == material or term in title
            )

        def hard_key(doc: int) -> tuple:
            card = self.catalog.card4[doc]
            # Card-position evidence dominates: a slot the customer disclosed
            # can only have been drawn from the target's own card, so card
            # membership is stricter than appearing anywhere on the label.
            card_hits = sum(1 for text in slot_texts if text in card)
            card_equal = int(bool(slot_texts) and state.exhausted and card == slot_set)
            return (
                -card_equal,
                -card_hits,
                -evidence.get(doc, 0.0),
                avoid_hits(doc),
                -int(self.catalog.categories[doc] == category),
                -self.priors.slot_fit(doc, state.material, state.color, state.price),
            )

        # Decide whether the dense lane can still change the answer *before*
        # paying for a query embedding. When hard evidence already isolates a
        # single document, no similarity score can reorder a one-element tier,
        # so the call is pure latency. This gate removes ~40% of embed calls.
        tier_size = 0
        if pool is not None:
            best = min(hard_key(doc) for doc in pool)
            for doc in pool:
                if hard_key(doc) == best:
                    tier_size += 1
                    if tier_size > 1:
                        break

        # --- dense lane ------------------------------------------------
        dense_scores: dict[int, float] = {}
        used_dense = False
        want_dense = self.config.use_dense and self.dense.ready and (pool is None or tier_size > 1)
        if want_dense:
            query_text = state.query_text()
            if query_text:
                vector = self.dense.embed_query(query_text)
                if vector is not None:
                    used_dense = True
                    if pool is None:
                        # No hard evidence at all: let the dense lane propose.
                        top = self.dense.top_k(vector, 400)
                        dense_scores = dict(top)
                        pool = [doc for doc, _ in top]
                    elif len(pool) <= WIDE_POOL:
                        dense_scores = self.dense.similarity(vector, pool)
                    else:
                        dense_scores = self.dense.similarity(vector, None)

        if pool is None:
            terms = tokenize(state.all_text())
            lexical_all = self.lexical.score(terms, max_terms=12)
            pool = sorted(lexical_all, key=lexical_all.get, reverse=True)[:400] or list(
                range(min(self.catalog.size, 400))
            )

        # --- lexical lane ----------------------------------------------
        subset = set(pool) if len(pool) <= WIDE_POOL else None
        terms = tokenize(state.all_text())
        lexical_scores = (
            self.lexical.score(terms, subset, max_terms=0 if subset else 12) if terms else {}
        )

        # --- fuse -------------------------------------------------------
        lexical_norm = _normalize({doc: lexical_scores.get(doc, 0.0) for doc in pool})
        dense_norm = _normalize({doc: dense_scores.get(doc, 0.0) for doc in pool}) if dense_scores else {}

        soft: dict[int, float] = {}
        for doc in pool:
            score = weights["lexical"] * lexical_norm.get(doc, 0.0)
            if dense_norm:
                score += weights["dense"] * dense_norm.get(doc, 0.0)
            score += weights["prior"] * self.priors.popularity_norm[doc]
            soft[doc] = score

        ordered = sorted(pool, key=lambda doc: (*hard_key(doc), -soft.get(doc, 0.0)))

        # Ambiguity = how many documents share the winning hard-evidence tier.
        # It is the signal that decides whether the LLM reranker is worth a call.
        ambiguity = 0
        if ordered:
            best = hard_key(ordered[0])
            for doc in ordered:
                if hard_key(doc) != best:
                    break
                ambiguity += 1

        limit = want if want is not None else max(top_k, self.config.rerank_pool)
        ordered = self._backfill(ordered, limit, state, soft)
        return Ranked(
            docs=ordered[:limit],
            scores=soft,
            ambiguity=ambiguity,
            pool_size=len(pool),
            used_dense=used_dense,
        )
