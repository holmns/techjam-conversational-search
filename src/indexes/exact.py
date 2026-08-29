"""Exact-constraint lane: the highest-precision signal in the pipeline.

The simulated customer quotes product metadata verbatim, so a disclosed
constraint is not a fuzzy hint but a literal key. Indexing the cleaned
constraint strings yields ~226k keys of which ~90% identify a single product,
which is why this lane dominates the fusion weights.

It is also the lane most exposed to paraphrasing. When an exact lookup misses,
`resolve` falls back to character n-gram similarity so a reworded constraint
still lands on the right key.
"""
from __future__ import annotations

from collections import defaultdict

from ..catalog import Catalog, clean_constraint


def _trigrams(text: str) -> set[str]:
    text = f"  {text.lower()} "
    return {text[i : i + 3] for i in range(len(text) - 2)}


class ExactConstraintIndex:
    def __init__(self, catalog: Catalog) -> None:
        self.postings: dict[str, list[int]] = defaultdict(list)
        for doc, keys in enumerate(catalog.constraint_keys):
            for key in keys:
                self.postings[key].append(doc)
        self.key_count = len(self.postings)
        # Inverted trigram map over keys, for the fuzzy fallback.
        self._gram_map: dict[str, list[str]] = defaultdict(list)
        for key in self.postings:
            if len(key) >= 8:
                for gram in _trigrams(key[:60]):
                    self._gram_map[gram].append(key)

    def __contains__(self, key: str) -> bool:
        return key in self.postings

    def get(self, key: str) -> list[int]:
        return self.postings.get(key, [])

    def resolve(self, phrase: str, min_similarity: float = 0.68,
                allow_fuzzy: bool = True) -> str | None:
        """Map a phrase to an indexed key, exactly if possible, else fuzzily.

        The fuzzy branch only runs for phrases long enough to be discriminative;
        short generic strings would match thousands of keys at low confidence.

        `allow_fuzzy=False` is essential when testing multi-constraint spans.
        A concatenation like "100% Cotton; Machine Wash" is *near* the real key
        "100% cotton; Machine wash/dry", so a fuzzy hit there would both invent a
        constraint the customer never stated and swallow the two true ones.
        """
        cleaned = clean_constraint(phrase)
        if not cleaned:
            return None
        if cleaned in self.postings:
            return cleaned
        if not allow_fuzzy or len(cleaned) < 12:
            return None
        query_grams = _trigrams(cleaned[:60])
        if not query_grams:
            return None
        counts: dict[str, int] = defaultdict(int)
        for gram in query_grams:
            for key in self._gram_map.get(gram, ()):
                counts[key] += 1
        best_key, best_score = None, 0.0
        for key, overlap in counts.items():
            if overlap < 4:
                continue
            key_grams = _trigrams(key[:60])
            score = overlap / max(1, len(query_grams | key_grams))
            if score > best_score:
                best_key, best_score = key, score
        return best_key if best_score >= min_similarity else None

    def score(self, keys: dict[str, float]) -> tuple[dict[int, float], list[int] | None]:
        """Accumulate weighted constraint evidence and propose a candidate pool.

        Returns per-document evidence and the tightest non-empty pool: documents
        matching every constraint if one exists, otherwise the maximum-overlap
        set. That ordered back-off is what keeps boilerplate products reachable.
        """
        if not keys:
            return {}, None
        evidence: dict[int, float] = defaultdict(float)
        hits: dict[int, int] = defaultdict(int)
        for key, weight in keys.items():
            for doc in self.postings.get(key, ()):
                evidence[doc] += weight
                hits[doc] += 1
        if not hits:
            return {}, None
        best = max(hits.values())
        pool = [doc for doc, count in hits.items() if count == best]
        return dict(evidence), pool
