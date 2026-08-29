"""BM25 lane: the paraphrase-tolerant lexical fallback.

Runs over a title-weighted blob of every catalog text field. This lane carries
the session whenever the exact lane finds nothing -- a vague browsing opener, or
a constraint the customer reworded.
"""
from __future__ import annotations

import math
from collections import defaultdict

from ..catalog import Catalog


class BM25Index:
    def __init__(self, catalog: Catalog, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.size = catalog.size
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: list[int] = []
        for doc, tokens in enumerate(catalog.tokens):
            frequencies: dict[str, int] = defaultdict(int)
            for token in tokens:
                frequencies[token] += 1
            for token, count in frequencies.items():
                self.postings[token].append((doc, count))
            self.doc_len.append(sum(frequencies.values()) or 1)
        self.avg_len = sum(self.doc_len) / max(1, self.size)
        self.idf = {
            token: math.log(1 + (self.size - len(posting) + 0.5) / (len(posting) + 0.5))
            for token, posting in self.postings.items()
        }

    def score(self, terms: list[str], subset: set[int] | None = None,
              max_df_ratio: float = 0.25, max_terms: int = 0) -> dict[int, float]:
        """BM25 over the query terms, optionally restricted to a candidate subset.

        Terms appearing in more than `max_df_ratio` of the catalog are dropped:
        they cost a full posting-list scan and carry almost no signal.

        `max_terms` bounds the work when there is no candidate subset to scan
        within. An unfiltered query walks a full posting list per term, so a long
        conversation would grow the cost of every later turn without improving
        the ranking; keeping the most selective terms preserves the signal.
        """
        scores: dict[int, float] = defaultdict(float)
        candidates = set(terms)
        if max_terms and len(candidates) > max_terms:
            candidates = set(sorted(candidates, key=lambda t: -self.idf.get(t, 0.0))[:max_terms])
        for term in candidates:
            posting = self.postings.get(term)
            if not posting or len(posting) > self.size * max_df_ratio:
                continue
            idf = self.idf[term]
            for doc, frequency in posting:
                if subset is not None and doc not in subset:
                    continue
                length = self.doc_len[doc]
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                scores[doc] += idf * (frequency * (self.k1 + 1)) / denominator
        return dict(scores)
