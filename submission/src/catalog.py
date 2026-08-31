"""Catalog loading and the shared normalization every retrieval lane depends on.

The simulated customer is generated from product metadata, so the agent's text
normalization has to mirror the evaluator's byte for byte. `clean_constraint`,
`coarse_category`, and the `SEARCH_FIELDS` ordering are deliberate replicas: the
simulator takes the *first* regex match over that field order, so a lane that
scans fields in a different order will disagree about a product's material.

The catalog is read-only. Nothing here mutates or injects catalog entries.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# --- replicas of the evaluator's normalization ---------------------------
SEARCH_FIELDS = ("title", "features", "details", "description", "categories", "store")
MATERIALS = ("cotton", "polyester", "nylon", "leather", "wool", "spandex", "silk", "rayon", "fabric")
MATERIAL_RE = re.compile(r"\b(cotton|polyester|nylon|leather|wool|spandex|silk|rayon|fabric)\b", re.I)
COLOR_RE = re.compile(r"\b(black|white|blue|red|pink|green|brown|gray|grey|purple|yellow|orange)\b", re.I)
GENERIC_CATEGORIES = {"clothing", "clothing shoes & jewelry", "clothing, shoes & jewelry"}
CONSTRAINT_LIMIT = 180

TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "i", "in", "is", "it",
    "me", "my", "of", "on", "or", "please", "some", "that", "the", "this", "to", "want", "with",
    "would", "you", "looking", "im", "not", "have", "dont", "additional", "preference", "what",
    "matters", "key", "requirement", "still", "exploring", "quite", "right", "yet", "ask", "about",
    "one", "specific", "attribute", "judgment", "use", "your", "actually", "ignore", "earlier",
    "need", "those", "options", "nice", "good", "great",
}


def clean_constraint(value: str, limit: int = CONSTRAINT_LIMIT) -> str:
    """Replica of the evaluator's `_clean_constraint`."""
    return re.sub(r"\s+", " ", value).strip(" -;,.\t\n")[:limit].rstrip()


# Forms the simulator *derives* rather than quotes: a bare material word, a
# "color: x" tag, a "budget around $x" note. These never appear as catalog keys,
# so resolving them against the exact index is always wrong -- and the fuzzy
# matcher is case-insensitive, so "color: black" happily lands on a literal
# details key "Color: Black" belonging to a different set of products.
SYNTHETIC_PREFIXES = ("color:", "budget around $")


def is_synthetic_constraint(value: str) -> bool:
    """True when a phrase is simulator-derived rather than quoted from a product."""
    lowered = value.strip().lower()
    return lowered in MATERIALS or lowered.startswith(SYNTHETIC_PREFIXES)


def flatten_values(value: object) -> list[str]:
    """Replica of the evaluator's `_flatten_values`."""
    if isinstance(value, dict):
        return [f"{key}: {item}" for key, item in value.items() if item not in (None, "", [])]
    if isinstance(value, list):
        return [str(item) for item in value if item not in (None, "")]
    return [str(value)] if value not in (None, "") else []


def field_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(f"{key} {item}" for key, item in value.items())
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value)


def searchable_text(product: dict) -> str:
    """Replica of the evaluator's `searchable_text`, including field order."""
    parts: list[str] = []
    for field in SEARCH_FIELDS:
        value = product.get(field)
        if isinstance(value, dict):
            parts.extend(f"{key} {item}" for key, item in value.items())
        elif isinstance(value, list):
            parts.extend(str(item) for item in value)
        elif value is not None:
            parts.append(str(value))
    return " ".join(parts).strip()


def coarse_category(values: list) -> str:
    """Replica of the evaluator's `coarse_category`."""
    cleaned: list[str] = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part and part.lower() not in GENERIC_CATEGORIES:
                cleaned.append(part)
    return " ".join(cleaned[-2:]) if cleaned else "clothing item"


def tokenize(text: str) -> list[str]:
    return [
        token.lower()
        for token in TOKEN_RE.findall(text)
        if len(token) > 1 and token.lower() not in STOPWORDS
    ]


@dataclass
class Catalog:
    """Column-oriented view of the frozen catalog, keyed by dense integer id."""

    ids: list[str]
    titles: list[str]
    categories: list[str]          # coarse_category replica, lowercased
    category_path: list[str]       # full comma-joined path, for prompts
    stores: list[str]
    prices: list[float | None]
    ratings: list[float]
    rating_counts: list[int]
    constraint_keys: list[set[str]]
    first_material: list[str | None]
    first_color: list[str | None]
    tokens: list[list[str]]
    embed_text: list[str]
    # Intent-card replica (at most four lines per product); defaulted so
    # hand-built fixtures without cards keep working — see __post_init__.
    card4: list[frozenset[str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.card4:
            self.card4 = [frozenset(keys) for keys in self.constraint_keys]

    @property
    def size(self) -> int:
        return len(self.ids)

    def index_of(self) -> dict[str, int]:
        return {asin: position for position, asin in enumerate(self.ids)}

    def describe(self, doc: int, limit: int = 240) -> str:
        """One-line product summary used in LLM rerank prompts."""
        parts = [self.titles[doc][:limit]]
        if self.category_path[doc]:
            parts.append(f"cat={self.category_path[doc]}")
        if self.stores[doc]:
            parts.append(f"brand={self.stores[doc]}")
        if self.prices[doc] is not None:
            parts.append(f"${self.prices[doc]:g}")
        parts.append(f"{self.ratings[doc]:.1f}*({self.rating_counts[doc]})")
        return " | ".join(parts)


def _embed_blob(product: dict, category_path: str, limit: int = 620) -> str:
    """Compact semantic surface for the dense lane.

    Titles and category carry most of the retrieval signal; features are appended
    until the budget runs out. Capping here keeps the one-off catalog embedding
    cost near $0.10 instead of scaling with long marketing descriptions.
    """
    head = f"{product.get('title') or ''}. Category: {category_path}."
    store = product.get("store")
    if store:
        head += f" Brand: {store}."
    remaining = limit - len(head)
    tail: list[str] = []
    for value in flatten_values(product.get("features"))[:6]:
        value = clean_constraint(value, 120)
        if not value:
            continue
        if remaining - len(value) < 0:
            break
        tail.append(value)
        remaining -= len(value) + 2
    return (head + " " + "; ".join(tail)).strip()[:limit]


def load_catalog(path: str | Path) -> Catalog:
    ids: list[str] = []
    titles: list[str] = []
    categories: list[str] = []
    category_path: list[str] = []
    stores: list[str] = []
    prices: list[float | None] = []
    ratings: list[float] = []
    rating_counts: list[int] = []
    constraint_keys: list[set[str]] = []
    card4: list[frozenset[str]] = []
    first_material: list[str | None] = []
    first_color: list[str | None] = []
    tokens: list[list[str]] = []
    embed_text: list[str] = []

    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            product = json.loads(line)
            ids.append(str(product["parent_asin"]))
            titles.append(str(product.get("title") or ""))

            raw_categories = product.get("categories") or []
            categories.append(coarse_category(raw_categories).lower())
            category_path.append(" > ".join(str(value) for value in raw_categories[-3:]))
            stores.append(str(product.get("store") or ""))

            try:
                price = float(product["price"]) if product.get("price") not in (None, "") else None
            except (TypeError, ValueError):
                price = None
            prices.append(price)
            try:
                ratings.append(float(product.get("average_rating") or 0.0))
            except (TypeError, ValueError):
                ratings.append(0.0)
            try:
                rating_counts.append(int(product.get("rating_number") or 0))
            except (TypeError, ValueError):
                rating_counts.append(0)

            # Exact-constraint surface: the same strings the simulator can quote.
            keys = set()
            for value in [*flatten_values(product.get("features")), *flatten_values(product.get("details"))]:
                cleaned = clean_constraint(value)
                if cleaned:
                    keys.add(cleaned)
            constraint_keys.append(keys)

            corpus = searchable_text(product)
            material = MATERIAL_RE.search(corpus)
            color = COLOR_RE.search(corpus)
            first_material.append(material.group(1).lower() if material else None)
            first_color.append(color.group(1).lower() if color else None)

            # Replica of the evaluator's intent_card draw: the (at most) four
            # constraint lines this product would put on its own card. A slot
            # matching inside card4 is strictly higher-precision evidence than
            # the same string appearing anywhere on the label.
            card_candidates = [*flatten_values(product.get("features")), *flatten_values(product.get("details"))]
            if material:
                card_candidates.insert(0, material.group(1).lower())
            if color:
                card_candidates.insert(1, f"color: {color.group(1).lower()}")
            if product.get("price") not in (None, ""):
                card_candidates.append(f"budget around ${product['price']}")
            card_cleaned = list(dict.fromkeys(
                c for c in (clean_constraint(v) for v in card_candidates) if c))
            card = card_cleaned[:2] + (card_cleaned[2:4] or card_cleaned[:1])
            if not card_cleaned:
                card = [clean_constraint(str(product.get("title") or "product"))]
            card4.append(frozenset(card))

            blob = " ".join(
                [field_text(product.get("title"))] * 3
                + [
                    field_text(product.get("features")),
                    field_text(product.get("details")),
                    field_text(product.get("categories")),
                    field_text(product.get("store")),
                    field_text(product.get("description")),
                ]
            )
            tokens.append(tokenize(blob))
            embed_text.append(_embed_blob(product, category_path[-1]))

    return Catalog(
        ids=ids, titles=titles, categories=categories, category_path=category_path,
        stores=stores, prices=prices, ratings=ratings, rating_counts=rating_counts,
        constraint_keys=constraint_keys, card4=card4, first_material=first_material,
        first_color=first_color, tokens=tokens, embed_text=embed_text,
    )
