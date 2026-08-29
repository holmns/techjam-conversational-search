from __future__ import annotations

import unittest

from submission.src.catalog import Catalog, clean_constraint, coarse_category, tokenize
from submission.src.dialogue.clarify import choose_question, expected_gain
from submission.src.dialogue.parser import KIND_DEFLECT, KIND_NO_PREFERENCE, KIND_OVERRIDE, parse, segment
from submission.src.dialogue.memory import distil, rating_bias
from submission.src.dialogue.router import route
from submission.src.dialogue.slots import SlotState, classify
from submission.src.indexes.exact import ExactConstraintIndex
from submission.src.indexes.lexical import BM25Index
from submission.src.indexes.priors import PriorIndex


def make_catalog() -> Catalog:
    """Tiny hand-built catalog so index behaviour is checkable by hand."""
    return Catalog(
        ids=["A1", "A2", "A3", "A4"],
        titles=["Leather Belt", "Cotton Tee", "Cotton Tee Slim", "Steel Watch"],
        categories=["accessories belts", "tops tees", "tops tees", "watches wrist watches"],
        category_path=["Accessories > Belts", "Tops > Tees", "Tops > Tees", "Watches > Wrist"],
        stores=["Hide", "Basics", "Basics", "Casio"],
        prices=[29.99, 9.99, None, 45.0],
        ratings=[4.5, 4.1, 4.0, 4.6],
        rating_counts=[10, 5000, 20, 900],
        constraint_keys=[
            {"100% Leather", "Buckle closure"},
            {"100% Cotton", "Machine Wash"},
            {"100% Cotton", "Slim fit"},
            {"Water Resistant", "Stainless Steel Band"},
        ],
        first_material=["leather", "cotton", "cotton", None],
        first_color=[None, "black", "blue", None],
        tokens=[tokenize(t) for t in
                ["leather belt buckle", "cotton tee machine wash", "cotton tee slim",
                 "steel watch water resistant"]],
        embed_text=["leather belt", "cotton tee", "cotton tee slim", "steel watch"],
    )


class NormalizationTest(unittest.TestCase):
    def test_clean_constraint_matches_evaluator_rules(self) -> None:
        self.assertEqual(clean_constraint("  100%   Leather ;"), "100% Leather")
        self.assertEqual(clean_constraint("-Imported-"), "Imported")
        self.assertEqual(len(clean_constraint("x" * 400)), 180)

    def test_coarse_category_drops_generic_prefix(self) -> None:
        values = ["Clothing, Shoes & Jewelry", "Men", "Accessories", "Belts"]
        self.assertEqual(coarse_category(values), "Accessories Belts")


class ExactIndexTest(unittest.TestCase):
    def setUp(self) -> None:
        self.index = ExactConstraintIndex(make_catalog())

    def test_exact_key_resolves_to_itself(self) -> None:
        self.assertEqual(self.index.resolve("100% Leather"), "100% Leather")

    def test_short_phrases_do_not_fuzzy_match(self) -> None:
        # Too short to be discriminative; a false fuzzy hit would poison ranking.
        self.assertIsNone(self.index.resolve("zzz"))

    def test_shared_key_returns_full_posting_and_tightest_pool(self) -> None:
        evidence, pool = self.index.score({"100% Cotton": 1.0})
        self.assertEqual(sorted(pool), [1, 2])
        # Adding a discriminating constraint narrows the pool to one document.
        _, pool = self.index.score({"100% Cotton": 1.0, "Slim fit": 1.0})
        self.assertEqual(pool, [2])

    def test_unknown_key_yields_no_pool(self) -> None:
        evidence, pool = self.index.score({"nonexistent constraint": 1.0})
        self.assertEqual(evidence, {})
        self.assertIsNone(pool)


class SegmentationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.index = ExactConstraintIndex(make_catalog())

    def test_splits_two_constraints(self) -> None:
        found = segment("100% Cotton; Machine Wash", self.index.resolve)
        self.assertEqual(sorted(found), ["100% Cotton", "Machine Wash"])

    def test_keeps_unknown_fragment_as_raw_text(self) -> None:
        found = segment("100% Cotton; something unheard of", self.index.resolve)
        self.assertIn("100% Cotton", found)
        self.assertIn("something unheard of", found)


class ParserTest(unittest.TestCase):
    def setUp(self) -> None:
        self.resolve = ExactConstraintIndex(make_catalog()).resolve

    def test_buying_opener_yields_category_and_constraint(self) -> None:
        parsed = parse("I'm looking for Accessories Belts. A key requirement is: 100% Leather.",
                       1, self.resolve)
        self.assertEqual(parsed.category, "accessories belts")
        self.assertEqual(parsed.phrases, ["100% Leather"])

    def test_vague_opener_has_category_but_no_constraint(self) -> None:
        parsed = parse("I'm looking for Tops Tees, but I'm still exploring.", 1, self.resolve)
        self.assertEqual(parsed.category, "tops tees")
        self.assertEqual(parsed.phrases, [])

    def test_no_preference_and_deflection_are_distinguished(self) -> None:
        # "additional" means the customer is out of constraints; the bare form is
        # a boundary deflection and must not end probing.
        self.assertEqual(parse("I don't have an additional preference for other.", 3,
                               self.resolve).kind, KIND_NO_PREFERENCE)
        self.assertEqual(parse("I don't have a preference for size; please use your judgment.",
                               2, self.resolve).kind, KIND_DEFLECT)

    def test_override_is_flagged_and_carries_new_value(self) -> None:
        parsed = parse("Actually, ignore my earlier preference. What I need is: 100% Leather.",
                       3, self.resolve)
        self.assertEqual(parsed.kind, KIND_OVERRIDE)
        self.assertTrue(parsed.is_override)
        self.assertEqual(parsed.phrases, ["100% Leather"])


class SlotStateTest(unittest.TestCase):
    def test_synthetic_slots_are_lifted_out(self) -> None:
        state = SlotState()
        state.add("cotton", 1, indexed=False)
        state.add("color: black", 1, indexed=False)
        state.add("budget around $19.99", 1, indexed=False)
        self.assertEqual(state.material, "cotton")
        self.assertEqual(state.color, "black")
        self.assertEqual(state.price, 19.99)

    def test_override_decays_only_the_competing_attribute(self) -> None:
        state = SlotState()
        state.add("100% Cotton", 1, indexed=True)      # material
        state.add("Buckle closure", 1, indexed=True)   # feature
        state.add("100% Leather", 3, indexed=True, override=True, decay=0.5)
        self.assertLess(state.slots["100% Cotton"].weight, 1.0)
        # An unrelated attribute keeps its full weight - the replaced preference
        # still describes the target, so blanket decay would discard evidence.
        self.assertGreaterEqual(state.slots["Buckle closure"].weight, 1.0)

    def test_classify_matches_simulator_buckets(self) -> None:
        self.assertEqual(classify("100% Cotton"), "material")
        self.assertEqual(classify("budget around $12"), "budget")
        self.assertEqual(classify("Imported"), "feature")


class ClarifyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = make_catalog()

    def test_gain_is_zero_when_attribute_does_not_split(self) -> None:
        # Both cotton tees share a material, so asking cannot separate them.
        self.assertEqual(expected_gain(self.catalog, [1, 2], "material"), 0.0)

    def test_gain_is_positive_when_attribute_splits(self) -> None:
        self.assertGreater(expected_gain(self.catalog, [0, 1], "material"), 0.0)

    def test_exhausted_state_stops_asking(self) -> None:
        state = SlotState()
        state.exhausted = True
        self.assertIsNone(choose_question(self.catalog, state, [0, 1, 2]))

    def test_keeps_asking_while_evidence_may_still_arrive(self) -> None:
        # Staying silent draws a content-free nudge from the simulator, so a
        # confident-but-wrong guess would repeat until the turn limit.
        state = SlotState()
        self.assertIsNotNone(choose_question(self.catalog, state, [0]))


class RouterTest(unittest.TestCase):
    def test_resolved_constraint_routes_to_buying(self) -> None:
        parsed = parse("I'm looking for Belts. A key requirement is: 100% Leather.", 1,
                       ExactConstraintIndex(make_catalog()).resolve)
        track, confidence = route(parsed, indexed_hits=1)
        self.assertEqual(track, "buying")
        self.assertGreater(confidence, 0.9)

    def test_vague_opener_routes_to_browsing(self) -> None:
        parsed = parse("I'm looking for Tees, but I'm still exploring.", 1, lambda p, **kw: None)
        self.assertEqual(route(parsed, indexed_hits=0)[0], "browsing")


class MemoryTest(unittest.TestCase):
    def test_posture_tags_are_dropped(self) -> None:
        self.assertEqual(distil({"preference_tags": ["fit", "value", "comfort"]}),
                         ["fit", "comfort"])

    def test_rating_bias_is_bounded(self) -> None:
        self.assertEqual(rating_bias({"average_prior_rating": 5.0}), 1.0)
        self.assertEqual(rating_bias({"average_prior_rating": 1.0}), 0.0)
        self.assertEqual(rating_bias(None), 0.0)


class PriorTest(unittest.TestCase):
    def test_popularity_ordering_follows_rating_count(self) -> None:
        priors = PriorIndex(make_catalog())
        self.assertGreater(priors.popularity_norm[1], priors.popularity_norm[0])

    def test_slot_fit_counts_satisfied_filters(self) -> None:
        priors = PriorIndex(make_catalog())
        self.assertEqual(priors.slot_fit(1, "cotton", "black", 9.99), 3)
        self.assertEqual(priors.slot_fit(1, "leather", None, None), 0)


class LexicalTest(unittest.TestCase):
    def test_bm25_ranks_matching_document_first(self) -> None:
        index = BM25Index(make_catalog())
        scores = index.score(tokenize("water resistant steel watch"))
        self.assertEqual(max(scores, key=scores.get), 3)


if __name__ == "__main__":
    unittest.main()
