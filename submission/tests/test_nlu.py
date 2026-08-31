"""Natural-language path tests: real humans, not the simulator.

Covers the two reported failures verbatim -- "ask me but be specific" becoming
shopping evidence, and "go for blue instead" stacking a second positive colour
-- plus the surrounding behaviours: negation, no-preference attribution,
chitchat, template turns still taking the deterministic path, and the LLM
payload validator.
"""
from __future__ import annotations

import unittest

from submission.src.dialogue import nlu
from submission.src.dialogue.nlu import (
    INTENT_CHITCHAT,
    INTENT_CONSTRAINT,
    INTENT_META,
    INTENT_NEGATION,
    INTENT_NO_PREFERENCE,
    INTENT_REVISION,
    from_llm_payload,
    interpret_rules,
)
from submission.src.dialogue.parser import parse
from submission.src.dialogue.slots import SlotState


def no_resolve(phrase, min_similarity=0.68, allow_fuzzy=True):
    return None


class TemplateConfidenceTest(unittest.TestCase):
    """Simulator templates must stay on the deterministic path."""

    def test_disclosure_template_is_confident(self) -> None:
        parsed = parse("For that, what matters is: 100% Cotton.", 3, no_resolve)
        self.assertTrue(parsed.confident)

    def test_no_preference_template_is_confident(self) -> None:
        parsed = parse("I don't have an additional preference for material.", 4, no_resolve)
        self.assertTrue(parsed.confident)

    def test_boundary_template_is_confident(self) -> None:
        parsed = parse("I don't have a preference for color; please use your judgment.", 2, no_resolve)
        self.assertTrue(parsed.confident)

    def test_override_template_is_confident(self) -> None:
        parsed = parse("Actually, ignore my earlier preference. What I need is: Slim fit.", 3, no_resolve)
        self.assertTrue(parsed.confident)

    def test_nudge_template_is_confident(self) -> None:
        parsed = parse("Those options are not quite right yet. Ask me about one specific attribute.", 5, no_resolve)
        self.assertTrue(parsed.confident)

    def test_browsing_opener_is_confident(self) -> None:
        parsed = parse("I'm looking for Tops Tees, but I'm still exploring.", 1, no_resolve)
        self.assertTrue(parsed.confident)
        self.assertEqual(parsed.category, "tops tees")

    def test_free_form_turns_are_not_confident(self) -> None:
        for message in (
            "Ask me but be specific.",
            "go for blue instead",
            "I need something warm for hiking",
            "no leather please",
            "I'm looking for a present for my wife. She likes minimalist stuff.",
        ):
            parsed = parse(message, 2, no_resolve)
            self.assertFalse(parsed.confident, message)


class MetaTurnTest(unittest.TestCase):
    """'Ask me but be specific' is an instruction, not shopping evidence."""

    def test_meta_request_carries_no_constraints(self) -> None:
        result = interpret_rules("Ask me but be specific.")
        self.assertEqual(result.intent, INTENT_META)
        self.assertEqual(result.constraints, [])
        self.assertTrue(result.wants_specific)

    def test_deferral_is_meta(self) -> None:
        result = interpret_rules("up to you, surprise me")
        self.assertEqual(result.intent, INTENT_META)
        self.assertEqual(result.constraints, [])

    def test_meta_with_smuggled_preference_keeps_it(self) -> None:
        result = interpret_rules("Be specific please, and I'd want it in blue")
        self.assertEqual(result.intent, INTENT_CONSTRAINT)
        self.assertEqual([c.text for c in result.constraints], ["color: blue"])


class RevisionTest(unittest.TestCase):
    """'go for blue instead' replaces the colour; it does not stack."""

    def test_revision_is_marked_replace(self) -> None:
        result = interpret_rules("go for blue instead")
        self.assertEqual(result.intent, INTENT_REVISION)
        self.assertEqual(len(result.constraints), 1)
        constraint = result.constraints[0]
        self.assertEqual(constraint.text, "color: blue")
        self.assertEqual(constraint.attribute, "color")
        self.assertTrue(constraint.replace)

    def test_revision_decays_competing_slot(self) -> None:
        state = SlotState()
        state.add("color: red", turn=2, indexed=False, attribute="color")
        result = interpret_rules("go for blue instead")
        for item in result.constraints:
            state.add(item.text, turn=3, indexed=False,
                      override=item.replace, attribute=item.attribute)
        red = state.slots["color: red"]
        blue = state.slots["color: blue"]
        self.assertLess(red.weight, 1.0)          # decayed
        self.assertGreaterEqual(blue.weight, 1.0)  # fresh
        self.assertEqual(state.color, "blue")      # hard filter follows the revision

    def test_revision_does_not_touch_other_attributes(self) -> None:
        state = SlotState()
        state.add("leather", turn=2, indexed=False, attribute="material")
        result = interpret_rules("actually make it green")
        for item in result.constraints:
            state.add(item.text, turn=3, indexed=False,
                      override=item.replace, attribute=item.attribute)
        self.assertEqual(state.slots["leather"].weight, 1.04)  # untouched


class NegationTest(unittest.TestCase):
    def test_pure_negation(self) -> None:
        result = interpret_rules("no leather please")
        self.assertEqual(result.intent, INTENT_NEGATION)
        self.assertTrue(all(c.avoid for c in result.constraints))
        self.assertIn("leather", [c.text for c in result.constraints])

    def test_mixed_positive_and_negative(self) -> None:
        result = interpret_rules("cotton would be great, but not white")
        texts = {(c.text, c.avoid) for c in result.constraints}
        self.assertIn(("cotton", False), texts)
        self.assertIn(("color: white", True), texts)

    def test_avoid_terms_reach_state(self) -> None:
        state = SlotState()
        state.add_avoid("color: white")
        state.add_avoid("leather")
        self.assertEqual(state.avoid, ["white", "leather"])


class NoPreferenceTest(unittest.TestCase):
    def test_dont_care_is_no_preference(self) -> None:
        for message in ("don't care", "anything is fine", "doesn't matter, you pick",
                        "no preference really"):
            self.assertEqual(interpret_rules(message).intent, INTENT_NO_PREFERENCE, message)

    def test_nothing_else_is_terminal(self) -> None:
        result = interpret_rules("nothing else, that's all")
        self.assertEqual(result.intent, INTENT_NO_PREFERENCE)
        self.assertTrue(result.done)

    def test_scoped_dont_care_is_not_terminal(self) -> None:
        self.assertFalse(interpret_rules("don't care").done)


class ChitchatTest(unittest.TestCase):
    def test_greetings_and_thanks(self) -> None:
        for message in ("hi", "thanks!", "ok cool", "hello there"):
            result = interpret_rules(message)
            self.assertEqual(result.intent, INTENT_CHITCHAT, message)
            self.assertEqual(result.constraints, [])


class FreeTextConstraintTest(unittest.TestCase):
    def test_typed_slots_and_residue_both_survive(self) -> None:
        result = interpret_rules("something warm for hiking in winter, under $80")
        texts = [c.text for c in result.constraints]
        self.assertIn("budget around $80", texts)
        self.assertTrue(any("hiking" in t for t in texts))

    def test_plain_request_becomes_feature_phrase(self) -> None:
        result = interpret_rules("I need running shoes for the gym")
        self.assertEqual(result.intent, INTENT_CONSTRAINT)
        self.assertTrue(result.constraints)


class LLMPayloadValidationTest(unittest.TestCase):
    """The model's output is untrusted input."""

    def test_valid_payload_round_trips(self) -> None:
        payload = {
            "intent": "revision",
            "category": "sneakers",
            "constraints": [
                {"text": "blue", "attribute": "color", "avoid": False, "replace": True},
            ],
            "wants_specific_question": False,
        }
        result = from_llm_payload(payload)
        self.assertEqual(result.intent, INTENT_REVISION)
        self.assertEqual(result.category, "sneakers")
        self.assertEqual(result.constraints[0].text, "color: blue")  # normalised
        self.assertTrue(result.constraints[0].replace)

    def test_unknown_intent_and_attribute_degrade_safely(self) -> None:
        payload = {
            "intent": "banana",
            "category": "",
            "constraints": [
                {"text": "waterproof", "attribute": "banana", "avoid": False, "replace": False},
            ],
            "wants_specific_question": False,
        }
        result = from_llm_payload(payload)
        self.assertEqual(result.intent, INTENT_CONSTRAINT)
        self.assertEqual(result.constraints[0].attribute, "feature")

    def test_evidence_intent_without_evidence_degrades_to_meta(self) -> None:
        payload = {"intent": "constraint", "category": "", "constraints": [],
                   "wants_specific_question": True}
        result = from_llm_payload(payload)
        self.assertEqual(result.intent, INTENT_META)
        self.assertTrue(result.wants_specific)

    def test_garbage_payload_returns_none(self) -> None:
        self.assertIsNone(from_llm_payload(None))
        self.assertIsNone(from_llm_payload("nope"))

    def test_budget_normalisation(self) -> None:
        self.assertEqual(nlu.normalize_constraint("under $50", "budget"),
                         "budget around $50")


if __name__ == "__main__":
    unittest.main()
