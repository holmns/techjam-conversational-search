from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from submission.scripts.demo_ui import DemoApplication
from submission.src.dialogue.nlu import INTENT_REVISION, Interpretation, NLConstraint
from submission.tests.test_agent import make_catalog


class DemoApplicationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        catalog = make_catalog()
        products = [
            {
                "parent_asin": catalog.ids[index],
                "title": catalog.titles[index],
                "categories": catalog.categories[index].split(),
                "store": catalog.stores[index],
                "price": catalog.prices[index],
                "average_rating": catalog.ratings[index],
                "rating_number": catalog.rating_counts[index],
                "features": sorted(catalog.constraint_keys[index]),
                "details": {},
            }
            for index in range(catalog.size)
        ]
        self.catalog_path = root / "catalog.jsonl"
        self.catalog_path.write_text(
            "".join(json.dumps(product) + "\n" for product in products),
            encoding="utf-8",
        )
        sample = {
            "category_bucket": "clothing",
            "difficulty_bucket": "easy",
            "ground_truth": {"parent_asin": "A1"},
            "sample_id": "demo_0001",
            "scenario_type": "buying",
            "user_profile": {
                "average_prior_rating": 4.0,
                "preference_tags": ["durability"],
                "summary": "Prior purchases emphasize durability.",
            },
        }
        self.dataset_path = root / "samples.jsonl"
        self.dataset_path.write_text(json.dumps(sample) + "\n", encoding="utf-8")
        self.app = DemoApplication(self.catalog_path, self.dataset_path, offline=True)

    def tearDown(self) -> None:
        self.app.agent.client.close()
        self.temporary.cleanup()

    def test_evaluator_session_uses_real_trace_and_enriched_products(self) -> None:
        session = self.app.create_session({"mode": "evaluator", "scenario": "buying"})

        self.assertEqual(session["turn"], 1)
        self.assertEqual(session["scenario"]["sample_id"], "demo_0001")
        self.assertEqual(session["trace"]["parsed"]["kind"], "opener")
        recommendation = session["messages"][0]["agent"]["recommendations"][0]
        self.assertIn("title", recommendation)
        self.assertIn("soft_score", recommendation)
        self.assertEqual(session["target"]["parent_asin"], "A1")

    def test_human_turn_reaches_the_same_agent_pipeline(self) -> None:
        session = self.app.create_session({"mode": "human"})
        updated = self.app.turn(
            session["session_id"],
            {"message": "I'm looking for Tops Tees. A key requirement is: 100% Cotton."},
        )

        self.assertEqual(updated["turn"], 1)
        self.assertEqual(updated["state"]["category"], "tops tees")
        self.assertEqual(updated["trace"]["route"], "buying")
        self.assertTrue(updated["messages"][0]["agent"]["recommendations"])

    def test_llm_color_revision_removes_old_evidence(self) -> None:
        session = self.app.create_session({"mode": "human"})
        self.app.turn(session["session_id"], {"message": "I need red shoes."})

        self.app.agent.llm.interpret = lambda *args: Interpretation(
            intent=INTENT_REVISION,
            constraints=[
                NLConstraint(
                    text="color: black", attribute="color", replace=True,
                ),
            ],
            source="llm",
        )
        updated = self.app.turn(
            session["session_id"], {"message": "I changed my mind about the color."},
        )

        evidence = {slot["text"] for slot in updated["trace"]["slots"]}
        self.assertEqual(updated["state"]["color"], "black")
        self.assertIn("color: black", evidence)
        self.assertNotIn("color: red", evidence)


if __name__ == "__main__":
    unittest.main()
