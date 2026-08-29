"""Paraphrase stress test: does the pipeline survive a customer who rewords?

The public simulator quotes product metadata verbatim, which lets an exact-match
index carry almost the whole task. The specification explicitly reserves the
right to add natural-language paraphrasing, and real shoppers never quote a spec
sheet at all. So verbatim matching is the single most fragile assumption in the
system, and this harness measures exactly how fragile.

It reuses the evaluator's own simulator and scoring, and rewrites only the text
handed to the agent. Ground truth, disclosure policy, and metrics are untouched.

    python3 -m submission.scripts.stress_paraphrase --levels 0,1,2

Levels
    0  verbatim (matches the official evaluator)
    1  template rewording - the scaffolding changes, constraints survive
    2  constraint rewording - exact keys genuinely break
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

from evaluator.local_evaluator import (
    MAX_TURNS,
    TOP_K,
    behavior_for,
    catalog_index,
    coarse_category,
    customer_reply,
    initial_message,
    intent_card,
    load_jsonl,
    normalize_recommendations,
)
from submission.src.agent import Agent
from submission.src.config import Config

# --- level 1: reword the template scaffolding ---------------------------
TEMPLATE_REWRITES = [
    ("A key requirement is:", ["I really need", "One thing I need is", "It has to have"]),
    ("For that, what matters is:", ["What matters to me is", "I'd say", "Mainly"]),
    ("What I need is:", ["I actually need", "The thing is I want"]),
    ("I'm looking for", ["I'm after", "I'm shopping for", "I need"]),
    ("but I'm still exploring", ["but I'm just browsing", "though I'm not sure yet"]),
    ("I don't have an additional preference for",
     ["I don't really mind about", "no strong feelings on"]),
    ("Actually, ignore my earlier preference.",
     ["Actually, forget what I said before.", "Scratch that."]),
]

# --- level 2: reword the constraints themselves -------------------------
CONSTRAINT_REWRITES = [
    (re.compile(r"\b100%\s+", re.I), ["all ", "100 percent ", "pure "]),
    (re.compile(r"\b(\d+)%\s+", re.I), [r"\1 percent "]),
    (re.compile(r"\bMachine Wash\b", re.I), ["machine washable", "safe to machine wash"]),
    (re.compile(r"\bHand Wash Only\b", re.I), ["hand wash only please", "needs hand washing"]),
    (re.compile(r"\bImported\b", re.I), ["imported", "it's imported"]),
    (re.compile(r"\bPull On closure\b", re.I), ["pull-on style", "pulls on"]),
    (re.compile(r"\bZipper closure\b", re.I), ["with a zip", "zip fastening"]),
    (re.compile(r"\bButton closure\b", re.I), ["buttons up", "with buttons"]),
    (re.compile(r"\bBuckle closure\b", re.I), ["buckle fastening", "with a buckle"]),
    (re.compile(r"\bWater Resistant\b", re.I), ["water-resistant", "resists water"]),
    (re.compile(r"\bStainless Steel\b", re.I), ["stainless-steel", "steel"]),
    (re.compile(r"\bcolor:\s*", re.I), ["in ", "colour "]),
    (re.compile(r"\bbudget around \$", re.I), ["around $", "about $"]),
]
FILLERS = ["", "", "honestly, ", "I guess ", "ideally ", "if possible, "]


def paraphrase(message: str, level: int, rng: random.Random) -> str:
    if level <= 0 or not message:
        return message
    text = message
    for needle, options in TEMPLATE_REWRITES:
        if needle in text:
            text = text.replace(needle, rng.choice(options))
    if level >= 2:
        for pattern, options in CONSTRAINT_REWRITES:
            if pattern.search(text):
                text = pattern.sub(rng.choice(options), text)
        if rng.random() < 0.5:
            text = rng.choice(FILLERS) + text[0].lower() + text[1:] if text else text
        text = text.replace(" ; ", ", ").replace("; ", ", and ")
    return text


def run_level(agent: Agent, samples: list, categories: dict, products: dict,
              catalog_ids: set, level: int) -> dict:
    """Replays the evaluator's session protocol with paraphrased agent input."""
    sessions = []
    for sample in samples:
        target = str(sample["ground_truth"]["parent_asin"])
        card = intent_card(products[target])
        seed = f"{sample.get('sample_id', '')}\0{sample.get('scenario_type', '')}"
        behavior = behavior_for(str(sample["scenario_type"]), card, random.Random(seed))
        effective = {**sample, "intent_card": card, "behavior": behavior}
        rng = random.Random(f"paraphrase\0{seed}")

        agent.reset(sample["sample_id"], sample["user_profile"])
        disclosed: set[str] = set()
        boundary_used = False
        override_applied = sample["scenario_type"] != "intent_override"
        message = initial_message(effective, coarse_category(categories.get(target, [])), disclosed)

        hit_turn = None
        best_rank = None
        for turn in range(1, MAX_TURNS + 1):
            try:
                response = agent.respond(
                    sample["sample_id"], paraphrase(message, level, rng), turn, TOP_K
                )
            except Exception:
                response = {"message": "", "ask_attribute": None, "recommendations": []}
            ranked = normalize_recommendations(response.get("recommendations"), catalog_ids)
            if override_applied and target in ranked:
                best_rank = ranked.index(target) + 1
                hit_turn = turn
                break
            if turn == MAX_TURNS:
                break
            override = effective.get("behavior", {}).get("override") or {}
            if not override_applied and turn + 1 == int(override.get("turn", 3)):
                override_applied = True
                if str(override.get("new_value", "")):
                    disclosed.add(str(override["new_value"]))
                message = str(override.get("message", "Actually, please ignore that."))
            else:
                message, boundary_used = customer_reply(
                    effective, response.get("ask_attribute"), disclosed, boundary_used
                )
        sessions.append({
            "hit": hit_turn is not None,
            "first_hit_turn": hit_turn,
            "reciprocal_rank": 0.0 if best_rank is None else 1.0 / best_rank,
        })

    hit_rate = sum(int(s["hit"]) for s in sessions) / len(sessions)
    mrr = statistics.fmean(s["reciprocal_rank"] for s in sessions)
    mttc = statistics.fmean(
        s["first_hit_turn"] if s["first_hit_turn"] is not None else MAX_TURNS + 1 for s in sessions
    )
    efficiency = max(0.0, min(1.0, (11.0 - mttc) / 10.0))
    return {
        "hit_rate": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "mttc": round(mttc, 3),
        "score": round(0.50 * hit_rate + 0.30 * mrr + 0.20 * efficiency, 4),
    }


CONFIGURATIONS = {
    "core": ("deterministic only", {"use_dense": False, "use_llm_rerank": False,
                                    "use_llm_extract": False, "use_llm_message": False}),
    "full": ("dense + LLM recovery", {"use_dense": True, "use_llm_rerank": True,
                                      "use_llm_extract": True, "use_llm_message": False}),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="data/catalog.jsonl")
    parser.add_argument("--dataset", default="data/public_set.jsonl")
    parser.add_argument("--levels", default="0,1,2")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default="submission/docs/paraphrase_stress.json")
    args = parser.parse_args()

    samples = load_jsonl(args.dataset)
    if args.limit:
        samples = samples[: args.limit]
    catalog_ids, categories, products = catalog_index(args.catalog)
    levels = [int(v) for v in args.levels.split(",") if v.strip()]

    rows: dict[str, dict] = defaultdict(dict)
    print(f"paraphrase stress ({len(samples)} sessions)\n")
    header = f"{'configuration':24s}" + "".join(f"{'L'+str(l):>12s}" for l in levels)
    print(header)
    print("-" * len(header))
    for name, (label, overrides) in CONFIGURATIONS.items():
        config = Config()
        for key, value in overrides.items():
            setattr(config, key, value)
        config.catalog_path = Path(args.catalog)
        agent = Agent(args.catalog, config=config)
        cells = []
        for level in levels:
            result = run_level(agent, samples, categories, products, catalog_ids, level)
            rows[name][f"level_{level}"] = result
            cells.append(f"{result['score']:12.4f}")
        print(f"{label:24s}" + "".join(cells), flush=True)
        agent.client.close()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
