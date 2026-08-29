"""Ablation harness: make every lane justify its latency and cost.

Runs the public set under several configurations and prints a comparison table.
Configurations that need no network run first so a partial run is still useful.

    python3 -m submission.scripts.ablate
    python3 -m submission.scripts.ablate --only core,full --limit 60
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from evaluator.local_evaluator import catalog_index, evaluate, load_jsonl
from submission.src.agent import Agent
from submission.src.config import Config

# name -> (description, config overrides)
CONFIGURATIONS: dict[str, tuple[str, dict]] = {
    "core": (
        "deterministic only (exact + BM25 + priors)",
        {"use_dense": False, "use_llm_rerank": False, "use_llm_extract": False,
         "use_llm_message": False},
    ),
    "core_ungated": (
        "deterministic, always emit top-10",
        {"use_dense": False, "use_llm_rerank": False, "use_llm_extract": False,
         "use_llm_message": False, "expand_turn": 1},
    ),
    "dense": (
        "+ dense embedding lane",
        {"use_dense": True, "use_llm_rerank": False, "use_llm_extract": False,
         "use_llm_message": False},
    ),
    "rerank": (
        "+ LLM reranker (no dense)",
        {"use_dense": False, "use_llm_rerank": True, "use_llm_extract": False,
         "use_llm_message": False},
    ),
    "full": (
        "full pipeline (dense + LLM rerank + extract)",
        {"use_dense": True, "use_llm_rerank": True, "use_llm_extract": True,
         "use_llm_message": False},
    ),
}


def run(name: str, overrides: dict, samples: list, catalog_path: str) -> dict:
    config = Config()
    for key, value in overrides.items():
        setattr(config, key, value)
    config.catalog_path = Path(catalog_path)

    agent = Agent(catalog_path, config=config)
    catalog_ids, categories, products = catalog_index(catalog_path)
    start = time.time()
    result = evaluate(agent, samples, catalog_ids, categories, products)
    elapsed = time.time() - start
    usage = agent.client.usage.summary()
    agent.client.close()
    return {
        "name": name,
        "score": result["recommended_technical_score"],
        "hit_rate": result["hit_rate_at_10"],
        "mrr": result["mrr"],
        "mttc": result["mttc"],
        "efficiency": result["efficiency"],
        "wall_s": round(elapsed, 1),
        "turns": len(agent.trace),
        "s_per_turn": round(elapsed / max(1, len(agent.trace)), 3),
        "api_calls": usage["calls"],
        "cost_usd": usage["cost_usd"],
        "scenario": result["scenario_metrics"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="data/catalog.jsonl")
    parser.add_argument("--dataset", default="data/public_set.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", default="")
    parser.add_argument("--output", default="submission/docs/ablation.json")
    args = parser.parse_args()

    samples = load_jsonl(args.dataset)
    if args.limit:
        samples = samples[: args.limit]
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(CONFIGURATIONS)

    rows = []
    header = f"{'configuration':34s} {'score':>7s} {'HR@10':>7s} {'MRR':>7s} {'MTTC':>6s} {'s/turn':>7s} {'calls':>6s} {'cost$':>8s}"
    print(header)
    print("-" * len(header))
    for name in names:
        description, overrides = CONFIGURATIONS[name]
        row = run(name, overrides, samples, args.catalog)
        rows.append(row)
        print(f"{description:34s} {row['score']:7.4f} {row['hit_rate']:7.4f} "
              f"{row['mrr']:7.4f} {row['mttc']:6.2f} {row['s_per_turn']:7.3f} "
              f"{row['api_calls']:6d} {row['cost_usd']:8.4f}", flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
