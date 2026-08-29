"""Run the public-set evaluator against the agent and report metrics + cost.

    python3 -m submission.scripts.evaluate                # full pipeline
    TECHJAM_USE_LLM_MESSAGE=0 python3 -m submission.scripts.evaluate   # skip unscored text
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from evaluator.local_evaluator import catalog_index, evaluate, load_jsonl
from submission.src.agent import Agent
from submission.src.config import CONFIG


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default=str(CONFIG.catalog_path))
    parser.add_argument("--dataset", default="data/public_set.jsonl")
    parser.add_argument("--output", default="results.json")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    start = time.time()
    agent = Agent(args.catalog)
    build_s = time.time() - start
    samples = load_jsonl(args.dataset)
    if args.limit:
        samples = samples[: args.limit]
    catalog_ids, categories, products = catalog_index(args.catalog)

    run_start = time.time()
    result = evaluate(agent, samples, catalog_ids, categories, products)
    elapsed = time.time() - run_start

    turns = sum(s["first_hit_turn"] or 10 for s in result["sessions"])
    usage = agent.client.usage.summary()
    result["run_profile"] = {
        "index_build_s": round(build_s, 1),
        "eval_wall_s": round(elapsed, 1),
        "agent_turns": turns,
        "latency_per_turn_s": round(elapsed / max(1, turns), 3),
        "dense_index": agent.dense_status,
        "embed_model": CONFIG.embed_model,
        "chat_model": CONFIG.chat_model,
        "api_calls": usage["calls"],
        "api_errors": usage["errors"],
        "cost_usd": usage["cost_usd"],
        "cost_per_session_usd": round(usage["cost_usd"] / max(1, len(samples)), 6),
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "sessions"}, indent=2))
    agent.client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
