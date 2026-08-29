"""Narrated multi-turn session against the real simulator.

Prints the conversation alongside the agent's internal state so the retrieval
decisions are visible, not just the final answer.

    python3 -m submission.scripts.demo                     # first buying session
    python3 -m submission.scripts.demo --scenario browsing
    python3 -m submission.scripts.demo --sample public_0002
"""
from __future__ import annotations

import argparse
import random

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

BOLD, DIM, GREEN, YELLOW, CYAN, RESET = (
    "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[36m", "\033[0m",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="data/catalog.jsonl")
    parser.add_argument("--dataset", default="data/public_set.jsonl")
    parser.add_argument("--scenario", default="buying")
    parser.add_argument("--sample", default="")
    args = parser.parse_args()

    samples = load_jsonl(args.dataset)
    if args.sample:
        chosen = next(s for s in samples if s["sample_id"] == args.sample)
    else:
        chosen = next(s for s in samples if s["scenario_type"] == args.scenario)

    catalog_ids, categories, products = catalog_index(args.catalog)
    agent = Agent(args.catalog)

    target = str(chosen["ground_truth"]["parent_asin"])
    card = intent_card(products[target])
    seed = f"{chosen['sample_id']}\0{chosen['scenario_type']}"
    behavior = behavior_for(str(chosen["scenario_type"]), card, random.Random(seed))
    effective = {**chosen, "intent_card": card, "behavior": behavior}

    print(f"\n{BOLD}session {chosen['sample_id']}  ({chosen['scenario_type']}){RESET}")
    print(f"{DIM}hidden target : {target} - {products[target].get('title', '')[:70]}{RESET}")
    print(f"{DIM}profile       : {chosen['user_profile'].get('summary', '')}{RESET}")
    print(f"{DIM}dense index   : {agent.dense_status} | chat: {agent.config.chat_model}{RESET}\n")

    agent.reset(chosen["sample_id"], chosen["user_profile"])
    disclosed: set[str] = set()
    boundary_used = False
    override_applied = chosen["scenario_type"] != "intent_override"
    message = initial_message(effective, coarse_category(categories.get(target, [])), disclosed)

    for turn in range(1, MAX_TURNS + 1):
        print(f"{BOLD}turn {turn}{RESET}")
        print(f"  {CYAN}customer{RESET} {message}")
        response = agent.respond(chosen["sample_id"], message, turn, TOP_K)
        trace = agent.trace[-1]
        ranked = normalize_recommendations(response.get("recommendations"), catalog_ids)

        print(f"  {GREEN}agent   {RESET} {response['message']}")
        print(f"  {DIM}          ask_attribute={response['ask_attribute']!r}  "
              f"route={trace['route']}  pool={trace['pool']}  tie={trace['ambiguity']}  "
              f"evidence={trace['evidence']}  dense={trace['dense']}  rerank={trace['reranked']}{RESET}")
        for position, asin in enumerate(ranked[:3], start=1):
            mark = f"{GREEN} <- target{RESET}" if asin == target else ""
            title = str(products[asin].get("title", ""))[:62]
            print(f"  {DIM}          {position}. {asin}  {title}{RESET}{mark}")
        if len(ranked) > 3:
            print(f"  {DIM}          ... {len(ranked) - 3} more{RESET}")

        if override_applied and target in ranked:
            rank = ranked.index(target) + 1
            print(f"\n{BOLD}{GREEN}hit{RESET} turn {turn}, rank {rank}, "
                  f"reciprocal rank {1 / rank:.3f}")
            break
        if turn == MAX_TURNS:
            print(f"\n{BOLD}{YELLOW}miss{RESET} - target never surfaced")
            break

        override = effective.get("behavior", {}).get("override") or {}
        if not override_applied and turn + 1 == int(override.get("turn", 3)):
            override_applied = True
            if str(override.get("new_value", "")):
                disclosed.add(str(override["new_value"]))
            message = str(override.get("message", "Actually, please ignore that."))
            print(f"  {DIM}          [simulator: intent override fires next turn]{RESET}")
        else:
            message, boundary_used = customer_reply(
                effective, response.get("ask_attribute"), disclosed, boundary_used
            )
        print()

    usage = agent.client.usage.summary()
    print(f"\n{DIM}api calls {usage['calls']}  tokens {usage['prompt_tokens']}+"
          f"{usage['completion_tokens']}  cost ${usage['cost_usd']:.5f}  "
          f"latency {usage['total_latency_s']:.1f}s{RESET}\n")
    agent.client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
