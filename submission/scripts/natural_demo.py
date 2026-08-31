"""Natural-conversation demo: exercise the agent with human phrasing.

Two modes:

    python3 -m submission.scripts.natural_demo            # scripted walkthrough
    python3 -m submission.scripts.natural_demo --chat     # type to it yourself

The scripted mode replays conversations a simulator never produces -- meta
requests, revisions, negations, chitchat -- and prints what the agent understood
after each turn (intent, ledger, avoid-list) so regressions in natural-language
handling are visible at a glance. With OPEN_ROUTER_API_KEY configured the LLM
interpretation path runs; without it the deterministic rule fallback handles the
same turns.
"""
from __future__ import annotations

import argparse
import sys

from ..agent import Agent

SCRIPTED = [
    (
        "meta + revision (the two reported failures)",
        [
            "I'm looking for a nice pair of sneakers",
            "Ask me but be specific.",
            "white would be nice",
            "go for blue instead",
            "nothing else, that's all",
        ],
    ),
    (
        "negation + budget + vague answers",
        [
            "hi! I need a warm jacket for hiking in winter, under $80",
            "no leather please",
            "don't care, whatever works",
        ],
    ),
]


def show_state(agent: Agent, session_id: str) -> None:
    state = agent._sessions[session_id]
    slots = [
        f"{slot.text!r}({slot.attribute},w={slot.weight:.2f})"
        for slot in sorted(state.slots.values(), key=lambda s: s.turn)
    ]
    print(f"    category={state.category!r} color={state.color!r} "
          f"material={state.material!r} price={state.price!r}")
    print(f"    slots: {', '.join(slots) or '(none)'}")
    if state.avoid:
        print(f"    avoid: {state.avoid}")
    if state.prefer_specific:
        print("    prefer_specific: True")
    nlu_traces = [t for t in agent.trace if "nlu" in t]
    if nlu_traces:
        last = nlu_traces[-1]
        print(f"    last NLU: intent={last['nlu']} via {last['source']} "
              f"-> {last['constraints']}")


def run_scripted(agent: Agent) -> None:
    for name, turns in SCRIPTED:
        print(f"\n=== {name} ===")
        session_id = f"demo_{name[:12]}"
        agent.reset(session_id, {"preference_tags": []})
        agent.trace.clear()
        for turn, message in enumerate(turns, start=1):
            print(f"\n  [{turn}] customer: {message}")
            reply = agent.respond(session_id, message, turn, 10)
            print(f"      agent: {reply['message']}  (ask={reply['ask_attribute']}, "
                  f"{len(reply['recommendations'])} recs)")
            show_state(agent, session_id)


def run_chat(agent: Agent) -> None:
    session_id = "interactive"
    agent.reset(session_id, {"preference_tags": []})
    print("Type as a customer would; empty line or Ctrl-D quits.\n")
    turn = 0
    while turn < 10:
        try:
            message = input("you> ").strip()
        except EOFError:
            break
        if not message:
            break
        turn += 1
        reply = agent.respond(session_id, message, turn, 10)
        print(f"agent> {reply['message']}")
        for position, item in enumerate(reply["recommendations"][:5], start=1):
            doc = agent.catalog.ids.index(item["parent_asin"])
            print(f"       {position}. {agent.catalog.titles[doc][:80]}")
        show_state(agent, session_id)


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--chat", action="store_true",
                                 help="interactive session instead of the scripted one")
    arguments = argument_parser.parse_args()

    agent = Agent()
    stats = agent.stats()
    mode = "LLM interpretation" if agent.llm.enabled else "offline rule fallback"
    print(f"Natural-language path: {mode} (dense: {stats['dense']})")

    if arguments.chat:
        run_chat(agent)
    else:
        run_scripted(agent)


if __name__ == "__main__":
    sys.exit(main())
