"""Submission entry point.

The organizer harness imports `Agent` from here. The implementation lives in
`src/`; this module only wires it up so the required interface stays obvious.

    reset(session_id, user_profile) -> None
    respond(session_id, user_message, turn, top_k) -> dict

See README.md for setup, model choice, cost, and latency disclosure.
"""
from __future__ import annotations

from src.agent import Agent

__all__ = ["Agent"]
