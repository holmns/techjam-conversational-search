"""Submission entry point — exports the `Agent` the organizer harness imports.

    from submission.agent import Agent

The implementation lives in `submission/src/`; this module only wires it up so
the required interface is obvious at the top level of the bundle.

    reset(session_id, user_profile) -> None
    respond(session_id, user_message, turn, top_k) -> dict

Network access is optional. The agent runs fully offline when
`OPEN_ROUTER_API_KEY` is unset or the four `TECHJAM_USE_*` switches are `0`;
see README.md §6 for the disclosure.
"""
from __future__ import annotations

try:
    # Imported as part of the package, e.g. `from submission.agent import Agent`.
    from .src.agent import Agent
except ImportError:  # pragma: no cover
    # Imported with the submission directory itself on sys.path, e.g. after the
    # bundle is copied somewhere and run as `from agent import Agent`.
    from src.agent import Agent

__all__ = ["Agent"]
