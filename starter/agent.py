"""Harness shim: exposes the submission's `Agent` where the evaluator expects it.

`evaluator/local_evaluator.py` imports `Agent` from this module, so this keeps
`python3 -m evaluator.local_evaluator` working unchanged. The submission bundle
and its own entry point live in `submission/` — see `submission/agent.py`.
"""
from __future__ import annotations

from submission.agent import Agent

__all__ = ["Agent"]
