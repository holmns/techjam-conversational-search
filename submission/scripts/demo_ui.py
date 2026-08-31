"""Browser demo for the real agent and evaluator conversation loop.

The server has no web-framework dependency. It exposes a small JSON API around
the same ``Agent`` and ``local_evaluator`` helpers used by the command-line
evaluation, then serves the static interface in ``submission/ui``.

    python3 -m submission.scripts.demo_ui
    python3 -m submission.scripts.demo_ui --offline --no-browser
"""
from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
import uuid
import webbrowser
from collections import Counter, defaultdict
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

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


REPO_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = Path(__file__).resolve().parents[1] / "ui"
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
SESSION_TURN_RE = re.compile(r"^/api/sessions/([a-f0-9]+)/turn$")


def _safe_text(value: object, limit: int = 180) -> str:
    return " ".join(str(value or "").split())[:limit]


class DemoApplication:
    """Stateful adapter from HTTP-sized actions to the agent protocol."""

    def __init__(self, catalog_path: str | Path, dataset_path: str | Path,
                 offline: bool = False) -> None:
        self.catalog_path = Path(catalog_path)
        self.samples = load_jsonl(dataset_path)
        self.catalog_ids, self.categories, self.products = catalog_index(self.catalog_path)

        config = Config()
        config.catalog_path = self.catalog_path
        if offline:
            config.use_dense = False
            config.use_llm_extract = False
            config.use_llm_interpret = False
            config.use_llm_rerank = False
            config.use_llm_message = False
        self.agent = Agent(self.catalog_path, config=config)
        self.offline = offline

        self._sessions: dict[str, dict[str, Any]] = {}
        self._samples_by_scenario: dict[str, list[dict]] = defaultdict(list)
        for sample in self.samples:
            self._samples_by_scenario[str(sample["scenario_type"])].append(sample)
        self._scenario_cursor: Counter[str] = Counter()
        self._lock = threading.RLock()

    # -------------------------------------------------------------- public API
    def bootstrap(self) -> dict:
        scenarios = [
            {
                "id": name,
                "label": name.replace("_", " "),
                "count": len(items),
            }
            for name, items in self._samples_by_scenario.items()
        ]
        return {
            "catalog_size": len(self.catalog_ids),
            "sample_count": len(self.samples),
            "scenarios": scenarios,
            "max_turns": MAX_TURNS,
            "top_k": TOP_K,
            "runtime": {
                "offline": self.offline,
                "dense": self.agent.dense_status,
                "llm": self.agent.client.available and not self.offline,
                "chat_model": self.agent.config.chat_model,
                "embed_model": self.agent.config.embed_model,
            },
        }

    def create_session(self, request: dict) -> dict:
        mode = str(request.get("mode") or "evaluator")
        if mode not in {"evaluator", "human"}:
            raise ValueError("mode must be 'evaluator' or 'human'")
        with self._lock:
            session_id = uuid.uuid4().hex
            if mode == "evaluator":
                session = self._new_evaluator_session(session_id, request)
            else:
                session = self._new_human_session(session_id, request)
            self._sessions[session_id] = session

            # A simulator session opens with one real exchange so the UI is
            # useful the moment it loads. Human mode waits for typed input.
            if mode == "evaluator":
                self._advance(session, None)
            return self._snapshot(session)

    def turn(self, session_id: str, request: dict) -> dict:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError("session not found")
            if session["complete"]:
                return self._snapshot(session)
            message = request.get("message")
            self._advance(session, str(message) if message is not None else None)
            return self._snapshot(session)

    # --------------------------------------------------------------- sessions
    def _pick_sample(self, request: dict) -> dict:
        requested_id = str(request.get("sample_id") or "")
        if requested_id:
            for sample in self.samples:
                if sample["sample_id"] == requested_id:
                    return sample
            raise ValueError(f"unknown sample_id: {requested_id}")

        scenario = str(request.get("scenario") or "buying")
        candidates = self._samples_by_scenario.get(scenario)
        if not candidates:
            raise ValueError(f"unknown scenario: {scenario}")
        position = self._scenario_cursor[scenario] % len(candidates)
        self._scenario_cursor[scenario] += 1
        return candidates[position]

    def _new_evaluator_session(self, session_id: str, request: dict) -> dict:
        chosen = self._pick_sample(request)
        target = str(chosen["ground_truth"]["parent_asin"])
        card = intent_card(self.products[target])
        seed = f"{chosen['sample_id']}\0{chosen['scenario_type']}"
        behavior = behavior_for(str(chosen["scenario_type"]), card, random.Random(seed))
        effective = {**chosen, "intent_card": card, "behavior": behavior}
        disclosed: set[str] = set()
        next_message = initial_message(
            effective,
            coarse_category(self.categories.get(target, [])),
            disclosed,
        )
        self.agent.reset(session_id, chosen["user_profile"])
        return {
            "id": session_id,
            "mode": "evaluator",
            "sample": chosen,
            "effective": effective,
            "target": target,
            "turn": 0,
            "messages": [],
            "next_message": next_message,
            "disclosed": disclosed,
            "boundary_used": False,
            "override_applied": chosen["scenario_type"] != "intent_override",
            "hit_turn": None,
            "best_rank": None,
            "complete": False,
            "last_trace": None,
            "last_latency_ms": 0,
        }

    def _new_human_session(self, session_id: str, request: dict) -> dict:
        profile = request.get("profile") if isinstance(request.get("profile"), dict) else {}
        if not profile:
            profile = {
                "summary": "No purchase history supplied for this demo shopper.",
                "preference_tags": [],
                "rating_style": "unknown",
            }
        self.agent.reset(session_id, profile)
        return {
            "id": session_id,
            "mode": "human",
            "profile": profile,
            "target": None,
            "turn": 0,
            "messages": [],
            "next_message": None,
            "disclosed": set(),
            "hit_turn": None,
            "best_rank": None,
            "complete": False,
            "last_trace": None,
            "last_latency_ms": 0,
        }

    def _advance(self, session: dict, human_message: str | None) -> None:
        if session["turn"] >= MAX_TURNS:
            session["complete"] = True
            return
        if session["mode"] == "evaluator":
            user_message = str(session["next_message"])
        else:
            user_message = _safe_text(human_message, 1200)
            if not user_message:
                raise ValueError("message cannot be empty")

        session["turn"] += 1
        turn = session["turn"]
        trace_mark = len(self.agent.trace)
        started = time.perf_counter()
        response = self.agent.respond(session["id"], user_message, turn, TOP_K)
        session["last_latency_ms"] = round((time.perf_counter() - started) * 1000)
        trace = self.agent.trace[-1] if len(self.agent.trace) > trace_mark else {}
        session["last_trace"] = trace

        ranked = normalize_recommendations(response.get("recommendations"), self.catalog_ids)
        recommendations = self._recommendations(ranked, response, trace, session.get("target"))
        exchange = {
            "turn": turn,
            "user": {
                "role": "user",
                "label": "Local evaluator" if session["mode"] == "evaluator" else "You",
                "text": user_message,
            },
            "agent": {
                "role": "agent",
                "label": "Search agent",
                "text": _safe_text(response.get("message"), 1200),
                "ask_attribute": response.get("ask_attribute"),
                "recommendations": recommendations,
                "usage": response.get("usage") if isinstance(response.get("usage"), dict) else {},
            },
        }
        session["messages"].append(exchange)

        if session["mode"] == "evaluator":
            self._advance_evaluator_state(session, ranked, response)
        elif turn >= MAX_TURNS:
            session["complete"] = True

    def _advance_evaluator_state(self, session: dict, ranked: list[str], response: dict) -> None:
        turn = session["turn"]
        target = session["target"]
        if session["override_applied"] and target in ranked:
            session["best_rank"] = ranked.index(target) + 1
            session["hit_turn"] = turn
            session["complete"] = True
            session["next_message"] = None
            return
        if turn >= MAX_TURNS:
            session["complete"] = True
            session["next_message"] = None
            return

        override = session["effective"].get("behavior", {}).get("override") or {}
        if not session["override_applied"] and turn + 1 == int(override.get("turn", 3)):
            session["override_applied"] = True
            new_value = str(override.get("new_value", ""))
            if new_value:
                session["disclosed"].add(new_value)
            session["next_message"] = str(
                override.get("message", "Actually, please ignore my earlier preference.")
            )
        else:
            next_message, boundary_used = customer_reply(
                session["effective"],
                response.get("ask_attribute"),
                session["disclosed"],
                session["boundary_used"],
            )
            session["next_message"] = next_message
            session["boundary_used"] = boundary_used

    # -------------------------------------------------------------- formatting
    def _recommendations(self, ranked: list[str], response: dict, trace: dict,
                         target: str | None) -> list[dict]:
        response_items = {
            str(item.get("parent_asin")): item
            for item in response.get("recommendations", [])
            if isinstance(item, dict) and item.get("parent_asin")
        }
        score_by_id = {
            str(item.get("parent_asin")): item.get("soft_score")
            for item in trace.get("ranking", [])
            if isinstance(item, dict)
        }
        return [
            {
                **self._product(asin),
                "rank": rank,
                "is_target": asin == target,
                "soft_score": score_by_id.get(asin),
                "reason": _safe_text(response_items.get(asin, {}).get("reason"), 180) or None,
            }
            for rank, asin in enumerate(ranked, start=1)
        ]

    def _product(self, asin: str | None) -> dict | None:
        if not asin or asin not in self.products:
            return None
        item = self.products[asin]
        features = [
            _safe_text(value, 110)
            for value in item.get("features") or []
            if _safe_text(value, 110)
        ][:3]
        try:
            price = float(item["price"]) if item.get("price") not in (None, "") else None
        except (TypeError, ValueError):
            price = None
        try:
            rating = float(item.get("average_rating") or 0)
        except (TypeError, ValueError):
            rating = 0.0
        try:
            reviews = int(item.get("rating_number") or 0)
        except (TypeError, ValueError):
            reviews = 0
        return {
            "parent_asin": asin,
            "title": _safe_text(item.get("title"), 240),
            "brand": _safe_text(item.get("store"), 80),
            "price": price,
            "rating": rating,
            "reviews": reviews,
            "category": coarse_category(item.get("categories") or []),
            "features": features,
        }

    def _snapshot(self, session: dict) -> dict:
        trace = session.get("last_trace") or {}
        state = self.agent._sessions.get(session["id"])
        profile = (
            session["sample"].get("user_profile", {})
            if session["mode"] == "evaluator"
            else session.get("profile", {})
        )
        hit_turn = session.get("hit_turn")
        best_rank = session.get("best_rank")
        reciprocal_rank = 0.0 if not best_rank else round(1.0 / best_rank, 4)
        efficiency = round(max(0.0, min(1.0, (11 - (hit_turn or 11)) / 10)), 3)
        result = {
            "session_id": session["id"],
            "mode": session["mode"],
            "turn": session["turn"],
            "complete": session["complete"],
            "messages": session["messages"],
            "next_message": session.get("next_message"),
            "profile": profile,
            "metrics": {
                "hit": hit_turn is not None,
                "hit_turn": hit_turn,
                "best_rank": best_rank,
                "reciprocal_rank": reciprocal_rank,
                "efficiency": efficiency,
                "latency_ms": session.get("last_latency_ms", 0),
            },
            "trace": trace,
            "state": {
                "category": getattr(state, "category", None),
                "route": getattr(state, "route", "buying"),
                "profile_terms": list(getattr(state, "profile_terms", [])),
                "material": getattr(state, "material", None),
                "color": getattr(state, "color", None),
                "price": getattr(state, "price", None),
                "asked": list(getattr(state, "asked", [])),
                "exhausted": bool(getattr(state, "exhausted", False)),
            },
        }
        if session["mode"] == "evaluator":
            sample = session["sample"]
            result["scenario"] = {
                "sample_id": sample["sample_id"],
                "type": sample["scenario_type"],
                "difficulty": sample.get("difficulty_bucket", ""),
                "intent_card": session["effective"]["intent_card"],
                "disclosed": sorted(session["disclosed"]),
            }
            result["target"] = self._product(session["target"])
        else:
            result["scenario"] = None
            result["target"] = None
        return result


class DemoRequestHandler(BaseHTTPRequestHandler):
    """Minimal JSON/static HTTP handler with a fixed asset allowlist."""

    server_version = "TechJamDemo/1.0"

    def __init__(self, *args, app: DemoApplication, verbose: bool = False, **kwargs) -> None:
        self.app = app
        self.verbose = verbose
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        path = urlsplit(self.path).path
        if path == "/api/bootstrap":
            self._send_json(self.app.bootstrap())
            return
        asset = STATIC_FILES.get(path)
        if asset is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        filename, content_type = asset
        try:
            body = (UI_ROOT / filename).read_bytes()
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._send(body, content_type)

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        path = urlsplit(self.path).path
        try:
            payload = self._read_json()
            if path == "/api/sessions":
                result = self.app.create_session(payload)
                self._send_json(result, HTTPStatus.CREATED)
                return
            match = SESSION_TURN_RE.match(path)
            if match:
                result = self.app.turn(match.group(1), payload)
                self._send_json(result)
                return
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except KeyError as error:
            self._send_json({"error": str(error).strip("'")}, HTTPStatus.NOT_FOUND)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except Exception as error:  # pragma: no cover - final HTTP safety net
            self._send_json({"error": f"demo request failed: {error}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("invalid Content-Length") from error
        if length > 32_000:
            raise ValueError("request body is too large")
        raw = self.rfile.read(length) if length else b"{}"
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("request body must be a JSON object")
        return value

    def _send_json(self, value: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self._send(body, "application/json; charset=utf-8", status)

    def _send(self, body: bytes, content_type: str,
              status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; object-src 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        if self.verbose:
            super().log_message(format, *args)


def make_server(app: DemoApplication, host: str, port: int,
                verbose: bool = False) -> ThreadingHTTPServer:
    handler = partial(DemoRequestHandler, app=app, verbose=verbose)
    return ThreadingHTTPServer((host, port), handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the TechJam conversation demo UI")
    parser.add_argument("--catalog", default=str(REPO_ROOT / "data" / "catalog.jsonl"))
    parser.add_argument("--dataset", default=str(REPO_ROOT / "data" / "public_set.jsonl"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--offline", action="store_true", help="Disable remote LLM and dense-query calls")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    print("Loading the catalog and retrieval indexes...")
    app = DemoApplication(args.catalog, args.dataset, offline=args.offline)
    server = make_server(app, args.host, args.port, verbose=args.verbose)
    address = f"http://{args.host}:{server.server_address[1]}"
    print(f"Demo ready at {address}")
    print("Press Ctrl-C to stop.")
    if not args.no_browser:
        threading.Timer(0.4, webbrowser.open, args=(address,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping demo.")
    finally:
        server.server_close()
        app.agent.client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
