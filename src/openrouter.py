"""Minimal OpenRouter client built on the standard library.

`requests` is not available in the target environment, so this wraps urllib with
the three things the pipeline actually needs: retries with backoff, thread-safe
usage accounting, and a persistent on-disk cache for embeddings.

Every method returns ``None`` on failure rather than raising. Callers treat the
LLM and embedding lanes as optional signals, so a network problem degrades the
agent to its deterministic core instead of failing the session.
"""
from __future__ import annotations

import hashlib
import json
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import CONFIG, Config


class UsageMeter:
    """Thread-safe token and cost accounting, reported back to the evaluator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0
        self.calls = 0
        self.errors = 0
        self.latency_s = 0.0

    def record(self, usage: dict | None, latency: float, failed: bool = False) -> None:
        with self._lock:
            self.calls += 1
            self.latency_s += latency
            if failed:
                self.errors += 1
            if usage:
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                self.cost_usd += float(usage.get("cost") or 0.0)

    def take_turn_usage(self) -> dict:
        """Snapshot cumulative usage for one `respond` call."""
        with self._lock:
            return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens}

    def summary(self) -> dict:
        with self._lock:
            return {
                "calls": self.calls,
                "errors": self.errors,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cost_usd": round(self.cost_usd, 6),
                "total_latency_s": round(self.latency_s, 2),
            }


class OpenRouterClient:
    def __init__(self, config: Config = CONFIG) -> None:
        self.config = config
        self.usage = UsageMeter()
        self._cache_lock = threading.Lock()
        self._embed_cache: dict[str, list[float]] = {}
        self._cache_path = config.cache_dir / "embed_cache.jsonl"
        self._cache_handle = None

    # ---------------------------------------------------------------- http
    @property
    def available(self) -> bool:
        return bool(self.config.api_key)

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            # Identifies the project to OpenRouter; deliberately carries no user data.
            "HTTP-Referer": "https://github.com/techjam/conversational-search",
            "X-Title": "TechJam Conversational Search",
        }

    def _post(self, path: str, payload: dict, timeout: float | None = None) -> dict | None:
        url = f"{self.config.base_url}{path}"
        body = json.dumps(payload).encode("utf-8")
        delay = 0.6
        for attempt in range(self.config.max_retries):
            start = time.time()
            try:
                request = urllib.request.Request(url, data=body, headers=self._headers())
                with urllib.request.urlopen(request, timeout=timeout or self.config.request_timeout) as response:
                    data = json.load(response)
                self.usage.record(data.get("usage"), time.time() - start)
                return data
            except urllib.error.HTTPError as error:
                retryable = error.code in (408, 409, 429, 500, 502, 503, 504)
                self.usage.record(None, time.time() - start, failed=True)
                if not retryable or attempt == self.config.max_retries - 1:
                    return None
            except Exception:
                self.usage.record(None, time.time() - start, failed=True)
                if attempt == self.config.max_retries - 1:
                    return None
            time.sleep(delay + random.random() * 0.3)
            delay *= 2
        return None

    # ----------------------------------------------------------- embeddings
    def _load_cache(self) -> None:
        if self._embed_cache or not self._cache_path.exists():
            return
        with self._cache_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                    self._embed_cache[record["k"]] = record["v"]
                except Exception:
                    continue

    def _cache_key(self, text: str) -> str:
        digest = hashlib.sha1(f"{self.config.embed_model}\0{text}".encode("utf-8")).hexdigest()
        return digest

    def _cache_put(self, key: str, vector: list[float]) -> None:
        with self._cache_lock:
            self._embed_cache[key] = vector
            if self._cache_handle is None:
                self.config.cache_dir.mkdir(parents=True, exist_ok=True)
                self._cache_handle = self._cache_path.open("a", encoding="utf-8")
            self._cache_handle.write(json.dumps({"k": key, "v": vector}) + "\n")

    def embed(self, texts: list[str], use_cache: bool = True) -> list[list[float]] | None:
        """Embed a list of texts, returning one vector per input (or None on failure)."""
        if not texts or not self.available:
            return None
        if use_cache:
            self._load_cache()
        results: list[list[float] | None] = [None] * len(texts)
        pending: list[int] = []
        for index, text in enumerate(texts):
            if use_cache:
                hit = self._embed_cache.get(self._cache_key(text))
                if hit is not None:
                    results[index] = hit
                    continue
            pending.append(index)

        for start in range(0, len(pending), self.config.embed_batch):
            chunk = pending[start : start + self.config.embed_batch]
            payload = {"model": self.config.embed_model, "input": [texts[i] for i in chunk]}
            data = self._post("/embeddings", payload)
            if data is None:
                return None
            rows = sorted(data.get("data", []), key=lambda row: row.get("index", 0))
            if len(rows) != len(chunk):
                return None
            for position, row in zip(chunk, rows):
                vector = row.get("embedding")
                if not vector:
                    return None
                results[position] = vector
                if use_cache:
                    self._cache_put(self._cache_key(texts[position]), vector)
        if any(vector is None for vector in results):
            return None
        return results  # type: ignore[return-value]

    def embed_many(self, texts: list[str], progress=None, passes: int = 5) -> list[list[float]] | None:
        """Parallel embedding for bulk catalog builds.

        Sustained concurrency draws transient rate limiting, so failed chunks are
        retried over several passes with the worker count halved each time. A
        single flaky chunk must not discard an otherwise complete build.
        """
        if not texts or not self.available:
            return None
        batch = self.config.embed_batch
        chunks = [texts[i : i + batch] for i in range(0, len(texts), batch)]
        out: list[list[list[float]] | None] = [None] * len(chunks)
        outstanding = list(range(len(chunks)))
        workers = max(1, self.config.embed_workers)

        for attempt in range(passes):
            if not outstanding:
                break
            if attempt:
                time.sleep(2.0 * attempt)
                workers = max(1, workers // 2)

            def run(index: int) -> None:
                chunk = chunks[index]
                data = self._post("/embeddings", {"model": self.config.embed_model, "input": chunk})
                if data is None:
                    return
                rows = sorted(data.get("data", []), key=lambda row: row.get("index", 0))
                if len(rows) != len(chunk):
                    return
                out[index] = [row["embedding"] for row in rows]
                if progress is not None:
                    progress(len(chunk))

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(run, outstanding))
            outstanding = [index for index in outstanding if out[index] is None]

        if outstanding:
            return None
        return [vector for chunk in out for vector in chunk]  # type: ignore[union-attr]

    # ----------------------------------------------------------------- chat
    def chat_json(self, system: str, user: str, schema: dict, max_tokens: int = 512) -> dict | None:
        """Structured chat completion. Returns the parsed object or None."""
        if not self.available:
            return None
        payload = {
            "model": self.config.chat_model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": schema},
            },
        }
        data = self._post("/chat/completions", payload)
        if not data:
            return None
        try:
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)
        except Exception:
            return None

    def close(self) -> None:
        with self._cache_lock:
            if self._cache_handle is not None:
                self._cache_handle.close()
                self._cache_handle = None
