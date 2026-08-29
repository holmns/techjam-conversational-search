"""Dense lane: in-memory semantic retrieval over OpenRouter embeddings.

Scope rules forbid an external vector-database cluster, so this is a plain
float32 matrix with a normalized dot product. At 50k x 1024 that is ~200 MB
resident and a full similarity scan costs about 25 ms -- well inside the turn
budget and with no infrastructure to operate.

Catalog vectors are built once and cached to disk, so an evaluation run makes no
embedding calls for the catalog at all; only the per-turn query is embedded.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..catalog import Catalog
from ..config import Config
from ..openrouter import OpenRouterClient


class DenseIndex:
    """Normalized embedding matrix with cosine similarity search."""

    def __init__(self, config: Config, client: OpenRouterClient) -> None:
        self.config = config
        self.client = client
        self.matrix: np.ndarray | None = None
        self.ready = False

    # -------------------------------------------------------------- storage
    def _paths(self) -> tuple[Path, Path]:
        slug = self.config.embed_model.replace("/", "_")
        base = self.config.cache_dir / f"catalog_{slug}"
        return base.with_suffix(".f16.npy"), base.with_suffix(".meta.json")

    def load(self, catalog: Catalog) -> bool:
        """Load cached catalog vectors if they match the current catalog."""
        vectors_path, meta_path = self._paths()
        if not vectors_path.exists() or not meta_path.exists():
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("size") != catalog.size or meta.get("model") != self.config.embed_model:
                return False
            stored = np.load(vectors_path)
            if stored.shape[0] != catalog.size:
                return False
        except Exception:
            return False
        self.matrix = np.ascontiguousarray(stored.astype(np.float32))
        self.ready = True
        return True

    def save(self, catalog: Catalog) -> None:
        if self.matrix is None:
            return
        vectors_path, meta_path = self._paths()
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        # float16 halves the cache to ~100 MB; the precision loss is far below
        # what cosine ranking is sensitive to.
        np.save(vectors_path, self.matrix.astype(np.float16))
        meta_path.write_text(
            json.dumps({"size": catalog.size, "model": self.config.embed_model,
                        "dim": int(self.matrix.shape[1])}),
            encoding="utf-8",
        )

    # ---------------------------------------------------------------- build
    def build(self, catalog: Catalog, verbose: bool = True) -> bool:
        """Embed the whole catalog. Returns False if the API is unreachable."""
        if not self.client.available:
            return False
        done = [0]
        start = time.time()

        def progress(count: int) -> None:
            done[0] += count
            if verbose and done[0] % 5000 < count:
                rate = done[0] / max(1e-6, time.time() - start)
                print(f"  embedded {done[0]:,}/{catalog.size:,} ({rate:.0f}/s)", flush=True)

        vectors = self.client.embed_many(catalog.embed_text, progress=progress)
        if vectors is None:
            return False
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix /= np.clip(norms, 1e-9, None)
        self.matrix = matrix
        self.ready = True
        return True

    def ensure(self, catalog: Catalog, verbose: bool = True) -> bool:
        return self.load(catalog) or (self.build(catalog, verbose) and (self.save(catalog) or True))

    # --------------------------------------------------------------- search
    def embed_query(self, text: str) -> np.ndarray | None:
        vectors = self.client.embed([text])
        if not vectors:
            return None
        vector = np.asarray(vectors[0], dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-9 else None

    def similarity(self, query: np.ndarray, subset: list[int] | None = None) -> dict[int, float]:
        """Cosine similarity, restricted to a candidate subset when supplied."""
        if not self.ready or self.matrix is None:
            return {}
        if subset is None:
            scores = self.matrix @ query
            return {doc: float(scores[doc]) for doc in range(scores.shape[0])}
        if not subset:
            return {}
        rows = np.asarray(subset, dtype=np.int64)
        scores = self.matrix[rows] @ query
        return {int(doc): float(score) for doc, score in zip(rows, scores)}

    def top_k(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if not self.ready or self.matrix is None:
            return []
        scores = self.matrix @ query
        k = min(k, scores.shape[0])
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(doc), float(scores[doc])) for doc in top]
