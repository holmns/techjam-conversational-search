"""One-off: embed the frozen catalog and cache the vectors to disk.

Run once before evaluation. Subsequent runs load the cache and make zero
embedding calls for the catalog.

    python3 -m submission.scripts.build_embeddings
"""
from __future__ import annotations

import sys
import time

from submission.src.catalog import load_catalog
from submission.src.config import CONFIG
from submission.src.indexes.dense import DenseIndex
from submission.src.openrouter import OpenRouterClient


def main() -> int:
    client = OpenRouterClient(CONFIG)
    if not client.available:
        print(f"error: {CONFIG.api_key_env} is not set (expected in .env)", file=sys.stderr)
        return 1
    print(f"catalog : {CONFIG.catalog_path}")
    print(f"model   : {CONFIG.embed_model}")
    catalog = load_catalog(CONFIG.catalog_path)
    print(f"products: {catalog.size:,}")

    index = DenseIndex(CONFIG, client)
    if index.load(catalog):
        print("cache hit - vectors already built; nothing to do.")
        return 0

    start = time.time()
    if not index.build(catalog):
        print("error: embedding build failed (see network/API state)", file=sys.stderr)
        return 1
    index.save(catalog)
    usage = client.usage.summary()
    elapsed = time.time() - start
    print(f"\nbuilt {catalog.size:,} vectors (dim {index.matrix.shape[1]}) in {elapsed:.0f}s")
    print(f"tokens : {usage['prompt_tokens']:,}")
    print(f"cost   : ${usage['cost_usd']:.4f}")
    print(f"cached : {index._paths()[0]}")
    client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
