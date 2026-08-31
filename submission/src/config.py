"""Central configuration: environment loading and tunable constants.

Every knob the pipeline uses lives here so a run can be reproduced from a single
file. Values may be overridden through the environment, which keeps the agent
configurable inside the organizer harness without code edits.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# submission/src/config.py -> submission/src -> submission -> repository root.
# The catalog, the .env file and the embedding cache all live at the repository
# root, outside the submission bundle, so this walks up past both levels.
PACKAGE_ROOT = Path(__file__).resolve().parent
SUBMISSION_ROOT = PACKAGE_ROOT.parent
REPO_ROOT = SUBMISSION_ROOT.parent


def load_dotenv(path: str | Path = REPO_ROOT / ".env") -> None:
    """Populate os.environ from a .env file without overwriting real env vars."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Config:
    """Runtime configuration for the agent."""

    # --- data ---------------------------------------------------------
    catalog_path: Path = REPO_ROOT / "data" / "catalog.jsonl"
    cache_dir: Path = REPO_ROOT / "data" / "cache"

    # --- OpenRouter ---------------------------------------------------
    api_key_env: str = "OPEN_ROUTER_API_KEY"
    base_url: str = "https://openrouter.ai/api/v1"
    embed_model: str = field(default_factory=lambda: os.environ.get("TECHJAM_EMBED_MODEL", "baai/bge-m3"))
    chat_model: str = field(default_factory=lambda: os.environ.get("TECHJAM_CHAT_MODEL", "google/gemini-2.5-flash-lite"))
    embed_dim: int = 1024
    request_timeout: float = field(default_factory=lambda: _env_float("TECHJAM_TIMEOUT", 45.0))
    max_retries: int = field(default_factory=lambda: _env_int("TECHJAM_RETRIES", 3))
    embed_batch: int = field(default_factory=lambda: _env_int("TECHJAM_EMBED_BATCH", 128))
    embed_workers: int = field(default_factory=lambda: _env_int("TECHJAM_EMBED_WORKERS", 12))

    # --- feature switches ---------------------------------------------
    # Each lane degrades to the deterministic core when disabled or unreachable.
    use_dense: bool = field(default_factory=lambda: _env_flag("TECHJAM_USE_DENSE", True))
    use_llm_rerank: bool = field(default_factory=lambda: _env_flag("TECHJAM_USE_LLM_RERANK", True))
    use_llm_extract: bool = field(default_factory=lambda: _env_flag("TECHJAM_USE_LLM_EXTRACT", True))
    use_llm_interpret: bool = field(default_factory=lambda: _env_flag("TECHJAM_USE_LLM_INTERPRET", True))
    use_llm_message: bool = field(default_factory=lambda: _env_flag("TECHJAM_USE_LLM_MESSAGE", True))

    # --- retrieval fusion ---------------------------------------------
    # Lane weights are per-route; the router picks the row at runtime.
    # Popularity carries far more signal than lexical overlap once constraint
    # evidence has been applied, so the prior weight is deliberately large. The
    # curve is flat from ~8 to ~32; 16 sits in the middle of that plateau.
    w_buying: dict = field(default_factory=lambda: {"exact": 6.0, "lexical": 1.0, "dense": 1.4, "prior": 16.0})
    w_browsing: dict = field(default_factory=lambda: {"exact": 6.0, "lexical": 0.7, "dense": 2.0, "prior": 16.0})
    popularity_alpha: float = field(default_factory=lambda: _env_float("TECHJAM_POP_ALPHA", 32.0))
    slot_decay: float = field(default_factory=lambda: _env_float("TECHJAM_SLOT_DECAY", 0.55))

    # --- clarification / emission policy ------------------------------
    expand_turn: int = field(default_factory=lambda: _env_int("TECHJAM_EXPAND_TURN", 9))
    rerank_pool: int = field(default_factory=lambda: _env_int("TECHJAM_RERANK_POOL", 12))
    rerank_max_ambiguity: int = field(default_factory=lambda: _env_int("TECHJAM_RERANK_MAX_AMBIG", 60))
    # How much the LLM reranker may move a candidate, as an RRF weight against
    # the retrieval order. Below 1.0 the model advises rather than decides.
    rerank_weight: float = field(default_factory=lambda: _env_float("TECHJAM_RERANK_WEIGHT", 0.5))

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) or None

    def route_weights(self, route: str) -> dict:
        return self.w_browsing if route == "browsing" else self.w_buying


load_dotenv()
CONFIG = Config()
