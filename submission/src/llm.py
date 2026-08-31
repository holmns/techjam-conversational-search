"""LLM stages: constraint extraction, candidate reranking, and message writing.

All three are *gated*. The deterministic core already resolves most turns, and a
model call that cannot change the answer is pure cost and latency. So:

- extraction runs only when the template parser recovered nothing from a turn
  that plainly carried content (the paraphrase case);
- reranking runs only when hard evidence leaves a genuine tie at the top, and it
  is allowed to reorder that tier only -- never to promote a document the
  constraint evidence ruled out;
- message writing never touches ranking at all.

Each returns None on any failure and the caller falls back to deterministic
behaviour, so an API outage degrades quality rather than breaking a session.
"""
from __future__ import annotations

from .catalog import Catalog
from .config import Config
from .dialogue import nlu
from .dialogue.slots import SlotState
from .openrouter import OpenRouterClient

INTERPRET_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "enum": list(nlu.INTENTS),
            "description": "The single speech act this turn performs.",
        },
        "category": {
            "type": "string",
            "description": "Short product-category noun phrase (e.g. 'running shoes'), or empty string if none is stated.",
        },
        "constraints": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The requirement, close to the customer's own words."},
                    "attribute": {
                        "type": "string",
                        "enum": ["category", "material", "color", "size", "style",
                                 "brand", "budget", "feature", "use_case"],
                    },
                    "avoid": {"type": "boolean", "description": "True when the customer is ruling this OUT."},
                    "replace": {"type": "boolean", "description": "True when this supersedes an earlier statement about the same attribute."},
                },
                "required": ["text", "attribute", "avoid", "replace"],
                "additionalProperties": False,
            },
        },
        "wants_specific_question": {
            "type": "boolean",
            "description": "True when the customer asks to be asked pointed/specific questions.",
        },
        "customer_is_done": {
            "type": "boolean",
            "description": "True when the customer signals the conversation has everything it will get ('that's all', 'nothing else', 'just show me the results').",
        },
    },
    "required": ["intent", "category", "constraints", "wants_specific_question",
                 "customer_is_done"],
    "additionalProperties": False,
}

INTERPRET_SYSTEM = (
    "You interpret one customer turn in a product-search conversation. Classify the "
    "speech act and extract product requirements.\n"
    "Intents:\n"
    "- constraint: states one or more new product requirements.\n"
    "- revision: replaces something said earlier (cues: 'instead', 'actually', "
    "'make it', 'go for', 'switch to'). Mark the superseding items replace=true.\n"
    "- negation: only rules things out ('not leather', 'no logos'). Mark those avoid=true.\n"
    "- no_preference: the customer has nothing to add or defers to the assistant.\n"
    "- meta: talks about the conversation itself ('ask me but be specific', "
    "'what do you need to know'), stating no product requirement.\n"
    "- chitchat: greeting, thanks, filler.\n"
    "Rules: never invent requirements; instructions about how to run the conversation "
    "are NOT product requirements; a turn may mix acts (extract constraints even from "
    "a meta or negation turn and pick the dominant intent); keep constraint text short "
    "and concrete; set customer_is_done only when the customer clearly wants no more "
    "questions ('that's all', 'just show me what you have')."
)

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "constraints": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Verbatim product requirements the customer stated.",
        },
        "category": {"type": "string", "description": "Product category, or empty string."},
    },
    "required": ["constraints", "category"],
    "additionalProperties": False,
}

RERANK_SCHEMA = {
    "type": "object",
    "properties": {
        "order": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Candidate numbers, best match first.",
        }
    },
    "required": ["order"],
    "additionalProperties": False,
}

MESSAGE_SCHEMA = {
    "type": "object",
    "properties": {"message": {"type": "string"}},
    "required": ["message"],
    "additionalProperties": False,
}

EXTRACT_SYSTEM = (
    "You extract shopping requirements from a customer message. "
    "Copy requirement phrases exactly as written; do not paraphrase, invent, or "
    "generalise. Return an empty list if the message states no requirement."
)

# Measured: a reranker told only to judge semantic fit moved the true target
# *down* three times as often as up. The candidates in a tied tier already
# satisfy every stated constraint, so semantic fit no longer discriminates --
# what does is that real shoppers buy mainstream, heavily-reviewed products.
# The prompt now says so explicitly, and the caller blends rather than replaces.
RERANK_SYSTEM = (
    "You rank candidate products for a shopper. Every candidate already matches "
    "every stated requirement, so do not re-check the constraints. Discriminate "
    "on which product a real shopper most plausibly bought: strongly prefer "
    "mainstream, widely-reviewed items (the review count is in parentheses) and "
    "well-known brands, and demote niche or oddly-specific listings. Only let a "
    "clear mismatch with the conversation outweigh popularity. Return every "
    "candidate number exactly once, best first."
)

MESSAGE_SYSTEM = (
    "You are a concise, warm shopping assistant. Write ONE short sentence to the "
    "customer: at most 18 words, no greeting, no lists, no emoji. If asked to "
    "request an attribute, ask for exactly that attribute in natural language."
)


class LLMStages:
    def __init__(self, catalog: Catalog, client: OpenRouterClient, config: Config) -> None:
        self.catalog = catalog
        self.client = client
        self.config = config
        self._message_cache: dict[tuple, str] = {}

    @property
    def enabled(self) -> bool:
        return self.client.available

    # -------------------------------------------------------- interpretation
    def interpret(self, message: str, state: SlotState,
                  last_asked: str | None = None) -> nlu.Interpretation | None:
        """Classify a free-form turn and extract typed constraints.

        Runs only for turns the template parser could not read, so on simulator
        traffic it never fires. Returns None on any failure; the caller then
        falls back to `nlu.interpret_rules`, so a dead API key degrades the
        agent to deterministic natural-language handling rather than breaking.
        """
        if not self.enabled or not self.config.use_llm_interpret:
            return None
        known = state.constraint_text() or "(none yet)"
        context = (
            f"Product area so far: {state.category or 'unknown'}\n"
            f"Requirements gathered so far: {known}\n"
            f"Assistant's previous question was about: {last_asked or '(none)'}\n\n"
            f"Customer turn:\n{(message or '')[:1200]}"
        )
        result = self.client.chat_json(
            INTERPRET_SYSTEM, context, INTERPRET_SCHEMA, max_tokens=400,
        )
        if not result:
            return None
        return nlu.from_llm_payload(result)

    # ------------------------------------------------------------ extraction
    def extract(self, message: str) -> tuple[list[str], str | None]:
        """Recover constraints from a turn the template parser could not read."""
        if not self.enabled or not self.config.use_llm_extract:
            return [], None
        result = self.client.chat_json(
            EXTRACT_SYSTEM,
            f"Customer message:\n{message[:1200]}",
            EXTRACT_SCHEMA,
            max_tokens=300,
        )
        if not result:
            return [], None
        constraints = [
            str(value).strip()
            for value in (result.get("constraints") or [])
            if str(value).strip()
        ][:6]
        category = (result.get("category") or "").strip().lower() or None
        return constraints, category

    # -------------------------------------------------------------- reranking
    def rerank(self, state: SlotState, docs: list[int], ambiguity: int) -> list[int] | None:
        """Reorder a tied top tier. Returns None when the call is not worth making."""
        if not self.enabled or not self.config.use_llm_rerank:
            return None
        # A resolved pool needs no help; a hopelessly wide one cannot be fixed by
        # reading twelve titles, and the popularity prior already handles it.
        if ambiguity < 2 or ambiguity > self.config.rerank_max_ambiguity:
            return None
        window = docs[: self.config.rerank_pool]
        if len(window) < 2:
            return None

        lines = [f"{position}. {self.catalog.describe(doc)}" for position, doc in enumerate(window)]
        requirements = state.constraint_text() or "(none stated yet)"
        profile = ", ".join(state.profile_terms) or "(none)"
        user = (
            f"Shopper is looking for: {state.category or 'unspecified'}\n"
            f"Stated requirements: {requirements}\n"
            f"Prior preferences: {profile}\n\n"
            f"Candidates:\n" + "\n".join(lines) + "\n\n"
            f"Return all {len(window)} candidate numbers, best match first."
        )
        result = self.client.chat_json(RERANK_SYSTEM, user, RERANK_SCHEMA, max_tokens=200)
        if not result:
            return None
        order = result.get("order")
        if not isinstance(order, list):
            return None

        seen: set[int] = set()
        llm_order: list[int] = []
        for value in order:
            if not isinstance(value, int) or not 0 <= value < len(window) or value in seen:
                continue
            seen.add(value)
            llm_order.append(window[value])
        if not llm_order:
            return None
        llm_order.extend(doc for doc in window if doc not in set(llm_order))

        # Reciprocal-rank fusion, weighted so the retrieval order dominates. The
        # model is advisory: it can lift a candidate a few places when it sees
        # something the priors missed, but it cannot overturn a ranking that the
        # constraint and popularity evidence already agree on.
        k = 10.0
        blended: dict[int, float] = {}
        for position, doc in enumerate(window):
            blended[doc] = 1.0 / (k + position)
        for position, doc in enumerate(llm_order):
            blended[doc] = blended.get(doc, 0.0) + self.config.rerank_weight / (k + position)
        fused = sorted(window, key=lambda doc: -blended[doc])
        return fused + docs[len(window) :]

    # ---------------------------------------------------------------- message
    def message(self, attribute: str | None, state: SlotState, count: int) -> str | None:
        """Write the customer-facing line. Never affects scoring."""
        if not self.enabled or not self.config.use_llm_message:
            return None
        # Keyed on how much the agent knows, so the line advances with the
        # conversation instead of repeating verbatim every turn.
        key = (attribute, state.category, len(state.slots), count > 0)
        cached = self._message_cache.get(key)
        if cached is not None:
            return cached
        if attribute:
            task = f"Ask the customer about their preferred {attribute.replace('_', ' ')}."
            if attribute == "other":
                task = "Ask the customer, openly, what matters most to them in this product."
        else:
            task = "Tell the customer these are your best matches, in one sentence."
        user = (
            f"Product area: {state.category or 'unspecified'}\n"
            f"Known requirements: {state.constraint_text() or '(none yet)'}\n"
            f"Task: {task}"
        )
        result = self.client.chat_json(MESSAGE_SYSTEM, user, MESSAGE_SCHEMA, max_tokens=80)
        if not result:
            return None
        text = str(result.get("message") or "").strip()
        if not text:
            return None
        self._message_cache[key] = text
        return text
