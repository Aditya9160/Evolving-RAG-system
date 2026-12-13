from dataclasses import dataclass

from config import CHAT_MODEL, EMBEDDING_MODEL, CHAT_PRICES, EMBEDDING_PRICES


@dataclass
class Usage:
    """Token counts and estimated cost (USD) for one or more model calls."""
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0

    def __add__(self, other):
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cost + other.cost,
        )


def estimate_cost(model, input_tokens, output_tokens):
    """
    Cost in USD for one chat call. Raises KeyError if the model has no
    price in config.CHAT_PRICES, so a missing price is never silently $0.
    """
    price = CHAT_PRICES[model]
    return (
        input_tokens * price["input"] + output_tokens * price["output"]
    ) / 1_000_000


def message_text(message):
    """Plain text of a chat model reply (what StrOutputParser used to return)."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "") if isinstance(part, dict) else str(part)
        for part in content
    )


def usage_from_message(message, model=CHAT_MODEL):
    """Read token usage off a chat model reply and price it."""
    meta = getattr(message, "usage_metadata", None) or {}
    input_tokens = meta.get("input_tokens", 0)
    output_tokens = meta.get("output_tokens", 0)  # includes reasoning tokens
    return Usage(
        input_tokens,
        output_tokens,
        estimate_cost(model, input_tokens, output_tokens),
    )


def estimate_embedding_cost(chunks, model=EMBEDDING_MODEL):
    """
    One-time indexing cost. Counts tokens with tiktoken, so it is an
    estimate (OpenAI bills its own count). Returns (tokens, cost in USD).
    """
    tokens = sum(count_embedding_tokens(chunk.page_content) for chunk in chunks)
    return tokens, tokens * EMBEDDING_PRICES[model] / 1_000_000


def count_embedding_tokens(text):
    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")  # used by text-embedding-3-*
    return len(encoding.encode(text))


def query_embedding_cost(query, model=EMBEDDING_MODEL):
    """Cost in USD of embedding one search query (vector search does this per question)."""
    return count_embedding_tokens(query) * EMBEDDING_PRICES[model] / 1_000_000


def format_cost(cost):
    """Dollar amount for users; tiny non-zero costs don't show as $0.00000."""
    if 0 < cost < 0.00001:
        return "< $0.00001"
    return f"${cost:.5f}"


def format_usage(usage):
    return (
        f"${usage.cost:.5f} "
        f"({usage.input_tokens:,} in / {usage.output_tokens:,} out tokens)"
    )
