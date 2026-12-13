import pytest
from langchain_core.messages import AIMessage

from config import CHAT_MODEL, CHAT_PRICES
from utils.cost import Usage, estimate_cost, format_usage, message_text, usage_from_message


def test_estimate_cost_uses_price_per_million_tokens():
    price = CHAT_PRICES[CHAT_MODEL]
    cost = estimate_cost(CHAT_MODEL, 1_000_000, 1_000_000)
    assert cost == pytest.approx(price["input"] + price["output"])


def test_unknown_model_raises_instead_of_costing_zero():
    with pytest.raises(KeyError):
        estimate_cost("no-such-model", 10, 10)


def test_usage_from_message_reads_tokens_and_prices_them():
    message = AIMessage(
        content="hi",
        usage_metadata={"input_tokens": 2000, "output_tokens": 500, "total_tokens": 2500},
    )
    usage = usage_from_message(message)
    assert (usage.input_tokens, usage.output_tokens) == (2000, 500)
    assert usage.cost == pytest.approx(estimate_cost(CHAT_MODEL, 2000, 500))


def test_message_without_usage_counts_as_zero():
    assert usage_from_message(AIMessage(content="hi")) == Usage(0, 0, 0.0)


def test_usage_adds_up():
    total = Usage(1, 2, 0.5) + Usage(3, 4, 0.25)
    assert total == Usage(4, 6, 0.75)
    assert format_usage(total) == "$0.75000 (4 in / 6 out tokens)"


def test_message_text_joins_content_parts():
    message = AIMessage(content=[{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}])
    assert message_text(message) == "Hello world"


def test_format_cost_shows_tiny_amounts_as_less_than():
    from utils.cost import format_cost
    assert format_cost(0.00004) == "$0.00004"
    assert format_cost(0.000001) == "< $0.00001"
    assert format_cost(0) == "$0.00000"


def test_query_embedding_cost_is_tokens_times_price():
    from config import EMBEDDING_MODEL, EMBEDDING_PRICES
    from utils.cost import count_embedding_tokens, query_embedding_cost
    query = "How long does the battery last?"
    expected = count_embedding_tokens(query) * EMBEDDING_PRICES[EMBEDDING_MODEL] / 1_000_000
    assert query_embedding_cost(query) == pytest.approx(expected)
    assert query_embedding_cost(query) > 0
