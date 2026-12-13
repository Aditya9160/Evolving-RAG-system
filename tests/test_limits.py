from datetime import date

import utils.limits as limits
from utils.limits import DailyLimiter, shared_limiter


def test_per_visitor_limit():
    limiter = DailyLimiter(per_visitor=2, total=100)
    assert limiter.try_consume("a") is None
    assert limiter.try_consume("a") is None
    assert "daily limit" in limiter.try_consume("a")
    assert limiter.try_consume("b") is None  # other visitors are unaffected
    assert limiter.remaining("a") == 0
    assert limiter.remaining("b") == 1


def test_total_limit_across_visitors():
    limiter = DailyLimiter(per_visitor=10, total=2)
    assert limiter.try_consume("a") is None
    assert limiter.try_consume("b") is None
    assert "demo has reached" in limiter.try_consume("c")


def test_refund_gives_one_back():
    limiter = DailyLimiter(per_visitor=1, total=1, noun="PDF uploads")
    assert limiter.try_consume("a") is None
    limiter.refund("a")
    assert limiter.remaining("a") == 1
    assert limiter.try_consume("a") is None
    limiter.refund("nobody")  # refunding an unknown visitor is harmless
    assert limiter.remaining("nobody") == 1


def test_counts_reset_on_a_new_day(monkeypatch):
    class FakeDate:
        today_value = date(2026, 1, 1)

        @classmethod
        def today(cls):
            return cls.today_value

    monkeypatch.setattr(limits, "date", FakeDate)
    limiter = DailyLimiter(per_visitor=1, total=1)
    assert limiter.try_consume("a") is None
    assert limiter.try_consume("a") is not None

    FakeDate.today_value = date(2026, 1, 2)
    assert limiter.try_consume("a") is None


def test_shared_limiter_returns_the_same_object_per_name():
    first = shared_limiter("test-shared", 1, 1)
    assert shared_limiter("test-shared", 99, 99) is first
    assert shared_limiter("test-other", 1, 1) is not first
