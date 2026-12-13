import threading
from datetime import date


class DailyQuestionLimiter:
    """
    Counts questions per visitor (IP address) and in total, per calendar day.

    It lives in server memory and is shared by every browser session, so
    refreshing the page does not reset it. A server restart does, which is
    why a hard monthly spend cap in the OpenAI dashboard is still needed.
    """

    def __init__(self, per_visitor, total):
        self.per_visitor = per_visitor
        self.total = total
        self._lock = threading.Lock()  # Streamlit sessions run in parallel threads
        self._day = None
        self._counts = {}
        self._total_count = 0

    def _reset_if_new_day(self):
        today = date.today()
        if self._day != today:
            self._day = today
            self._counts = {}
            self._total_count = 0

    def try_consume(self, visitor_id):
        """
        Record one question for this visitor. Returns None if allowed,
        or a message explaining why the question is refused.
        """
        with self._lock:
            self._reset_if_new_day()
            if self._total_count >= self.total:
                return "The demo has reached its daily question limit. Please come back tomorrow."
            if self._counts.get(visitor_id, 0) >= self.per_visitor:
                return (
                    f"You have reached the limit of {self.per_visitor} questions per day. "
                    "Please come back tomorrow."
                )
            self._counts[visitor_id] = self._counts.get(visitor_id, 0) + 1
            self._total_count += 1
            return None

    def remaining(self, visitor_id):
        with self._lock:
            self._reset_if_new_day()
            return max(0, self.per_visitor - self._counts.get(visitor_id, 0))


# Streamlit re-runs the app script for every session, but imported modules are
# loaded once per server process, so this object is shared by all visitors.
_shared = None
_shared_lock = threading.Lock()


def shared_limiter(per_visitor, total):
    """The single server-wide limiter (created on first use)."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = DailyQuestionLimiter(per_visitor, total)
        return _shared
