import threading
from datetime import date


class DailyLimiter:
    """
    Counts actions (questions, uploads) per visitor (IP address) and in
    total, per calendar day.

    It lives in server memory and is shared by every browser session, so
    refreshing the page does not reset it. A server restart does, which is
    why a hard monthly spend cap in the OpenAI dashboard is still needed.
    """

    def __init__(self, per_visitor, total, noun="questions"):
        self.per_visitor = per_visitor
        self.total = total
        self.noun = noun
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
        Record one action for this visitor. Returns None if allowed,
        or a message explaining why it is refused.
        """
        with self._lock:
            self._reset_if_new_day()
            if self._total_count >= self.total:
                return f"The demo has reached its daily limit for {self.noun}. Please come back tomorrow."
            if self._counts.get(visitor_id, 0) >= self.per_visitor:
                return (
                    f"You have reached the daily limit for {self.noun} "
                    f"({self.per_visitor} per day). Please come back tomorrow."
                )
            self._counts[visitor_id] = self._counts.get(visitor_id, 0) + 1
            self._total_count += 1
            return None

    def refund(self, visitor_id):
        """Give one action back, e.g. when an upload failed through no fault of the user."""
        with self._lock:
            self._reset_if_new_day()
            if self._counts.get(visitor_id, 0) > 0:
                self._counts[visitor_id] -= 1
                self._total_count -= 1

    def remaining(self, visitor_id):
        with self._lock:
            self._reset_if_new_day()
            return max(0, self.per_visitor - self._counts.get(visitor_id, 0))


# Streamlit re-runs the app script for every session, but imported modules are
# loaded once per server process, so these objects are shared by all visitors.
_shared = {}
_shared_lock = threading.Lock()


def shared_limiter(name, per_visitor, total, noun=None):
    """The single server-wide limiter called `name` (created on first use)."""
    with _shared_lock:
        if name not in _shared:
            _shared[name] = DailyLimiter(per_visitor, total, noun or name)
        return _shared[name]
