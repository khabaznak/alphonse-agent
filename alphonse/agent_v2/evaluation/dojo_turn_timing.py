"""Monotonic response timing for the single-owner Dojo fixtures."""
from __future__ import annotations

import time


class TurnTiming:
    """Measure router wall time, including local provider setup and retries."""

    def __init__(self):
        self.origin = time.monotonic()
        self.intervals = []

    def elapsed(self):
        return time.monotonic() - self.origin

    def record(self, start, review):
        end = self.elapsed()
        self.intervals.append((start, end, review))
        return dict(router_start_s=start, router_end_s=end, router_seconds=end - start,
                    review=review)

    def response(self, start, end):
        """Exclude scheduled waits and count overlapping router time only once."""
        router = scope = 0.0
        cursor = scope_cursor = start
        for left, right, review in sorted(self.intervals, key=lambda interval: interval[0]):
            right = min(right, end)
            router += max(0.0, right - max(cursor, left))
            cursor = max(cursor, right)
            if review == 'schedule_scope':
                scope += max(0.0, right - max(scope_cursor, left))
                scope_cursor = max(scope_cursor, right)
        return dict(response_seconds=end - start, router_seconds=router,
                    scope_review_seconds=scope, outside_router_seconds=end - start - router)
