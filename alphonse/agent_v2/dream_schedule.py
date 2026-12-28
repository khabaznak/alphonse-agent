"""Calendar rules for owner-approved background reviews.

An occurrence is a UTC instant, independent of when work can actually start.
The caller persists completion against that instant and the scope revision.
"""
from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

_FREQUENCIES = ("daily", "weekly", "monthly", "quarterly", "yearly")
_FLAGS = ("enabled", "windowed", "idle")
_CLOCK = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")
_LOG = logging.getLogger(__name__)


INTEGRATIONS = frozenset({'gmail', 'calendar', 'outlook', 'home_assistant'})


def validate(params: dict) -> dict:
    """Accept only client-editable policy fields and the expected revision."""
    if (not isinstance(params, dict)
            or set(params) - {"commitments"} != {*_FLAGS, "revision", "scopes", "start", "end"}
            or type(params.get("commitments", False)) is not bool
            or any(type(params[key]) is not bool for key in _FLAGS)
            or type(params["revision"]) is not int or params["revision"] < 0
            or any(not isinstance(params[key], str) or not _CLOCK.fullmatch(params[key])
                   for key in ("start", "end"))
            or (params["windowed"] and params["start"] == params["end"])
            or not isinstance(params["scopes"], list) or len(params["scopes"]) > 3
            or (params["enabled"] and not params["scopes"])):
        raise ValueError("dream_settings_invalid")
    scopes = []
    for scope in params["scopes"]:
        if (not isinstance(scope, dict) or set(scope) - {"integrations", "google_reasoning"} != {"frequency", "days"}
                or scope["frequency"] not in _FREQUENCIES or type(scope["days"]) is not int
                or scope["days"] not in (1, 7, 30, 90, 365) or any(
                    (old["frequency"], old["days"]) == (scope["frequency"], scope["days"]) for old in scopes)):
            raise ValueError("dream_settings_invalid")
        bindings = scope.get("integrations", {})
        if (not isinstance(bindings, dict) or not bindings.keys() <= INTEGRATIONS
                or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
                       for v in bindings.values())):
            raise ValueError("dream_settings_invalid")
        clean = dict(frequency=scope["frequency"], days=scope["days"])
        if "google_reasoning" in scope:
            if scope["google_reasoning"] is not True or not bindings.keys() & {"gmail", "calendar"}:
                raise ValueError("dream_settings_invalid")
            if params["enabled"]:
                clean["google_reasoning"] = True
        if params["enabled"] and bindings:
            clean["integrations"] = bindings.copy()
        scopes.append(clean)
    return {**params, "scopes": scopes}


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("dream_timezone_required")
    return value.astimezone(UTC)


def _anchor(day: date, frequency: str) -> date:
    if frequency == "daily":
        return day
    if frequency == "weekly":
        return day - timedelta(days=day.weekday())
    if frequency == "monthly":
        return day.replace(day=1)
    if frequency == "quarterly":
        return date(day.year, 1 + 3 * ((day.month - 1) // 3), 1)
    if frequency == "yearly":
        return date(day.year, 1, 1)
    raise ValueError("dream_frequency_invalid")


def _opening(day: date, clock: time, zone: ZoneInfo) -> datetime:
    # fold=0 selects the first occurrence of a repeated minute. A missing
    # minute fails the round trip. Find the start of valid local time again
    # rather than adding the length of the gap to the desired wall time.
    wall = datetime.combine(day, clock)
    while True:
        instant = wall.replace(tzinfo=zone, fold=0).astimezone(UTC)
        if instant.astimezone(zone).replace(tzinfo=None) == wall:
            return instant
        wall += timedelta(minutes=1)


def due(policy: dict, frequency: str, activated: datetime, now: datetime) -> datetime | None:
    """Coalesce missed dates to the latest occurrence since activation."""
    if not policy["enabled"]:
        return None
    current = _utc(now)
    zone = ZoneInfo(policy["timezone"])
    clock = time.fromisoformat(policy["start"]) if policy["windowed"] else time.min
    day = _anchor(current.astimezone(zone).date(), frequency)
    instant = _opening(day, clock, zone)
    if instant > current:
        day = _anchor(day - timedelta(days=1), frequency)
        instant = _opening(day, clock, zone)
    return instant if _utc(activated) <= instant <= current else None


def eligible(policy: dict, now: datetime, idle: bool) -> bool:
    """Check current permission independently of whether a review is due."""
    if not policy["enabled"] or (policy["idle"] and not idle):
        return False
    if not policy["windowed"]:
        return True
    local = _utc(now).astimezone(ZoneInfo(policy["timezone"])).time()
    start, end = time.fromisoformat(policy["start"]), time.fromisoformat(policy["end"])
    if start < end:
        return start <= local < end
    return local >= start or local < end


class DreamWorker:
    """Serial background polling, separate from interactive and reminder work.

    The tick callback owns foreground checks and checks stopped before effects.
    Wait after each tick so a long review never creates a queue of retries.
    """

    def __init__(self, tick: Callable[[], None], *, poll_interval_sec: float = 30.0):
        if poll_interval_sec <= 0:
            raise ValueError("dream_poll_interval_invalid")
        self._tick = tick
        self._interval = poll_interval_sec
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="alphonse-dream", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
        self.join(timeout=5)

    def is_alive(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: float | None = None) -> None:
        with self._lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def _run(self) -> None:
        while not self.stopped:
            try:
                self._tick()
            except Exception as exc:
                # Provider errors can contain private excerpts.
                _LOG.warning("Dream review tick failed (%s)", type(exc).__name__)
            self._stop.wait(self._interval)
