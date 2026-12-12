"""Dream scheduling on a disposable clock, without any model or household data."""
import threading
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from alphonse.agent_v2.dream_schedule import DreamWorker, due, eligible, validate

SETTINGS = dict(enabled=True, revision=0, windowed=True, idle=True,
                start="22:00", end="06:00", scopes=[dict(frequency="daily", days=1)])
POLICY = dict(SETTINGS, timezone="America/Mexico_City")
ACTIVE = datetime(2024, 1, 1, tzinfo=UTC)


def test_three_distinct_pairs_independent_of_frequency():
    original = dict(SETTINGS, scopes=[dict(frequency="weekly", days=d) for d in (1, 30, 365)])
    clean = validate(original)
    original["scopes"][0]["days"] = 90
    assert clean["scopes"][0]["days"] == 1
    assert not validate(dict(SETTINGS, scopes=[], enabled=False))["enabled"]


@pytest.mark.parametrize("override", [
    {"enabled": 1}, {"revision": True}, {"revision": -1}, {"idle": "false"},
    {"timezone": "UTC"}, {"windowed": None}, {"start": "6:00"}, {"end": "24:00"},
    {"end": "22:00"}, {"scopes": []}, {"scopes": [None]}, {"scopes": SETTINGS["scopes"] * 2},
    {"scopes": [dict(frequency="weekly", days=d) for d in (1, 7, 30, 365)]},
    {"scopes": [dict(frequency="never", days=7)]},
    {"scopes": [dict(frequency="daily", days=True)]},
    {"scopes": [dict(frequency="weekly", days=8)]},
    {"scopes": [dict(frequency="weekly", days=7, owner="other")]},
])
def test_invalid_policy(override):
    with pytest.raises(ValueError, match="dream_settings_invalid"):
        validate({**SETTINGS, **override})


@pytest.mark.parametrize("frequency,expected", [
    ("daily", "2026-12-14"), ("weekly", "2026-12-14"), ("monthly", "2026-12-01"),
    ("quarterly", "2026-10-01"), ("yearly", "2026-01-01"),
])
def test_latest_occurrence_after_long_downtime(frequency, expected):
    local = ZoneInfo(POLICY["timezone"])
    now = datetime(2026, 12, 15, 5, 59, tzinfo=local)
    occurrence = due(POLICY, frequency, ACTIVE, now)
    assert occurrence.tzinfo is UTC
    assert occurrence == datetime.fromisoformat(expected).replace(hour=22, tzinfo=local)
    assert due(POLICY, frequency, occurrence, now) == occurrence
    assert due(POLICY, frequency, occurrence + timedelta(microseconds=1), now) is None


@pytest.mark.parametrize("frequency,previous", [
    ("daily", "2025-12-31"), ("weekly", "2025-12-29"), ("monthly", "2025-12-01"),
    ("quarterly", "2025-10-01"), ("yearly", "2025-01-01"),
])
def test_before_opening_uses_previous_period(frequency, previous):
    now = datetime(2026, 1, 1, 21, 59, tzinfo=UTC)
    assert due(dict(POLICY, timezone="UTC"), frequency, ACTIVE, now) == datetime.fromisoformat(previous + "T22:00Z")


def test_local_midnight_without_window_and_gate_combinations():
    midnight = datetime(2026, 12, 14, 6, tzinfo=UTC)
    no_window = dict(POLICY, windowed=False)
    assert due(no_window, "weekly", ACTIVE, midnight) == midnight
    assert not eligible(no_window, midnight, idle=False)
    assert eligible(no_window, midnight, idle=True)
    assert eligible(dict(no_window, idle=False), midnight, idle=False)
    assert not eligible(dict(no_window, enabled=False), midnight, idle=True)
    assert due(dict(no_window, enabled=False), "weekly", ACTIVE, midnight) is None
    opening = midnight - timedelta(hours=2)
    assert not eligible(POLICY, opening - timedelta(seconds=1), idle=True)
    assert eligible(POLICY, opening, idle=True)
    assert not eligible(POLICY, opening, idle=False)
    assert eligible(dict(POLICY, idle=False), opening, idle=False)
    assert eligible(POLICY, midnight + timedelta(hours=5, minutes=59), idle=True)
    assert not eligible(POLICY, midnight + timedelta(hours=6), idle=True)


def test_missing_minute_advances_to_first_real_local_minute():
    policy = dict(POLICY, timezone="America/New_York", start="02:30")
    opening = datetime(2026, 3, 8, 7, tzinfo=UTC)  # 03:00 EDT
    assert not eligible(policy, opening - timedelta(seconds=1), idle=True)
    assert eligible(policy, opening, idle=True)
    assert due(policy, "daily", ACTIVE, opening) == opening


def test_repeated_hour_has_one_occurrence_id():
    policy = dict(POLICY, timezone="America/New_York", start="01:30")
    first = datetime(2026, 11, 1, 5, 30, tzinfo=UTC)
    second = first + timedelta(hours=1)
    assert due(policy, "daily", ACTIVE, first) == due(policy, "daily", ACTIVE, second) == first
    assert due(policy, "daily", first + timedelta(minutes=1), second) is None


def test_worker_retries_without_logging_private_details_and_stops(caplog):
    complete = threading.Event()
    threads = []

    def tick():
        threads.append(threading.current_thread())
        if len(threads) == 1:
            raise ValueError("private excerpt")
        worker.stop()
        complete.set()

    worker = DreamWorker(tick, poll_interval_sec=0.01)
    worker.start()
    try:
        assert complete.wait(timeout=2)
    finally:
        worker.stop()
    assert worker.stopped
    assert len(threads) == 2 and threads[0] is threads[1] and threads[0] is not threading.current_thread()
    assert "ValueError" in caplog.text and "private excerpt" not in caplog.text


def test_worker_allows_daemon_to_observe_quiescence():
    entered = threading.Event()
    release = threading.Event()

    def tick():
        entered.set()
        release.wait(timeout=2)

    worker = DreamWorker(tick)
    assert not worker.is_alive()
    worker.join()
    worker.start()
    try:
        assert entered.wait(timeout=2)
        worker.join(timeout=0)
        assert worker.is_alive()
    finally:
        release.set()
        worker.stop()
    worker.join()
    assert not worker.is_alive()
