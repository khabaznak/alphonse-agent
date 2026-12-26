"""Exercise relative waits across receipt, scope review and worker dispatch."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop.owner_clock import (
    WAIT_REVIEW, planning_time_locked, timing_guidance, wait_respected,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import review_owner_proposal
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import _due_reply_locked
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import ActionRejected
from alphonse.agent_v2.users import V2UserStore
from test_owner_reminder_timing import followup, pending
from test_owner_telegram_handoff import ready


def _receive(monkeypatch, queue, owner, received, text='Wait one minute.'):
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_ingress

    class ReceiptClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return received.astimezone(tz)

    monkeypatch.setattr(owner_telegram_ingress, 'datetime', ReceiptClock)
    return followup(queue, owner, text)


@pytest.mark.parametrize('fraction', [0, 1, 912049, 999999])
def test_wait_origin_rounds_up_across_dst_and_survives_a_later_review(ready, monkeypatch, fraction):
    queue, atomic, _ = ready
    V2UserStore(queue.db_path).set_timezone('America/New_York', atomic.task.user)
    received = datetime(2026, 3, 8, 6, 59, 59, fraction, tzinfo=timezone.utc)
    sampled = received + timedelta(seconds=7)
    earliest = received + timedelta(minutes=1)
    task = _receive(monkeypatch, queue, atomic.task.user, received)
    with queue._connect() as conn:
        conn.execute('BEGIN')
        facts = planning_time_locked(conn, task, sampled, telegram=True)
        clock = facts['owner_time']
        assert datetime.fromisoformat(clock['received_local']) == received
        assert datetime.fromisoformat(clock['sampled_local']) == sampled
        assert clock['wait_from_local'] == ('2026-03-08T03:00:00-04:00' if fraction else
                                            '2026-03-08T01:59:59-05:00')
        assert clock['wait_from_local'] in timing_guidance(facts)
        for offset in (-1, 0, 1):
            due = earliest + timedelta(microseconds=offset)
            later = planning_time_locked(conn, task, sampled + timedelta(seconds=13),
                                         proposed_run_at=due.isoformat())['owner_time']
            assert later['wait_from_local'] == clock['wait_from_local']
            assert wait_respected(later, 60) is (offset >= 0)


@pytest.mark.parametrize('operation', ['create', 'revise'])
@pytest.mark.parametrize('seconds', [60, None], ids=['minimum-minute', 'absolute-time'])
def test_review_cannot_approve_short_wait_or_shift_absolute_time(ready, monkeypatch, operation, seconds):
    queue, source, _ = ready
    received = datetime(2026, 12, 26, 15, 4, 20, 912049, tzinfo=timezone.utc)
    due = '2026-12-26T09:05:20-06:00'
    text = 'Check at 09:05:20 Mexico City time.' if seconds is None else 'En un minuto revisa el proyector.'
    task = _receive(monkeypatch, queue, source.task.user, received, text)
    with queue._connect() as conn:
        conn.execute('BEGIN')
        evidence = planning_time_locked(conn, task, received + timedelta(seconds=12),
                                        proposed_run_at=due)
    assert evidence['owner_time']['proposed_delay_seconds'] == 59.087951
    evidence['owner_request'] = task.goal
    evidence['proposed_action'] = {'operation': operation, 'run_at': due, 'reminder': {'message': 'Check'}}
    review = dict(supported=True, wording_ok=True, minimum_delay_seconds=seconds)
    if operation == 'create':
        evidence['effective_cadence'] = review['requested_cadence'] = 'once'
    task.task_id, task.project_id = task.message_id, ''
    atomic = Mock(task=task, steering_decision_stale=False)
    atomic.settle_model.return_value.budget.usage.return_value = {'unknown_usage': False}
    router = SimpleNamespace(default_profile=SimpleNamespace(metadata={}), generate_json=lambda _: InferenceResult(
        json_value=review, usage={'input_tokens': 100, 'output_tokens': 20}))

    def check():
        return review_owner_proposal(atomic, router=router, decision={}, fingerprint='test',
            purpose='schedule_scope', instructions=WAIT_REVIEW, evidence=evidence,
            cancelled=lambda: False, now_ms=lambda: 1)

    if seconds is None:
        assert check() is True
        assert evidence['proposed_action']['run_at'] == due
    else:
        with pytest.raises(ActionRejected, match='owner_reminder_minimum_delay'):
            check()
    assert atomic.reserve.call_count == atomic.settle_model.call_count == 1


def test_due_dispatch_respects_fractional_instant(ready):
    _, atomic, _ = ready
    due = datetime.now(timezone.utc).replace(microsecond=912049) + timedelta(minutes=1)
    record = pending(atomic.queue, atomic, due, 'Check now')
    with atomic._transaction() as conn:
        assert not _due_reply_locked(conn, record.scheduled_task_id, due - timedelta(microseconds=1))
        assert _due_reply_locked(conn, record.scheduled_task_id, due)['text'] == 'Check now'


def test_missing_receipt_cannot_establish_a_minimum_wait():
    assert not wait_respected({}, 60)
