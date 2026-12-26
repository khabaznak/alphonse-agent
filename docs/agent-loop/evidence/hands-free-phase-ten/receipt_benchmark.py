"""Reproduce the Tester's two synthetic chat histories. Run with pytest -s."""
from datetime import datetime, timedelta, timezone
from statistics import median
from time import perf_counter
from zoneinfo import ZoneInfo

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import (
    deliver_due_reminders, planning_checks_locked,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import create_schedule_origin_locked
from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER, ScheduledTaskStore
from alphonse.agent_v2.users import V2UserStore
from test_owner_reminder_fallback import ask, view
from test_owner_telegram_handoff import (
    ready, stage_telegram_reply, dispatch_telegram_reply, finalize_telegram_reply,
)


@pytest.mark.parametrize('layout', ['grouped', 'interleaved'])
@pytest.mark.parametrize('count', [100, 1000])
def test_history(ready, count, layout):
    queue, atomic, context = ready
    user = atomic.task.user
    V2UserStore(queue.db_path).set_timezone('UTC', user)
    stage_telegram_reply(atomic, context)
    assert dispatch_telegram_reply(atomic, context, send=lambda **_: '73') == 'provider_accepted'
    finalize_telegram_reply(atomic, context)
    store = ScheduledTaskStore(queue.db_path)
    base = (datetime.now(timezone.utc) + timedelta(minutes=1)).replace(microsecond=0)
    sends = []

    def send(**kwargs):
        sends.append(kwargs['text'])
        return str(2080 + len(sends))

    def dispatch(now):
        queue._owner_schedule_clock = lambda: now
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                              send=send, stopping=lambda: False)

    for index in range(count):
        task = ask(queue, user, 1000 + index)
        due = base + timedelta(seconds=index)
        with queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = store.create_task(
                owner_user_id=user, name='Room', prompt=task.goal, schedule_kind='once', run_at=due.isoformat(),
                delivery_mode='direct', job_kind=OWNER_TELEGRAM_REMINDER, payload={'message': f'room-marker-{index}'},
                idempotency_key='owner-schedule:' + task.message_id, connection=conn)
            create_schedule_origin_locked(conn, task, row)
        if layout == 'interleaved':
            dispatch(due + timedelta(seconds=1))
    if layout == 'grouped':
        dispatch(base + timedelta(seconds=count + 5))
    assert sorted(sends) == sorted(f'room-marker-{i}' for i in range(count))
    task = ask(queue, user, 2000)

    for mode in ('stamped', 'legacy'):
        if mode == 'legacy':
            with queue._connect() as conn:
                changed = conn.execute("""UPDATE v2_owner_telegram_replies
                    SET scheduled_due_at=NULL, acceptance_observed_at=NULL WHERE scheduled_due_at IS NOT NULL""")
                assert changed.rowcount == count
        samples = {'turn': [], 'read': [], 'target': []}
        for _ in range(8):
            for path, values in samples.items():
                start = perf_counter()
                if path == 'target':
                    with queue._connect() as conn:
                        conn.execute('BEGIN')
                        facts = planning_checks_locked(conn, task, queue._owner_schedule_clock(), ZoneInfo('UTC'),
                                                       schedule_read=True, target=base)
                else:
                    facts = view(queue, task, schedule_read=path == 'read')
                values.append(1000 * (perf_counter() - start))
                if path == 'target':
                    key = 'accepted_due_local' if layout == 'grouped' else 'earlier_accepted_due_local'
                    assert facts[key] == [base.isoformat()]
                else:
                    assert len(facts['accepted_due_local']) == (100 if layout == 'grouped' else 1)
        for path, values in samples.items():
            print(layout, mode, count, path, 'median ms', round(median(values), 2))
