"""Timing evidence and delivery races with a disposable private Telegram binding."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_clock import planning_time_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_cancel import cancel_schedule_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import create_schedule_origin_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_delivery import stage_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import enqueue_telegram_owner
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import _due_reply_locked, deliver_due_reminders
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import ActionRejected
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER, ScheduledTaskStore
from alphonse.agent_v2.users import V2UserStore
from test_owner_telegram_handoff import ready


def pending(queue, atomic, due, text):
    store = ScheduledTaskStore(queue.db_path)
    with atomic._transaction() as conn:
        record = store.create_task(owner_user_id=atomic.task.user, name='Check',
            prompt=atomic.task.goal, schedule_kind='once', run_at=due.isoformat(), delivery_mode='direct',
            job_kind=OWNER_TELEGRAM_REMINDER, payload={'message': text},
            idempotency_key='owner-schedule:' + atomic.task.message_id, now=due - timedelta(minutes=8),
            connection=conn)
        create_schedule_origin_locked(conn, atomic.task, record)
    return record


def followup(queue, owner, text, *, chat=123):
    update = {'update_id': 57, 'message': {'message_id': 10, 'text': text,
              'from': {'id': chat}, 'chat': {'id': chat, 'type': 'private'}}}
    mid = enqueue_telegram_owner(queue, integration_id='telegram-test', update=update)
    return SimpleNamespace(user=owner, message_id=mid, goal=text)


def cancel(conn, task, record):
    row = {'id': record.scheduled_task_id, 'name': record.name, 'prompt': record.prompt,
           'status': 'active', 'execution': 'owner_worker', 'next_run_at': record.next_run_at}
    return cancel_schedule_locked(conn, task, {'operation': 'cancel', 'scheduled_task_id': row['id'],
                                               'request_quote': task.goal},
                                  {'status': 'complete', 'schedules': [row]})


@pytest.mark.parametrize('zone', ['America/Mexico_City', 'Europe/Madrid', 'Asia/Kathmandu'])
def test_elapsed_target_preserves_receipt_after_delay_and_wake(ready, zone):
    queue, atomic, context = ready
    owner = atomic.task.user
    V2UserStore(queue.db_path).set_timezone(zone, owner)
    local = ZoneInfo(zone)
    day = datetime.now(local).date() + timedelta(days=1)
    due = datetime(day.year, day.month, day.day, 19, 47, tzinfo=local).astimezone(timezone.utc)
    pending(queue, atomic, due, 'Only check the unfinished items.')
    task = followup(queue, owner, '¿Qué falta?')
    queue = SQLiteMessageQueue(queue.db_path, experimental_claim_fencing=True)
    with queue._connect() as conn:
        conn.execute('BEGIN')
        earlier = planning_time_locked(conn, task, due - timedelta(minutes=1), telegram=True)
        later = planning_time_locked(conn, task, due + timedelta(minutes=4), telegram=True)
        desktop = planning_time_locked(conn, task, due, telegram=False)
        assert 'same_chat_checks' not in desktop
        assert earlier['owner_time']['received_local'] == later['owner_time']['received_local']
        assert not earlier['same_chat_checks'][0]['time_elapsed']
        assert later['owner_time']['sampled_local'] == due.astimezone(local).replace(minute=51).isoformat()
        assert later['owner_time']['timezone'] == zone
        assert later['same_chat_checks'] == [{'due_local': due.astimezone(local).isoformat(),
            'time_elapsed': True, 'delegated': False, 'message': 'Only check the unfinished items.',
            'delivery': 'pending'}]
        assert not later['incomplete']
    queue._owner_schedule_clock = lambda: due + timedelta(minutes=4)
    sent = []
    for _ in range(2):
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                              send=lambda **msg: sent.append(msg['text']) or '57', stopping=lambda: False)
    assert sent == ['Only check the unfinished items.']
    with queue._connect() as conn:
        assert not planning_time_locked(conn, task, queue._owner_schedule_clock(), telegram=True).get('same_chat_checks')


@pytest.mark.parametrize('case', ['other_chat', 'altered', 'withdrawn'])
def test_check_context_requires_same_chat_and_live_provenance(ready, case):
    queue, atomic, _ = ready
    owner = atomic.task.user
    now = datetime.now(timezone.utc)
    pending(queue, atomic, now + timedelta(minutes=5), 'Private task title')
    chat = 123
    if case == 'other_chat':
        chat = 456
        V2UserStore(queue.db_path).bind_address(user_id=owner, integration_id='telegram-test',
                                               provider_key='telegram', provider_user_id=str(chat))
    task = followup(queue, owner, 'What remains?', chat=chat)
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        if case == 'altered':
            conn.execute("UPDATE v2_scheduled_tasks SET payload_json='{}'")
        elif case == 'withdrawn':
            conn.execute("UPDATE v2_user_addresses SET is_active=0")
        facts = planning_time_locked(conn, task, now, telegram=True)
        assert not facts.get('same_chat_checks')
        assert 'Private task title' not in str(facts)


@pytest.mark.parametrize('stage', ['pending', 'started_unconfirmed', 'provider_accepted'])
def test_cancellation_racing_telegram_dispatch_keeps_receipt(ready, stage):
    queue, atomic, context = ready
    now = datetime.now(timezone.utc)
    record = pending(queue, atomic, now, 'Keep this wording.')
    task = followup(queue, atomic.task.user, 'Cancel the earlier check.')
    sid = record.scheduled_task_id
    queue._owner_schedule_clock = lambda: now
    sends = []
    checked = []

    def attempt_cancel(state):
        with queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            assert conn.execute('SELECT status FROM v2_owner_telegram_replies WHERE message_id=?',
                                (sid,)).fetchone()[0] == state
            if state == 'pending':
                assert cancel(conn, task, record)['status'] == 'cancelled'
            else:
                with pytest.raises(ActionRejected, match='owner_reminder_dispatch_started'):
                    cancel(conn, task, record)
                assert conn.execute('SELECT status FROM v2_scheduled_tasks WHERE scheduled_task_id=?',
                                    (sid,)).fetchone()[0] == 'active'
                view = planning_time_locked(conn, task, now, telegram=True)
                assert view['same_chat_checks'][0]['delivery'] == ('accepted' if state == 'provider_accepted' else 'unconfirmed')
        # Telegram transport deliberately catches send exceptions. Observe that
        # all checks inside its callback returned successfully.
        checked.append(state)

    def send(**message):
        sends.append(message['text'])
        if stage == 'started_unconfirmed':
            attempt_cancel(stage)
            return ''
        return 'confirmed'

    if stage == 'pending':
        with queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            stage_locked(conn, _due_reply_locked(conn, sid, now),
                         verify=lambda db, reply: reply == _due_reply_locked(db, sid, now))
        attempt_cancel(stage)
    elif stage == 'provider_accepted':
        with queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            stage_locked(conn, _due_reply_locked(conn, sid, now),
                         verify=lambda db, reply: reply == _due_reply_locked(db, sid, now))
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_delivery import dispatch_once
        assert dispatch_once(queue.db_path, sid, verify=lambda db, reply: reply == _due_reply_locked(db, sid, now),
                             send=send) == 'provider_accepted'
        attempt_cancel(stage)
    for _ in range(2):
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                              send=send, stopping=lambda: False)
    assert sends == ([] if stage == 'pending' else ['Keep this wording.'])
    assert checked == [stage]
    expected = {'pending': 'cancelled', 'provider_accepted': 'completed', 'started_unconfirmed': 'active'}
    assert ScheduledTaskStore(queue.db_path).get_task(sid).status == expected[stage]


@pytest.mark.parametrize('change', ['revoke', 'expire', 'missing_receipt', 'altered_chat', 'altered_text'])
def test_late_reconciliation_never_grants_visibility_or_invents_receipt(ready, change):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_delivery import dispatch_once
    from alphonse.agent_v2.owner_reminder_snapshot import reminder_snapshot
    from test_owner_reminder_grants import update
    from test_owner_reminder_snapshot import create

    queue, atomic, context = ready
    due, sid, grant = create(ready)
    owner = atomic.task.user
    task = followup(queue, owner, 'Anything left?')
    queue._owner_schedule_clock = lambda: due

    def verify(conn, reply):
        return reply == _due_reply_locked(conn, sid, due)

    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        stage_locked(conn, _due_reply_locked(conn, sid, due), verify=verify)
    assert dispatch_once(queue.db_path, sid, verify=verify, send=lambda **_: 'ack') == 'provider_accepted'
    if change == 'revoke':
        update(queue, grant, 'revoke')
    elif change == 'expire':
        queue._owner_schedule_clock = lambda: due + timedelta(minutes=2)
    else:
        with queue._connect() as conn:
            conn.execute({'missing_receipt': "UPDATE v2_owner_telegram_replies SET reply_provider_message_id=' '",
                          'altered_chat': "UPDATE v2_owner_telegram_replies SET chat_id='456'",
                          'altered_text': "UPDATE v2_owner_telegram_replies SET text='Changed'"}[change])
    with queue._connect() as conn:
        conn.execute('BEGIN')
        facts = planning_time_locked(conn, task, queue._owner_schedule_clock(), telegram=True)
    widget = reminder_snapshot(queue, owner)['items']
    if change == 'missing_receipt':
        assert facts['same_chat_checks'][0]['delivery'] == widget[0]['state'] == 'unconfirmed'
    else:
        assert not widget and 'Check the oven' not in str(facts)
    sends = []
    deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                          send=lambda **msg: sends.append(msg) or 'wrong', stopping=lambda: False)
    assert not sends
    status = ScheduledTaskStore(queue.db_path).get_task(sid).status
    assert status == ('completed' if change in ('revoke', 'expire') else 'active')
