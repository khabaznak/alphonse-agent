"""Opt-in private-chat reminders. All transport and identity data are disposable."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from test_owner_telegram_handoff import ready
from test_owner_telegram_recovery_visibility import recovery_request
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_grants import conflicting_check, current_grant
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import create_schedule_origin_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_delivery import stage_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import _due_reply_locked, deliver_due_reminders
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER, ScheduledTaskStore
from alphonse.agent_v2.ipc import V2DaemonServer


def grant_request(queue, **params):
    server = V2DaemonServer(SimpleNamespace(runtime=SimpleNamespace(queue=queue),
                                            experimental_owner_only=True), experimental_owner_ingress=True)
    return recovery_request(server, 'experimental_owner_reminder_grants', **params)


def current(queue):
    item, = grant_request(queue, action='list')['destinations']
    return item


def update(queue, item, action, **fields):
    return grant_request(queue, action=action, destination=item['destination'], version=item['version'], **fields)


def allow(queue, activity=None, expires_at=None):
    return update(queue, current(queue), 'allow', confirm_create=True,
                  activity=activity, expires_at=expires_at)['destinations'][0]


def test_owner_permission_is_explicit_versioned_and_persistent(ready):
    queue, atomic, _ = ready
    assert current(queue)['status'] == 'off' and current(queue)['managed'] is False
    with queue._connect() as conn:
        assert current_grant(conn, atomic.task, queue._owner_schedule_clock()) is None
    off = current(queue)
    for fields in ({'confirm_create': False}, {'activity': 'dinner'}, {'expires_at': '2001-01-01T12:30:00Z'},
                   {'user_id': 'other'}, {'chat_id': 'other'}, {'operation': 'move'}, {'managed': True},
                   {'confirm_manage': 'true'}, {'confirm_manage': 1}, {'confirm_manage': None},
                   {'confirm_create': False, 'confirm_manage': True}):
        args = {'confirm_create': True, 'activity': None, 'expires_at': None, **fields}
        with pytest.raises(RuntimeError):
            update(queue, off, 'allow', **args)
        assert current(queue) == off
    standing = allow(queue)
    assert standing['managed'] is False
    assert standing['version'] and standing['activity'] is None and standing['status'] == 'active'
    reopened = SQLiteMessageQueue(queue.db_path, experimental_claim_fencing=True)
    assert current(reopened) == standing
    with reopened._connect() as conn:
        assert current_grant(conn, atomic.task, queue._owner_schedule_clock())['version'] == standing['version']
        assert current_grant(conn, SimpleNamespace(user='other', message_id=atomic.task.message_id),
                             queue._owner_schedule_clock()) is None
    update(reopened, standing, 'pause')
    assert current(queue)['status'] == 'paused'
    with pytest.raises(RuntimeError):
        update(queue, standing, 'revoke')
    expiry = (queue._owner_schedule_clock() + timedelta(minutes=30)).isoformat()
    scoped = allow(queue, 'Cena', expiry)
    assert scoped['version'] != standing['version']
    assert scoped['expires_at'] == expiry and scoped['activity'] == 'Cena'
    with reopened._connect() as conn:
        assert current_grant(conn, atomic.task, datetime.fromisoformat(expiry)) is None
    update(queue, scoped, 'revoke')
    assert current(queue)['status'] == 'revoked'


@pytest.mark.parametrize('activity', [None, 'Prepare dinner'])
def test_management_is_an_explicit_choice_for_one_new_version_only(ready, activity):
    queue, atomic, _ = ready
    now = queue._owner_schedule_clock()
    expiry = now + timedelta(minutes=30)
    fields = dict(confirm_create=True, activity=activity, expires_at=expiry.isoformat() if activity else None)
    legacy = allow(queue)
    with queue._connect() as conn:
        conn.execute('ALTER TABLE v2_owner_reminder_grants DROP COLUMN managed')
        assert current_grant(conn, atomic.task, now)['managed'] is False
    assert current(queue) == legacy
    managed, = update(queue, legacy, 'allow', confirm_manage=True, **fields)['destinations']
    assert managed['managed'] is True and managed['version'] != legacy['version']
    reopened = SQLiteMessageQueue(queue.db_path, experimental_claim_fencing=True)
    assert current(reopened) == managed
    with reopened._connect() as conn:
        assert conn.execute('SELECT managed FROM v2_owner_reminder_grants WHERE version=?',
                            (legacy['version'],)).fetchone()[0] == 0
        assert current_grant(conn, atomic.task, now) == {
            'version': managed['version'], 'activity': activity, 'expires_at': fields['expires_at'], 'managed': True}
        if activity:
            assert current_grant(conn, atomic.task, expiry) is None
            reopened._owner_schedule_clock = lambda: expiry
            assert current(reopened)['managed'] is False
    with pytest.raises(RuntimeError):
        update(queue, legacy, 'allow', confirm_manage=True, **fields)
    with pytest.raises(RuntimeError):
        update(queue, managed, 'pause', confirm_manage=True)
    paused, = update(queue, managed, 'pause')['destinations']
    assert paused['managed'] is False
    with queue._connect() as conn:
        assert current_grant(conn, atomic.task, now) is None
    created, = update(queue, paused, 'allow', confirm_manage=False, **fields)['destinations']
    assert created['managed'] is False
    assert created['version'] != managed['version']
    revised, = update(queue, created, 'allow', confirm_manage=True, **fields)['destinations']
    assert allow(queue)['managed'] is False
    with pytest.raises(RuntimeError):
        update(queue, revised, 'revoke')


@pytest.mark.parametrize('case', ['revoked', 'paused', 'edited', 'expired', 'address_changed',
                                  'credential_changed', 'independent', 'accepted_then_revoked',
                                  'expired_staged', 'accepted_then_expired'])
def test_grant_checked_at_dispatch_and_one_offs_stay_independent(ready, case):
    queue, atomic, context = ready
    now = datetime.now(timezone.utc)
    due = now + timedelta(minutes=5)
    expiry = due + timedelta(minutes=5)
    grant = allow(queue, 'Prepare dinner', expiry.isoformat())
    schedules = ScheduledTaskStore(queue.db_path)
    with atomic._transaction() as conn:
        record = schedules.create_task(owner_user_id=atomic.task.user, name='Check',
            prompt=atomic.task.goal, schedule_kind='once', run_at=due.isoformat(), delivery_mode='direct',
            job_kind=OWNER_TELEGRAM_REMINDER, payload={'message': 'Check'},
            origin_channel={} if case == 'independent' else {'reminder_grant': grant['version']},
            idempotency_key='owner-schedule:' + atomic.task.message_id, now=now, connection=conn)
        create_schedule_origin_locked(conn, atomic.task, record)
        assert conflicting_check(conn, atomic.task, due.isoformat())
        assert conflicting_check(conn, atomic.task, due.isoformat(), exclude_id='another')
        assert not conflicting_check(conn, atomic.task, due.isoformat(), exclude_id=record.scheduled_task_id)
        assert not conflicting_check(conn, atomic.task, expiry.isoformat())
    if case in {'paused', 'revoked', 'independent'}:
        outcome = update(queue, grant, 'pause' if case == 'paused' else 'revoke')
        assert outcome['cancelled'] == (0 if case == 'independent' else 1)
    if case == 'edited':
        allow(queue)
    if case in {'address_changed', 'credential_changed'}:
        with queue._connect() as conn:
            if case == 'address_changed':
                conn.execute("UPDATE v2_user_addresses SET updated_at='replacement'")
            else:
                conn.execute("UPDATE v2_integrations SET credential_generation=credential_generation+1")
        assert not any(row['available'] and row['status'] == 'active'
                       for row in grant_request(queue, action='list')['destinations'])
    if case == 'expired_staged':
        with queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            sid = record.scheduled_task_id
            stage_locked(conn, _due_reply_locked(conn, sid, due),
                         verify=lambda db, reply: reply == _due_reply_locked(db, sid, due))
    if case in {'expired', 'expired_staged'}:
        queue = SQLiteMessageQueue(queue.db_path, experimental_claim_fencing=True)
        queue._owner_schedule_clock = lambda: expiry
    else:
        queue._owner_schedule_clock = lambda: due
    sent = []

    def send(**message):
        sent.append(message)
        if case == 'accepted_then_revoked':
            assert update(queue, grant, 'revoke')['cancelled'] == 0
        if case == 'accepted_then_expired':
            queue._owner_schedule_clock = lambda: expiry
        return 'acknowledged'

    for _ in range(2):
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                              send=send, stopping=lambda: False)
        if case in {'expired', 'expired_staged'}:
            saved = ScheduledTaskStore(queue.db_path).get_task(record.scheduled_task_id)
            assert saved.status == 'cancelled' and saved.next_run_at is None
    if case in {'independent', 'accepted_then_revoked', 'accepted_then_expired'}:
        assert len(sent) == 1 and sent[0]['chat_id'] == '123'
        assert schedules.get_task(record.scheduled_task_id).status == 'completed'
    else:
        assert not sent
