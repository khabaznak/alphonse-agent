"""Dojo harness controls for an away-from-Mac Telegram owner. No network or shell."""

from datetime import datetime, timedelta, timezone
import json

import pytest

from test_owner_atomic_checkpoint import make_budget, reserve_selected_tool
from test_owner_telegram_handoff import ready
from test_owner_telegram_ingress import fixture, update

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
from alphonse.agent_v2.core.intelligence.simple_loop.owner_claim_continuity import (
    OWNER_WORKER_LEASE, recover_quiescent_owner_claim, renew_owner_worker_claim,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_continuation_detached import record_cancellation_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import create_schedule_origin_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_delivery import ensure_schema
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import (
    stage_telegram_reply, dispatch_telegram_reply,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import enqueue_telegram_owner
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_recovery import notify_interrupted_telegram
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import deliver_due_reminders
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import ExperimentalCheckpointStore
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages.claim_fence import ClaimFenceUnavailable, ClaimSuperseded
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore, OWNER_TELEGRAM_REMINDER


@pytest.fixture
def interrupted(fixture):
    queue, owner = fixture
    with queue._connect() as conn:
        ensure_schema(conn)
    mid = enqueue_telegram_owner(queue, integration_id='telegram-test',
        update=update('Estoy lejos del Mac. ¿Puedes revisar el proyecto ahora y recordármelo más tarde?'))
    acquired = queue.claim_next(lease_seconds=int(OWNER_WORKER_LEASE.total_seconds()))
    task = TaskState.from_message(acquired.message, message_id=mid)
    task.task_id = mid
    store = ExperimentalCheckpointStore(SQLiteQuestionStore(queue.db_path))
    atomic = OwnerAtomicCheckpoint(queue, store, task, acquired.claim_receipt, clock=lambda: datetime.now(timezone.utc))
    start = atomic.initialize(CandidateState(mid, owner.user_id, 'goal'), make_budget())
    args = {'command': 'printf private-fixture'}
    atomic.note_opening_reply_language('es-mx')
    reserved = reserve_selected_tool(atomic, start, 'native.bash', args)
    atomic.mark_host_bash_dispatch(expected_version=reserved.version, reservation_id='read-1', arguments=args)
    return atomic


def expire(queue):
    now = datetime.now(timezone.utc)
    start = (now - timedelta(hours=6)).isoformat()
    with queue._connect() as conn:
        conn.execute("UPDATE v2_inbound_messages SET processing_at=?,lease_expires_at=?",
                     (start, (now - timedelta(hours=6) + OWNER_WORKER_LEASE).isoformat()))
        conn.execute('UPDATE v2_owner_worker_claims SET renewed_at=?', (start,))


def notify(atomic, send, cancelled=lambda _: False):
    queue = SQLiteMessageQueue(atomic.queue.db_path, experimental_claim_fencing=True)
    return notify_interrupted_telegram(queue, atomic.store, integration_id='telegram-test',
        lease_owner='restarted', send=send, cancelled=cancelled)


def test_heartbeat_renews_telegram_during_inflight_without_changing_work_or_access(interrupted):
    atomic = interrupted
    with atomic.queue._connect() as conn:
        start, expiry = conn.execute('SELECT processing_at,lease_expires_at FROM v2_inbound_messages').fetchone()
        original = conn.execute('SELECT task_state_json FROM v2_task_checkpoints').fetchone()[0]
    for index in range(1, 5):
        instant = datetime.fromisoformat(start) + (OWNER_WORKER_LEASE * index * .6)
        atomic.clock = lambda: instant
        renew_owner_worker_claim(atomic)
    assert instant > datetime.fromisoformat(expiry)
    with atomic.queue._connect() as conn:
        assert conn.execute('SELECT lease_expires_at FROM v2_inbound_messages').fetchone()[0] == (
            instant + OWNER_WORKER_LEASE).isoformat()
        assert conn.execute('SELECT task_state_json FROM v2_task_checkpoints').fetchone()[0] == original
        conn.execute('UPDATE v2_user_addresses SET is_active=0')
    with pytest.raises(ClaimFenceUnavailable):
        renew_owner_worker_claim(atomic)


def test_recovery_preserves_uncertainty_without_repeating_work_or_losing_reminder(interrupted):
    atomic, sent = interrupted, []
    now = datetime.now(timezone.utc)
    due = now + timedelta(hours=1)
    schedules = ScheduledTaskStore(atomic.queue.db_path)
    with atomic._transaction() as conn:
        record = schedules.create_task(owner_user_id=atomic.task.user, name='Revisión',
            prompt=atomic.task.goal, schedule_kind='once', run_at=due.isoformat(), delivery_mode='direct',
            job_kind=OWNER_TELEGRAM_REMINDER, payload={'message': 'Revisa el proyecto.'},
            idempotency_key='owner-schedule:' + atomic.task.message_id, now=now, connection=conn)
        create_schedule_origin_locked(conn, atomic.task, record)
        original = conn.execute('SELECT task_state_json FROM v2_task_checkpoints').fetchone()[0]
    send = lambda **kw: sent.append(kw) or str(len(sent))
    assert notify(atomic, send) is None
    expire(atomic.queue)
    with pytest.raises(ClaimSuperseded):
        renew_owner_worker_claim(atomic)
    assert recover_quiescent_owner_claim(atomic.queue, atomic.store, lease_owner='desktop',
                                         clock=atomic.clock) is None
    assert notify(atomic, send) == 'provider_accepted'
    assert notify(atomic, send) is None
    assert len(sent) == 1 and sent[0]['chat_id'] == '123'
    assert 'recordatorio quedó guardado' in sent[0]['text'] and 'No la repetí' in sent[0]['text']
    assert 'private-fixture' not in str(sent)
    with atomic.queue._connect() as conn:
        status, raw = conn.execute('SELECT status,task_state_json FROM v2_task_checkpoints').fetchone()
        assert status == 'failed' and raw == original
        assert json.loads(raw)['metadata']['owner_bash_dispatch_started']['reservation_id'] == 'read-1'
        assert conn.execute("SELECT count(*) FROM v2_conversation_events WHERE role='assistant'").fetchone()[0] == 1
    atomic.queue._owner_schedule_clock = lambda: due
    for _ in range(2):
        deliver_due_reminders(atomic.queue, SQLiteConversationStore(atomic.queue.db_path),
                              integration_id='telegram-test', send=send, stopping=lambda: False)
    assert [r['text'] for r in sent[1:]] == ['Revisa el proyecto.']
    with atomic.queue._connect() as conn:
        assert conn.execute("SELECT status FROM v2_scheduled_tasks").fetchall()[0][0] == 'completed'


@pytest.mark.parametrize('change', ['revoked', 'changed_chat', 'cancelled', 'stopped', 'legacy', 'superseded'])
def test_recovery_rechecks_authority_and_worker_binding(interrupted, change):
    atomic = interrupted
    expire(atomic.queue)
    with atomic.queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        if change == 'revoked':
            conn.execute('UPDATE v2_user_addresses SET is_active=0')
        elif change == 'changed_chat':
            conn.execute("UPDATE v2_owner_telegram_ingress SET chat_id='999'")
        elif change == 'cancelled':
            record_cancellation_locked(conn, atomic.task.message_id, atomic.task.user)
        elif change == 'legacy':
            conn.execute('DELETE FROM v2_owner_worker_claims')
        elif change == 'superseded':
            conn.execute("UPDATE v2_inbound_messages SET claim_generation=?", ('b'*32,))
    assert notify(atomic, lambda **kw: pytest.fail('unauthorized send'), lambda _: change == 'stopped') is None
    with atomic.queue._connect() as conn:
        assert conn.execute('SELECT attempt_count FROM v2_inbound_messages').fetchone()[0] == 1


@pytest.mark.parametrize('outcome', ['provider_accepted', 'started_unconfirmed', 'pending'])
def test_no_second_send_after_dispatch_start(ready, outcome):
    queue, atomic, context = ready
    sent = []
    stage_telegram_reply(atomic, context)
    if outcome != 'pending':
        assert dispatch_telegram_reply(atomic, context, send=lambda **kw:
            sent.append(kw) or ('accepted' if outcome == 'provider_accepted' else '')) == outcome
    expire(queue)
    notify(atomic, lambda **kw: sent.append(kw) or '')
    expire(queue)
    assert notify(atomic, lambda **kw: pytest.fail('duplicate')) is None
    assert len(sent) == 1
    if outcome == 'pending':
        assert 'couldn’t finish' in sent[0]['text']
