"""A reply timeout after cancellation must neither hide nor invent an effect."""
from datetime import datetime, timezone
import json
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_cancel import chat_cancel_snapshot_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_create import active_commitments_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import send_failure_reply
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import BudgetLimits, TaskBudget
from test_owner_cancel_updates import _later
from test_owner_reminder_grants import update
from test_owner_reminder_snapshot import create
from test_owner_telegram_handoff import ready


def _timeout(ready, *, delegated=False, language='en'):
    queue, source, _ = ready
    _, key, grant = create(ready, delegated=delegated)
    prompt = 'Cancela el recordatorio.' if language == 'es-MX' else 'Cancel the reminder.'
    mid = _later(queue, 43, prompt)
    claim = queue.claim_next()
    task = TaskState.from_message(claim.message, message_id=mid)
    task.task_id = mid
    atomic = OwnerAtomicCheckpoint(queue, source.store, task, claim.claim_receipt, clock=lambda: datetime.now(timezone.utc))

    def vector(a, m, i, o):
        return dict(actions=a, model_calls=m, input_tokens=i, output_tokens=o)

    budget = TaskBudget(BudgetLimits(vector(3, 3, 1000, 300), vector(0, 1, 100, 50), 100000, 0), started_at_ms=100)
    start = atomic.initialize(CandidateState(mid, task.user, 'goal'), budget)
    reserved = atomic.reserve(expected_version=start.version, reservation_id='choice', kind='model',
                              amounts=vector(0, 1, 100, 50), now_ms=101)
    atomic.note_opening_reply_language(language)
    args = dict(operation='cancel', request_quote=task.goal, scheduled_task_id=key)
    decision = dict(kind='tool', tool_id='native.scheduled_task', arguments=args, usage=vector(0, 1, 3, 2))
    projection = 'a' * 64
    atomic.settle_model(expected_version=reserved.version, reservation_id='choice', outcome='success',
                        input_tokens=3, output_tokens=2, decision=decision, projection_fingerprint=projection)
    context = SimpleNamespace(messages=queue, claim_receipt=atomic.receipt, is_cancelled=lambda: False)
    with atomic._transaction() as conn:
        proposal = chat_cancel_snapshot_locked(conn, task, key, queue._owner_schedule_clock())
        commitments = active_commitments_locked(conn, task.user)
    atomic.amend_owner_schedule(context=context, decision=decision, projection_fingerprint=projection, now_ms=102,
                                observed=(None, proposal), reviewed_commitments=commitments, reviewed_updates=())
    final = atomic.reserve(expected_version=atomic.version, reservation_id='answer', kind='model',
                           amounts=vector(0, 1, 100, 50), now_ms=103)
    result = atomic.settle_model(expected_version=final.version, reservation_id='answer', outcome='timeout',
                                 input_tokens=None, output_tokens=None)
    result.state.status = 'blocked'
    result.state.blocker = 'candidate_model_unavailable'
    atomic.save_state(result.state)
    return atomic, key, grant


def _send(atomic):
    sent = []
    assert send_failure_reply(atomic.queue, atomic.receipt, atomic.task, cancelled=lambda: False,
                              send=lambda **kw: sent.append(kw) or '733') == 'provider_accepted'
    reply, = sent
    assert reply['chat_id'] == '123'
    assert all(label not in reply['text'] for label in ('oven', 'scheduled_task_', 'Meal preparation'))
    return reply['text']


@pytest.mark.parametrize('language,delegated', [('en', False), ('es-MX', True)])
def test_post_commit_timeout_confirms_only_the_verified_cancellation(ready, language, delegated):
    atomic, _, _ = _timeout(ready, delegated=delegated, language=language)
    assert _send(atomic) == ('Cancelé el recordatorio antes de enviarlo.' if delegated else
                             'I cancelled the reminder before it was sent.')


@pytest.mark.parametrize('damage', [None, 'chat', 'text', 'receipt', 'acceptance_time'])
def test_only_matching_undispatched_staging_is_safe(ready, damage):
    atomic, key, _ = _timeout(ready)
    with atomic.queue._connect() as conn:
        conn.execute("""INSERT INTO v2_owner_telegram_replies
            (message_id,owner_id,integration_id,provider_user_id,chat_id,provider_message_id,text,
             status,reply_provider_message_id,acceptance_observed_at)
            VALUES (?,?,'telegram-test','123',?,'9',?,'pending',?,?)""",
            (key, atomic.task.user, '456' if damage == 'chat' else '123',
             'Other' if damage == 'text' else 'Check the oven', '777' if damage == 'receipt' else '',
             datetime.now(timezone.utc).isoformat() if damage == 'acceptance_time' else None))
    assert _send(atomic) == ('I couldn’t finish this request or confirm the outcome.' if damage else
                             'I cancelled the reminder before it was sent.')


@pytest.mark.parametrize('damage', ['missing', 'digest', 'source', 'task', 'actor', 'reference', 'origin',
                                    'stale', 'revoked', 'started', 'accepted'])
def test_unproven_cancellation_never_claimed(ready, damage):
    atomic, key, grant = _timeout(ready, delegated=True)
    mid = atomic.task.message_id
    if damage == 'revoked':
        update(atomic.queue, grant, 'revoke')
    with atomic.queue._connect() as conn:
        if damage == 'missing':
            conn.execute('DELETE FROM v2_owner_schedule_cancellations WHERE request_id=?', (mid,))
        elif damage == 'source':
            conn.execute("UPDATE v2_owner_schedule_cancellations SET source_observation_sha256='' WHERE request_id=?", (mid,))
        elif damage == 'origin':
            conn.execute('DELETE FROM v2_owner_schedule_telegram_origins WHERE scheduled_task_id=?', (key,))
        elif damage == 'stale':
            conn.execute("UPDATE v2_scheduled_tasks SET status='active' WHERE scheduled_task_id=?", (key,))
        elif damage in ('started', 'accepted'):
            conn.execute("""INSERT INTO v2_owner_telegram_replies
                (message_id,owner_id,integration_id,provider_user_id,chat_id,provider_message_id,text,status,reply_provider_message_id)
                VALUES (?,?,'telegram-test','123','123','9','Check the oven',?,?)""",
                (key, atomic.task.user, 'provider_accepted' if damage == 'accepted' else 'started_unconfirmed',
                 '777' if damage == 'accepted' else ''))
        elif damage != 'revoked':
            raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (mid,)).fetchone()[0])
            md = raw['metadata']
            binding, = md['owner_read_observations'].values()
            if damage == 'digest':
                binding['observation_sha256'] = 'f' * 64
            elif damage == 'actor':
                binding['actor'] = 'other'
            elif damage == 'task':
                raw['task_id'] = 'other'
            elif damage == 'reference':
                md['single_loop_checkpoint']['state']['evidence_sources'] = []
            conn.execute('UPDATE v2_task_checkpoints SET task_state_json=? WHERE task_id=?', (json.dumps(raw), mid))
    assert _send(atomic) == 'I couldn’t finish this request or confirm the outcome.'
