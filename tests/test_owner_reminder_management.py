"""Real fenced owner changes and a disposable private Telegram transport."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_grants import current_grant
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_management import management_target_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_create import active_commitments_locked, valid_schedule_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import create_schedule_origin_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_delivery import stage_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import _allowed, enqueue_telegram_owner
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import _due_reply_locked, deliver_due_reminders
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import ActionRejected
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import CheckpointConflict
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import BudgetLimits, TaskBudget
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER, ScheduledTaskStore
from alphonse.agent_v2.owner_reminder_snapshot import reminder_snapshot
from alphonse.agent_v2.users import V2UserStore
from test_owner_reminder_grants import current, grant_request, update
from test_owner_telegram_handoff import ready


def _fixture(ready, operation='revise', *, managed=True, fixed=False, forwarded=False, chat=123, media=None):
    queue, source, _ = ready
    owner = source.task.user
    store = ScheduledTaskStore(queue.db_path)
    now = datetime.now(timezone.utc)
    due = now + timedelta(minutes=5)
    expiry = due + timedelta(minutes=10)
    grant, = update(queue, current(queue), 'allow', confirm_create=True, confirm_manage=managed,
                    activity='Prepare the room', expires_at=expiry.isoformat())['destinations']
    with source._transaction() as conn:
        original = store.create_task(owner_user_id=owner, name='Test', prompt=source.task.goal,
            schedule_kind='once', run_at=due.isoformat(), delivery_mode='direct',
            job_kind=OWNER_TELEGRAM_REMINDER, payload={'message': 'Test lights and sound'},
            origin_channel={} if fixed else {'reminder_grant': grant['version']},
            idempotency_key='owner-schedule:' + source.task.message_id, now=now, connection=conn)
        create_schedule_origin_locked(conn, source.task, original)
    if chat != 123:
        V2UserStore(queue.db_path).bind_address(user_id=owner, integration_id='telegram-test',
                                                provider_key='telegram', provider_user_id=str(chat))
        other = next(item for item in grant_request(
            queue, action='list')['destinations'] if item['status'] == 'off')
        grant = update(queue, other, 'allow', confirm_create=True, confirm_manage=True, activity=None,
                       expires_at=None)['destinations'][0]
    message = dict(message_id=10, text='Lights done, sound delayed.' if operation == 'revise' else 'Both done.',
                   chat={'id': chat, 'type': 'private'}, **{'from': {'id': chat}})
    if forwarded:
        message['forward_origin'] = {'type': 'user'}
    attachment = None
    expected_owner = None
    if media:
        with queue._connect() as conn:
            expected_owner = dict(_allowed(conn, 'telegram-test', str(chat), str(chat)))
        attachment = dict(kind=media, name='sample.ogg', mime_type='audio/ogg', data_base64='T2dnUw==')
    mid = enqueue_telegram_owner(queue, integration_id='telegram-test', attachment=attachment,
                                expected_owner=expected_owner, update={'update_id': 57, 'message': message})
    claim = queue.claim_next()
    task = TaskState.from_message(claim.message, message_id=mid)
    task.task_id = mid
    atomic = OwnerAtomicCheckpoint(queue, source.store, task, claim.claim_receipt, clock=lambda: datetime.now(timezone.utc))
    args = dict(operation=operation, request_quote='voice:' + mid if media else task.goal, reminder_grant=grant['version'],
                scheduled_task_id=original.scheduled_task_id)
    if operation == 'revise':
        args.update(run_at=(due + timedelta(minutes=3)).isoformat(), reminder={'message': 'Test sound'})
    return atomic, store, due, grant, args


def _review(atomic, store, args):
    task, queue = atomic.task, atomic.queue
    def vector(a, m, i, o):
        return dict(actions=a, model_calls=m, input_tokens=i, output_tokens=o)
    budget = TaskBudget(BudgetLimits(vector(3, 3, 1000, 300), vector(0, 1, 100, 50), 100000, 0), started_at_ms=100)
    start = atomic.initialize(CandidateState(task.task_id, task.user, task.goal), budget)
    reserved = atomic.reserve(expected_version=start.version, reservation_id='choice', kind='model',
                              amounts=vector(0, 1, 100, 50), now_ms=101)
    decision = dict(kind='tool', tool_id='native.scheduled_task', arguments=args, usage=vector(0, 1, 3, 2))
    projection = 'a' * 64
    atomic.settle_model(expected_version=reserved.version, reservation_id='choice', outcome='success',
                        input_tokens=3, output_tokens=2, decision=decision, projection_fingerprint=projection)
    context = SimpleNamespace(messages=queue, claim_receipt=atomic.receipt, is_cancelled=lambda: False,
                              owner_schedule_store=store)
    with atomic._transaction() as conn:
        now = queue._owner_schedule_clock()
        return dict(context=context, decision=decision, projection_fingerprint=projection, now_ms=102,
                    reviewed_target=management_target_locked(conn, task, args, now),
                    reviewed_grant=current_grant(conn, task, now),
                    reviewed_commitments=active_commitments_locked(conn, task.user))


@pytest.mark.parametrize('mode', ['later', 'same_time', 'retire'])
def test_exact_change_survives_restart_and_dispatches_only_replacement(ready, mode):
    queue, _, context = ready
    atomic, store, due, grant, args = _fixture(ready, 'retire' if mode == 'retire' else 'revise')
    if mode == 'same_time':
        args['run_at'] = due.isoformat()
    review = _review(atomic, store, args)
    state, ref, receipt = atomic.manage_owner_reminder(**review)
    assert ref in state.evidence_sources
    assert receipt['status'] == ('retired' if mode == 'retire' else 'revised')
    task = atomic.task
    original = args['scheduled_task_id']
    assert store.get_task(original).status == 'cancelled'
    reopened = SQLiteMessageQueue(queue.db_path, experimental_claim_fencing=True)
    with reopened._connect() as conn:
        conn.execute('BEGIN')
        def valid(arguments, result):
            return valid_schedule_locked(conn, task.user, arguments, result, task=task)
        assert valid(args, receipt)
        assert not valid(args, dict(receipt, previous_reminder='Other'))
        assert not valid(dict(args, reminder_grant='a' * 32), receipt)
        assert not valid(dict(args, operation='cancel'), receipt)
    items = reminder_snapshot(reopened, task.user)['items']
    if mode == 'retire':
        assert not items
    else:
        item, = items
        assert item['id'] == receipt['replacement_id'] and item['id'] != original
        assert item['due_at'] == args['run_at'] and item['message'] == 'Test sound'
        assert item['delegated'] and item['activity'] == grant['activity']
    sent = []
    for instant in (due, due + timedelta(minutes=3), due + timedelta(minutes=4)):
        reopened._owner_schedule_clock = lambda: instant
        deliver_due_reminders(reopened, context.conversation_store, integration_id='telegram-test',
            send=lambda **kw: sent.append(kw['text']) or '123', stopping=lambda: False)
        if mode == 'later' and instant == due:
            assert not sent
    assert sent == ([] if mode == 'retire' else ['Test sound'])


@pytest.mark.parametrize('params', [dict(managed=False), dict(fixed=True), dict(forwarded=True),
                                    dict(chat=456), dict(media='file'), dict(media='voice', forwarded=True)])
def test_fixed_create_only_relay_and_other_chat_are_out_of_scope(ready, params):
    atomic, store, _, _, args = _fixture(ready, **params)
    with pytest.raises(ActionRejected):
        _review(atomic, store, args)
    assert store.get_task(args['scheduled_task_id']).status == 'active'


def test_direct_recording_and_revocation_preserve_historical_receipt_only(ready):
    queue, _, context = ready
    atomic, store, due, grant, args = _fixture(ready, media='voice')
    _, _, receipt = atomic.manage_owner_reminder(**_review(atomic, store, args))
    assert update(queue, grant, 'revoke')['cancelled'] == 1
    with queue._connect() as conn:
        conn.execute('BEGIN')
        assert not valid_schedule_locked(conn, atomic.task.user, args, receipt, task=atomic.task)
        assert valid_schedule_locked(conn, atomic.task.user, args, receipt, task=atomic.task, historical=True)
    sent = []
    queue._owner_schedule_clock = lambda: due + timedelta(minutes=4)
    deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
        send=lambda **kw: sent.append(kw) or '721', stopping=lambda: False)
    assert not sent


def test_same_chat_collision_leaves_both_authorized_alerts_unchanged(ready):
    atomic, store, due, _, args = _fixture(ready)
    queue, owner = atomic.queue, atomic.task.user
    text = 'Check the door.'
    mid = enqueue_telegram_owner(queue, integration_id='telegram-test', update={'update_id': 65,
        'message': {'message_id': 12, 'text': text, 'chat': {'id': 123, 'type': 'private'}, 'from': {'id': 123}}})
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        other = store.create_task(owner_user_id=owner, name='Door', prompt=text, schedule_kind='once',
            run_at=args['run_at'], delivery_mode='direct', job_kind=OWNER_TELEGRAM_REMINDER,
            payload={'message': text}, idempotency_key='owner-schedule:' + mid, connection=conn)
        create_schedule_origin_locked(conn, SimpleNamespace(user=owner, message_id=mid, goal=text), other)
    with pytest.raises(ActionRejected):
        atomic.manage_owner_reminder(**_review(atomic, store, args))
    assert [row['due_at'] for row in reminder_snapshot(queue, owner)['items']] == [due.isoformat(), args['run_at']]


@pytest.mark.parametrize('change', ['ordinary', 'missing_receipt', 'wrong_text', 'wrong_schedule',
                                    'changed_target', 'new_work', 'revoked', 'cancelled'])
def test_competing_completion_must_match_the_review_and_receipt(ready, change):
    queue, _, context = ready
    atomic, store, due, grant, args = _fixture(ready)
    owner = atomic.task.user
    text = 'Check the door.'
    mid = enqueue_telegram_owner(queue, integration_id='telegram-test', update={'update_id': 65,
        'message': {'message_id': 12, 'text': text, 'chat': {'id': 123, 'type': 'private'}, 'from': {'id': 123}}})
    earlier = due - timedelta(minutes=2)
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        other = store.create_task(owner_user_id=owner, name='Door', prompt=text, schedule_kind='once',
            run_at=earlier.isoformat(), delivery_mode='direct', job_kind=OWNER_TELEGRAM_REMINDER,
            payload={'message': text}, idempotency_key='owner-schedule:' + mid, connection=conn)
        create_schedule_origin_locked(conn, SimpleNamespace(user=owner, message_id=mid, goal=text), other)
    review = _review(atomic, store, args)
    queue._owner_schedule_clock = lambda: earlier + timedelta(seconds=1)
    sent = []
    if change == 'cancelled':
        with queue._connect() as conn:
            conn.execute("UPDATE v2_scheduled_tasks SET status='cancelled',next_run_at=NULL WHERE scheduled_task_id=?",
                         (other.scheduled_task_id,))
    elif change == 'new_work':
        review['reviewed_commitments'] = [item for item in review['reviewed_commitments']
                                          if item['scheduled_task_id'] != other.scheduled_task_id]
    else:
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
            send=lambda **kw: sent.append(kw['text']) or '721', stopping=lambda: False)
        assert sent == [text]
    if change == 'ordinary':
        _, _, receipt = atomic.manage_owner_reminder(**review)
        assert receipt['status'] == 'revised'
        return
    if change == 'revoked':
        update(queue, grant, 'revoke')
    if change in ('wrong_schedule', 'changed_target'):
        key = other.scheduled_task_id if change == 'wrong_schedule' else args['scheduled_task_id']
        next(item for item in review['reviewed_commitments'] if item['scheduled_task_id'] == key)['prompt'] = 'Stale'
    with queue._connect() as conn:
        if change == 'missing_receipt':
            conn.execute('DELETE FROM v2_owner_telegram_replies WHERE message_id=?', (other.scheduled_task_id,))
        if change == 'wrong_text':
            conn.execute("UPDATE v2_owner_telegram_replies SET text='Other' WHERE message_id=?", (other.scheduled_task_id,))
    with pytest.raises(ActionRejected):
        atomic.manage_owner_reminder(**review)
    assert store.get_task(args['scheduled_task_id']).status == ('cancelled' if change == 'revoked' else 'active')


@pytest.mark.parametrize('change', ['target', 'version', 'another_commitment', 'expired', 'revoke', 'at_expiry',
                                    'elapsed', 'no_change', 'no_offset', 'extra_recipient', 'wrong_quote'])
def test_stale_or_invalid_change_never_replaces_a_check(ready, change):
    queue, _, _ = ready
    atomic, store, due, grant, args = _fixture(ready)
    if change == 'at_expiry':
        args['run_at'] = grant['expires_at']
    if change == 'elapsed':
        args['run_at'] = (due - timedelta(minutes=10)).isoformat()
    if change == 'no_change':
        args.update(run_at=due.isoformat(), reminder={'message': 'Test lights and sound'})
    if change == 'no_offset':
        args['run_at'] = due.replace(tzinfo=None).isoformat()
    if change == 'extra_recipient':
        args['chat_id'] = '456'
    if change == 'wrong_quote':
        args['request_quote'] = 'A different request'
    with pytest.raises(ActionRejected):
        review = _review(atomic, store, args)
        if change == 'target':
            review['reviewed_target']['reminder'] = 'Stale'
        if change == 'version':
            review['reviewed_grant']['version'] = '0' * 32
        if change == 'another_commitment':
            review['reviewed_commitments'] = []
        if change == 'expired':
            queue._owner_schedule_clock = lambda: datetime.fromisoformat(grant['expires_at'])
        if change == 'revoke':
            update(queue, grant, 'revoke')
        atomic.manage_owner_reminder(**review)
    original, = store.list_tasks(owner_user_id=atomic.task.user)
    assert original.status == ('cancelled' if change == 'revoke' else 'active')


@pytest.mark.parametrize('stage', ['pending', 'started_unconfirmed', 'provider_accepted'])
def test_management_does_not_replay_or_discard_an_attempt(ready, stage):
    queue, _, context = ready
    atomic, store, due, _, args = _fixture(ready)
    review = _review(atomic, store, args)
    key = args['scheduled_task_id']
    queue._owner_schedule_clock = lambda: due
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        stage_locked(conn, _due_reply_locked(conn, key, due),
                     verify=lambda db, candidate: candidate == _due_reply_locked(db, key, due))
        if stage != 'pending':
            conn.execute('UPDATE v2_owner_telegram_replies SET status=?,reply_provider_message_id=? WHERE message_id=?',
                         (stage, '321' if stage == 'provider_accepted' else '', key))
    if stage == 'pending':
        atomic.manage_owner_reminder(**review)
    else:
        with pytest.raises(ActionRejected, match='owner_reminder_dispatch_started'):
            atomic.manage_owner_reminder(**review)
        assert store.get_task(key).status == 'active'
    sends = []
    queue._owner_schedule_clock = lambda: due + timedelta(minutes=4)
    deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
        send=lambda **kw: sends.append(kw['text']) or '25', stopping=lambda: False)
    assert sends == (['Test sound'] if stage == 'pending' else [])


def test_cancellation_before_commit_rolls_back_both_rows_and_checkpoint(ready, monkeypatch):
    atomic, store, _, _, args = _fixture(ready)
    review = _review(atomic, store, args)
    version = atomic.version
    original = store.create_task
    def create_then_stop(**kwargs):
        result = original(**kwargs)
        review['context'].is_cancelled = lambda: True
        return result
    monkeypatch.setattr(store, 'create_task', create_then_stop)
    with pytest.raises(CheckpointConflict):
        atomic.manage_owner_reminder(**review)
    assert atomic.version == version
    old, = store.list_tasks(owner_user_id=atomic.task.user)
    assert old.status == 'active' and old.scheduled_task_id == args['scheduled_task_id']
