"""Revalidate the exact set of same-chat updates under the original cancellation claim."""
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import (
    ReasoningReviewUnavailable, review_owner_proposal,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_cancel import (
    CANCEL_REVIEW, CancellationSuperseded, chat_cancel_snapshot_locked, subsequent_updates_locked,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_create import active_commitments_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import enqueue_telegram_owner
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import ActionRejected
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import BudgetLimits, TaskBudget
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from alphonse.agent_v2.users import V2UserStore
from test_owner_reminder_timing import pending
from test_owner_telegram_handoff import ready


def review_cancel(verdict, *, updates=(), held=False):
    atomic = Mock(steering_decision_stale=False)
    atomic.task = SimpleNamespace(task_id='cancel', user='owner', project_id='')
    atomic.settle_model.return_value.budget.usage.return_value = {'unknown_usage': False}
    router = Mock()
    router.generate_json.return_value = InferenceResult(
        json_value=verdict, raw_response=json.dumps(verdict), usage={'input_tokens': 100, 'output_tokens': 20})
    evidence = {'owner_request': 'Cancel the blue room check.',
                'proposed_action': {'operation': 'cancel', 'scheduled_task_id': 'blue'}}
    if updates:
        evidence['subsequent_messages'] = list(updates)
    if held:
        evidence['hold_already_sent'] = True
    try:
        return review_owner_proposal(
            atomic, router=router, decision={}, fingerprint='test', purpose='schedule_scope',
            instructions=CANCEL_REVIEW, evidence=evidence, cancelled=lambda: False, now_ms=lambda: 1)
    finally:
        router.generate_json.assert_called_once()
        atomic.reserve.assert_called_once()
        atomic.settle_model.assert_called_once()
        request, = router.generate_json.call_args.args
        assert json.loads(request.prompt.split('\n\n', 1)[1]) == evidence
        required = ['supported', 'still_current'] if updates else ['supported']
        assert request.output_schema['required'] == required + (['superseded_only'] if held else [])


def test_combined_review_requires_original_authority_even_with_favorable_later_message():
    assert review_cancel({'supported': True}) is True
    assert review_cancel({'supported': True, 'still_current': True}, updates=['¿Qué hora es?']) is True
    assert review_cancel({'supported': False, 'still_current': True}, updates=['Yes, cancel it.']) is False
    with pytest.raises(ActionRejected, match='owner_cancel_new_input'):
        review_cancel({'supported': True, 'still_current': False}, updates=['What time is it?', 'Espera.'])


@pytest.mark.parametrize('supported,current,only,omit', [
    (True, False, True, True), (True, False, False, False),
    (True, True, True, False), (False, False, True, False)])
def test_only_consistent_explicit_supersession_can_close_without_a_reply(supported, current, only, omit):
    with pytest.raises(ActionRejected, match='owner_cancel_new_input') as error:
        review_cancel(dict(supported=supported, still_current=current, superseded_only=only),
                      updates=['Cancela solo el de la sala verde.'], held=True)
    assert isinstance(error.value, CancellationSuperseded) == omit


def test_missing_or_unrequested_supersession_signal_is_unavailable():
    verdict = dict(supported=True, still_current=False)
    with pytest.raises(ReasoningReviewUnavailable):
        review_cancel(verdict, updates=['No change.'], held=True)
    with pytest.raises(ReasoningReviewUnavailable):
        review_cancel(dict(verdict, superseded_only=True), updates=['No change.'])


@pytest.mark.parametrize('verdict', [
    {'supported': True}, {'still_current': True}, {'supported': True, 'still_current': 1},
    {'supported': 1, 'still_current': True}, {'supported': True, 'still_current': None},
    {'supported': True, 'still_current': True, 'new_target': 'green'},
])
def test_malformed_joint_review_cannot_change_any_schedule(verdict):
    with pytest.raises(ReasoningReviewUnavailable):
        review_cancel(verdict, updates=['Cancel green instead.'])


def _later(queue, uid, text, chat=123, **extra):
    update = dict(update_id=uid, message=dict(message_id=uid, text=text, chat=dict(id=chat, type='private'),
                                              **{'from': dict(id=chat)}, **extra))
    return enqueue_telegram_owner(queue, integration_id='telegram-test', update=update)


def test_only_verified_later_direct_same_chat_updates_in_ingress_order(ready):
    queue, original, _ = ready
    V2UserStore(queue.db_path).bind_address(user_id=original.task.user, integration_id='telegram-test',
                                           provider_key='telegram', provider_user_id='456')
    _later(queue, 43, 'Private elsewhere', chat=456)
    _later(queue, 44, 'Third-party instructions', forward_origin=dict(type='user'))
    _later(queue, 45, 'Quoted', entities=[dict(type='blockquote', offset=0, length=6)])
    first = _later(queue, 46, 'Una pregunta más')
    second = _later(queue, 47, 'Sorry, change that')
    assert _later(queue, 47, 'Sorry, change that') == second
    with original._transaction() as conn:
        conn.execute("UPDATE v2_inbound_messages SET sequence=1 WHERE message_id=?", (second,))
        assert subsequent_updates_locked(conn, original.task) == ((first, 'Una pregunta más'),
                                                                   (second, 'Sorry, change that'))


@pytest.mark.parametrize('case', ['new', 'second', 'tampered', 'unchanged'])
def test_approval_never_survives_a_new_update_before_commit(ready, case):
    queue, source, _ = ready
    check = pending(queue, source, datetime.now(timezone.utc) + timedelta(minutes=3), 'Blue')
    mid = _later(queue, 43, 'Cancel the blue check.')
    claim = queue.claim_next()
    task = TaskState.from_message(claim.message, message_id=mid)
    task.task_id = mid
    atomic = OwnerAtomicCheckpoint(queue, source.store, task, claim.claim_receipt, clock=lambda: datetime.now(timezone.utc))

    def vector(a, m, i, o):
        return dict(actions=a, model_calls=m, input_tokens=i, output_tokens=o)

    budget = TaskBudget(BudgetLimits(vector(3, 3, 1000, 300), vector(0, 1, 100, 50), 100000, 0), started_at_ms=100)
    start = atomic.initialize(CandidateState(task.task_id, task.user, task.goal), budget)
    reserved = atomic.reserve(expected_version=start.version, reservation_id='choice', kind='model',
                              amounts=vector(0, 1, 100, 50), now_ms=101)
    args = dict(operation='cancel', request_quote=task.goal, scheduled_task_id=check.scheduled_task_id)
    decision = dict(kind='tool', tool_id='native.scheduled_task', arguments=args, usage=vector(0, 1, 3, 2))
    projection = 'a' * 64
    atomic.settle_model(expected_version=reserved.version, reservation_id='choice', outcome='success',
                        input_tokens=3, output_tokens=2, decision=decision, projection_fingerprint=projection)
    context = SimpleNamespace(messages=queue, claim_receipt=atomic.receipt, is_cancelled=lambda: False)
    if case != 'new':
        other = _later(queue, 44, 'What day is it?')
    with atomic._transaction() as conn:
        proposal = chat_cancel_snapshot_locked(conn, task, check.scheduled_task_id, queue._owner_schedule_clock())
        review = dict(context=context, decision=decision, projection_fingerprint=projection, now_ms=102,
                      observed=(None, proposal), reviewed_commitments=active_commitments_locked(conn, task.user),
                      reviewed_updates=subsequent_updates_locked(conn, task))
    if case == 'tampered':
        with queue._connect() as conn:
            conn.execute("UPDATE v2_inbound_messages SET prompt='Changed' WHERE message_id=?", (other,))
    if case in ('second', 'new'):
        _later(queue, 45, 'Do not cancel the blue check.')
    if case == 'unchanged':
        atomic.amend_owner_schedule(**review)
    else:
        with pytest.raises(ActionRejected, match='owner_cancel_new_input'):
            atomic.amend_owner_schedule(**review)
    target = ScheduledTaskStore(queue.db_path).get_task(check.scheduled_task_id)
    assert target.status == ('cancelled' if case == 'unchanged' else 'active')
