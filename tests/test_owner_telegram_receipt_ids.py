"""Scope simultaneous Telegram receipt verification to evidence from this private turn."""
from datetime import timedelta
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop import owner_schedules
from alphonse.agent_v2.core.intelligence.simple_loop.owner_clock import timing_guidance
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import enqueue_telegram_owner
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import deliver_due_reminders
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.users import V2UserStore
from test_owner_reminder_fallback import schedule_door, view
from test_owner_reminder_grants import update
from test_owner_reminder_snapshot import create
from test_owner_telegram_handoff import ready


REQUEST = 'Which of #802 and #801 was for the oven, and which for the door?'
REFERENCES = {'receipt_ids': ['802', '801'], 'subjects': ['oven', 'door']}


@pytest.mark.parametrize('overlap_visible', [True, False])
def test_id_read_explains_time_limit_without_suppressing_other_questions(overlap_visible):
    # A partial match can reveal an overlap. Two damaged bindings may leave
    # only a gap. Neither observation can be repaired by a shared timestamp.
    facts = {'accepted_window_incomplete': True}
    if overlap_visible:
        facts['ambiguous_receipt_time'] = True
    original = timing_guidance(facts)
    assert 'use owner_schedules with receipt_due_at' in original
    assert ('check owner_schedules with receipt_ids' in original) == overlap_visible

    guidance = timing_guidance(facts, schedule_reads=[REFERENCES])
    assert 'due-time lookup cannot match a Telegram ID' in guidance
    assert 'explain the incomplete records' in guidance
    assert 'check owner_schedules with receipt_ids' not in guidance
    assert 'use owner_schedules with receipt_due_at' not in guidance
    assert '801' not in guidance and 'oven' not in guidance

    # An ID query never consumes a due-time query, or vice versa.
    exact = {'receipt_due_at': '2026-12-20T12:00:00+00:00'}
    assert 'checked_receipt_times' not in guidance
    by_time = timing_guidance(facts, schedule_reads=[exact])
    assert ('check owner_schedules with receipt_ids' in by_time) == overlap_visible
    for reads in ([REFERENCES, exact], [exact, REFERENCES]):
        both = timing_guidance(facts, schedule_reads=reads)
        assert 'due-time lookup cannot match a Telegram ID' in both
        assert exact['receipt_due_at'] in both and 'checked_receipt_times' in both
    assert timing_guidance(facts) == original


@pytest.mark.parametrize('fragment', [
    '13:15', '15:16', '2026-12-15', '15/12/2026', '13.15', '15.5', '15,6', '4,15', '-15', '+15', '−15',
])
def test_numeric_fragments_do_not_authorize_receipt_lookup(fragment):
    assert not owner_schedules.receipt_references(
        dict(receipt_ids=['15'], subjects=['azul']), f'¿Sala azul {fragment}?')


@pytest.mark.parametrize('fragment', ['#15', '(15)', '15, 16', '15.', '14, 15', '#16,#15'])
def test_standalone_receipt_references(fragment):
    assert owner_schedules.receipt_references(
        dict(receipt_ids=['15'], subjects=['azul']), f'¿Sala azul {fragment}?')


@pytest.mark.parametrize('ids,subjects', [
    (['802', '801'], ['oven', 'door']),
    (['801', '802'], ['door', 'oven']),
    (['802'], ['DOOR']),
])
def test_verbatim_references_in_any_order(ids, subjects):
    assert owner_schedules.receipt_references(dict(receipt_ids=ids, subjects=subjects), REQUEST)
    assert owner_schedules.receipt_references(dict(receipt_ids=['77'], subjects=['azúl']), '¿#77 en la sala azúl?')
    assert owner_schedules.receipt_references(dict(receipt_ids=['12'], subjects=['綠色房間']), '綠色房間 12')


@pytest.mark.parametrize('ids,subjects', [
    ([], []), (['801'], []), (['801'], ['']), (['801'], [' ']), ('801', 'oven'), ([801], ['oven']),
    (['0801'], ['oven']), (['80'], ['oven']), (['803'], ['oven']), (['801'], ['oven?']),
    (['801'], ['ven']), (['801'], ['stove']), (['801'], ['oven', 'door']),
    (['801', '801'], ['oven', 'door']), (['801', '802'], ['oven', 'OVEN']),
    (['801', '802'], ['oven', None]), (['801', {}], ['oven', 'door']),
])
def test_reject_unquoted_partial_and_duplicate_references(ids, subjects):
    assert not owner_schedules.receipt_references(dict(receipt_ids=ids, subjects=subjects), REQUEST)


def _question(queue, *, forwarded=False, text=REQUEST):
    message = {'from': {'id': 123}, 'chat': {'id': 123, 'type': 'private'}, 'message_id': 12, 'text': text}
    if forwarded:
        message['forward_origin'] = {'type': 'user'}
    mid = enqueue_telegram_owner(queue, integration_id='telegram-test', update={'update_id': 112, 'message': message})
    claim = queue.claim_next()
    assert claim.claim_receipt.message_id == mid
    task = TaskState.from_message(claim.message, message_id=mid)
    task.task_id = mid
    return SimpleNamespace(task=task, messages=queue, claim_receipt=claim.claim_receipt,
                           cancellation_checker=lambda: False)


@pytest.mark.parametrize('variant', ['intact', 'legacy', 'changed_id', 'changed_digest', 'before_reconcile'])
def test_time_views_honor_the_same_dispatch_binding_without_reopening_delivery(ready, variant):
    queue, atomic, context = ready
    V2UserStore(queue.db_path).set_timezone('UTC', atomic.task.user)
    due, key, _ = create(ready, delegated=False)
    queue._owner_schedule_clock = lambda: due + timedelta(seconds=2)
    sent = []

    def dispatch():
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                              send=lambda **kw: sent.append(kw['text']) or '801', stopping=lambda: False)

    dispatch()
    with queue._connect() as conn:
        if variant == 'legacy':
            conn.execute('UPDATE v2_owner_telegram_replies SET reminder_receipt_sha256=NULL WHERE message_id=?', (key,))
        elif variant == 'changed_digest':
            conn.execute("UPDATE v2_owner_telegram_replies SET reminder_receipt_sha256='' WHERE message_id=?", (key,))
        elif variant in ('changed_id', 'before_reconcile'):
            conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='802' WHERE message_id=?", (key,))
            if variant == 'before_reconcile':
                conn.execute("DELETE FROM v2_conversation_events WHERE source_message_id=?", ('outbound:scheduled:' + key,))
                conn.execute("UPDATE v2_scheduled_tasks SET status='active', next_run_at=? WHERE scheduled_task_id=?",
                             (due.isoformat(), key))
    dispatch()
    assert sent == ['Check the oven']
    invocation = _question(queue)
    args = {'receipt_due_at': due.isoformat()}
    result = owner_schedules.execute_owner_schedules(args, context=invocation)
    accepted = variant in ('intact', 'legacy')
    assert result['receipt_verification'] == ('accepted' if accepted else 'inconclusive')
    for facts in [view(queue, invocation.task), view(queue, invocation.task, schedule_read=True), result]:
        assert ('accepted_due_local' in facts) == accepted
        if not accepted:
            assert 'acceptance_observed_local' not in facts and 'earlier_accepted_due_local' not in facts
    if variant == 'before_reconcile':
        check, = view(queue, invocation.task)['same_chat_checks']
        assert check['delivery'] == 'unconfirmed' and 'scheduled_task_id' not in check


@pytest.mark.parametrize('variant', ['intact', 'foreign', 'blank', 'missing', 'duplicate', 'swapped', 'legacy',
                                     'moved', 'history', 'stale', 'grant', 'expired', 'cancelled', 'other_actor',
                                     'forged_goal', 'forwarded', 'ambiguous'])
def test_reference_evidence_requires_unique_verified_binding_before_projection_and_at_delivery(ready, variant):
    queue, atomic, context = ready
    owner = atomic.task.user
    due, oven, grant = create(ready)
    if variant == 'foreign':
        V2UserStore(queue.db_path).bind_address(user_id=owner, integration_id='telegram-test',
                                               provider_key='telegram', provider_user_id='456')
    door = schedule_door(queue, owner, due, destination=456 if variant == 'foreign' else 123)
    assert queue.claim_next().claim_receipt.message_id == door.idempotency_key.split(':', 1)[1]
    now = due + timedelta(seconds=2)
    queue._owner_schedule_clock = lambda: now
    sent = []

    def send(**kwargs):
        sent.append(kwargs['text'])
        return {'Check the door': '802', 'Check the oven': '801'}[kwargs['text']]

    deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test', send=send,
                          stopping=lambda: False)
    assert sorted(sent) == ['Check the door', 'Check the oven']
    task = _question(queue, forwarded=variant == 'forwarded', text='Check the door #801 #802' if variant == 'ambiguous' else REQUEST)
    if variant == 'forwarded':
        with pytest.raises(ValueError):
            owner_schedules.execute_owner_schedules(REFERENCES, context=task)
        return
    if variant == 'ambiguous':
        result = owner_schedules.execute_owner_schedules(dict(REFERENCES, subjects=['Check', 'door']), context=task)
        assert all(row['verification'] == 'inconclusive' for row in result['receipts'])
        return
    observed = owner_schedules.execute_owner_schedules(REFERENCES, context=task)
    assert observed == {'status': 'complete', 'receipts': [
        ({'id': '802', 'verification': 'inconclusive'} if variant == 'foreign' else
         {'id': '802', 'verification': 'accepted', 'subject': 'door'}),
        {'id': '801', 'verification': 'accepted', 'subject': 'oven'}]}
    assert oven not in str(observed) and 'Check' not in str(observed)
    if variant in ('blank', 'missing', 'duplicate', 'swapped', 'legacy', 'moved', 'history'):
        with queue._connect() as conn:
            if variant == 'missing':
                conn.execute('DELETE FROM v2_owner_telegram_replies WHERE message_id=?', (oven,))
            elif variant == 'legacy':
                conn.execute('UPDATE v2_owner_telegram_replies SET reminder_receipt_sha256=NULL WHERE message_id=?', (oven,))
            elif variant == 'moved':
                conn.execute("UPDATE v2_owner_telegram_replies SET chat_id='456' WHERE message_id=?", (oven,))
            elif variant == 'history':
                conn.execute("UPDATE v2_conversation_events SET content='Different' WHERE source_message_id=?",
                             ('outbound:scheduled:' + oven,))
            else:
                if variant == 'swapped':
                    conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='801' WHERE message_id=?",
                                 (door.scheduled_task_id,))
                conn.execute('UPDATE v2_owner_telegram_replies SET reply_provider_message_id=? WHERE message_id=?',
                             ('' if variant == 'blank' else '802', oven))
    elif variant == 'grant':
        update(queue, grant, 'revoke')
    elif variant == 'expired':
        now += timedelta(minutes=2)
    elif variant == 'cancelled':
        task.cancellation_checker = lambda: True
    elif variant == 'stale':
        task.claim_receipt = context.claim_receipt
    elif variant == 'other_actor':
        task.task.user = 'other'
    elif variant == 'forged_goal':
        task.task.goal += ' now'
    valid = owner_schedules.valid_schedules_observation(owner, REFERENCES, observed, context=task)
    assert valid == (variant in ('intact', 'foreign'))
    if variant in ('swapped', 'duplicate', 'missing', 'moved', 'legacy', 'grant', 'expired', 'blank', 'history'):
        door_row, oven_row = owner_schedules.execute_owner_schedules(REFERENCES, context=task)['receipts']
        assert oven_row == {'id': '801', 'verification': 'inconclusive'}
        assert (door_row['verification'] == 'accepted') == (variant not in ('swapped', 'duplicate'))
    assert len(sent) == 2
