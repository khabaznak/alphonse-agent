"""Elapsed alerts are evidence for this direct follow-up, never new authority."""
from datetime import timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_clock import planning_time_locked, timing_guidance
from alphonse.agent_v2.core.intelligence.simple_loop import owner_schedules
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import create_schedule_origin_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import enqueue_telegram_owner
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import deliver_due_reminders
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER, ScheduledTaskStore
from alphonse.agent_v2.users import V2UserStore
from test_owner_reminder_grants import update
from test_owner_reminder_snapshot import create
from test_owner_telegram_handoff import ready


def ask(queue, owner, number, *, chat=123, forwarded=False):
    message = {'from': {'id': chat}, 'chat': {'id': chat, 'type': 'private'},
               'message_id': number, 'text': 'Tengo las manos ocupadas. ¿Qué hago ahora?'}
    if forwarded:
        message['forward_origin'] = {'type': 'user'}
    mid = enqueue_telegram_owner(queue, integration_id='telegram-test',
                                 update={'update_id': 100 + number, 'message': message})
    return SimpleNamespace(message_id=mid, user=owner, goal=message['text'])


def view(queue, task, *, schedule_read=False):
    with queue._connect() as conn:
        conn.execute('BEGIN')
        return planning_time_locked(conn, task, queue._owner_schedule_clock(), telegram=True,
                                    schedule_read=schedule_read)


@pytest.mark.parametrize('change', ['accepted', 'other_chat', 'forwarded', 'revoked', 'expired',
                                    'blank_receipt', 'altered_receipt', 'wrong_history', 'changed_origin'])
def test_recent_acceptance_has_no_alert_content_or_action_id(ready, change):
    queue, atomic, context = ready
    owner = atomic.task.user
    users = V2UserStore(queue.db_path)
    users.set_timezone('Asia/Kathmandu', owner)
    due, key, grant = create(ready)
    now = due + timedelta(seconds=5)
    queue._owner_schedule_clock = lambda: now
    sends = []
    deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                          send=lambda **kw: sends.append(kw['text']) or '725', stopping=lambda: False)
    assert sends == ['Check the oven']
    if change == 'other_chat':
        users.bind_address(user_id=owner, integration_id='telegram-test', provider_key='telegram',
                           provider_user_id='456')
    if change == 'revoked':
        update(queue, grant, 'revoke')
    if change == 'expired':
        now += timedelta(minutes=2)
    with queue._connect() as conn:
        if change == 'blank_receipt':
            conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='' WHERE message_id=?", (key,))
        if change == 'altered_receipt':
            conn.execute("UPDATE v2_owner_telegram_replies SET text='Different' WHERE message_id=?", (key,))
        if change == 'wrong_history':
            conn.execute("UPDATE v2_conversation_events SET content='Different' WHERE source='scheduled'")
        if change == 'changed_origin':
            conn.execute("UPDATE v2_scheduled_tasks SET prompt='Different' WHERE scheduled_task_id=?", (key,))
    task = ask(queue, owner, 11, chat=456 if change == 'other_chat' else 123, forwarded=change == 'forwarded')
    facts = view(queue, task)
    assert 'same_chat_checks' not in facts
    assert 'Check the oven' not in str(facts) and key not in str(facts)
    if change == 'accepted':
        assert facts['accepted_due_local'] == [due.astimezone(ZoneInfo('Asia/Kathmandu')).isoformat()]
        guidance = timing_guidance(facts)
        assert 'disregarding that alert' in guidance and 'None proves device receipt' in guidance
        assert 'accepted_due_local' not in view(queue, ask(queue, owner, 12))
    else:
        assert 'accepted_due_local' not in facts
        assert 'accepted_due_local' not in view(queue, task, schedule_read=True)


def test_unconfirmed_alert_preserves_immediate_alternatives_without_replay(ready):
    queue, atomic, context = ready
    due, key, _ = create(ready)
    queue._owner_schedule_clock = lambda: due + timedelta(seconds=2)
    attempts = []
    for _ in range(2):
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                              send=lambda **kw: attempts.append(kw['text']) or '', stopping=lambda: False)
    facts = view(queue, ask(queue, atomic.task.user, 11))
    assert attempts == ['Check the oven']
    assert 'accepted_due_local' not in facts and key not in str(facts)
    check, = facts['same_chat_checks']
    assert check['delivery'] == 'unconfirmed' and check['time_elapsed']
    guidance = timing_guidance(facts)
    assert 'available help' in guidance and 'later commitments' in guidance
    assert 'attempted to send' in guidance and 'Never replay' in guidance


@pytest.mark.parametrize('damage', ['none', 'legacy', 'before_due', 'after_event', 'naive', 'invalid', 'wrong_due'])
def test_only_consistent_observation_clocks_are_projected(ready, damage):
    queue, atomic, context = ready
    owner = atomic.task.user
    V2UserStore(queue.db_path).set_timezone('UTC', owner)
    due, key, _ = create(ready, delegated=False)
    queue._owner_schedule_clock = lambda: due + timedelta(seconds=10)
    deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                          send=lambda **kw: '745', stopping=lambda: False)
    observed = due + timedelta(seconds=4)
    staged = {'legacy': None, 'wrong_due': observed.isoformat()}.get(damage, due.isoformat())
    stamp = {'legacy': None, 'before_due': (due - timedelta(seconds=1)).isoformat(),
             'after_event': (due + timedelta(seconds=8)).isoformat(),
             'naive': observed.replace(tzinfo=None).isoformat(), 'invalid': 'unavailable'}.get(damage, observed.isoformat())
    with queue._connect() as conn:
        conn.execute('UPDATE v2_owner_telegram_replies SET scheduled_due_at=?, acceptance_observed_at=? WHERE message_id=?',
                     (staged, stamp, key))
        conn.execute('UPDATE v2_conversation_events SET created_at=? WHERE source_message_id=?',
                     ((due + timedelta(seconds=6)).isoformat(), 'outbound:scheduled:' + key))
    facts = view(queue, ask(queue, owner, 12))
    if damage == 'none':
        assert facts['acceptance_observed_local'] == {due.isoformat(): observed.isoformat()}
    else:
        assert 'acceptance_observed_local' not in facts
    if damage == 'legacy':
        assert facts['accepted_due_local'] == [due.isoformat()]
    if damage == 'wrong_due':
        assert facts.get('accepted_window_incomplete') and 'accepted_due_local' not in facts


def schedule_door(queue, owner, due, *, destination=123):
    source = ask(queue, owner, 11, chat=destination)
    store = ScheduledTaskStore(queue.db_path)
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        other = store.create_task(owner_user_id=owner, name='Door', prompt=source.goal,
            schedule_kind='once', run_at=due.isoformat(), delivery_mode='direct',
            job_kind=OWNER_TELEGRAM_REMINDER, payload={'message': 'Check the door'},
            idempotency_key='owner-schedule:' + source.message_id, connection=conn)
        create_schedule_origin_locked(conn, source, other)
    return other


@pytest.mark.parametrize('destination, damaged', [(123, False), (456, False), (123, True)])
def test_receipt_window_excludes_other_chats_and_reports_truncation(ready, monkeypatch, destination, damaged):
    queue, atomic, context = ready
    owner = atomic.task.user
    users = V2UserStore(queue.db_path)
    users.set_timezone('UTC', owner)
    due, _, _ = create(ready, delegated=False)
    later = due + timedelta(seconds=10)
    if destination != 123:
        users.bind_address(user_id=owner, integration_id='telegram-test', provider_key='telegram',
                           provider_user_id=str(destination))
    other = schedule_door(queue, owner, later, destination=destination)
    queue._owner_schedule_clock = lambda: later + timedelta(seconds=1)
    sent = []
    deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                          send=lambda **kw: sent.append(kw['chat_id']) or str(800 + len(sent)), stopping=lambda: False)
    assert sent == ['123', str(destination)]
    monkeypatch.setattr(owner_schedules, 'MAX_SCHEDULES', 1)
    if damaged:
        with queue._connect() as conn:
            conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='' WHERE message_id=?",
                         (other.scheduled_task_id,))
    facts = view(queue, ask(queue, owner, 12))
    if destination == 123:
        if damaged:
            assert 'accepted_due_local' not in facts
            assert 'Check the door' not in str(facts) and other.scheduled_task_id not in str(facts)
        else:
            assert facts['accepted_due_local'] == [later.isoformat()]
        assert facts['accepted_window_incomplete']
        assert 'Some receipt records were omitted' in timing_guidance(facts)
    else:
        assert facts['accepted_due_local'] == [due.isoformat()]
        assert 'accepted_window_incomplete' not in facts
    followup = ask(queue, owner, 13)
    assert 'accepted_due_local' not in view(queue, followup)
    prior = view(queue, followup, schedule_read=True)
    expected = later if destination == 123 and not damaged else due
    assert prior['accepted_due_local'] == [expected.isoformat()]
    assert bool(prior.get('accepted_window_incomplete')) == (destination == 123)
    assert 'Check the door' not in str(prior) and other.scheduled_task_id not in str(prior)


@pytest.mark.parametrize('damage', ['missing', 'source', 'blank_receipt', 'revoked', 'clipped', 'earlier_changed'])
def test_schedule_read_rechecks_older_group_without_substituting_for_missing_history(ready, monkeypatch, damage):
    queue, atomic, context = ready
    owner = atomic.task.user
    V2UserStore(queue.db_path).set_timezone('UTC', owner)
    first, first_id, grant = create(ready)
    second = first + timedelta(seconds=10)
    sent = []

    def dispatch(due):
        queue._owner_schedule_clock = lambda: due + timedelta(seconds=1)
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                              send=lambda **kw: sent.append(kw['text']) or str(800 + len(sent)), stopping=lambda: False)

    dispatch(first)
    latest = schedule_door(queue, owner, second)
    dispatch(second)
    assert sent == ['Check the oven', 'Check the door']
    task = ask(queue, owner, 12)
    assert 'earlier_accepted_due_local' not in view(queue, task)
    confirmed = view(queue, task, schedule_read=True)
    assert confirmed['accepted_due_local'] == [second.isoformat()]
    assert confirmed['earlier_accepted_due_local'] == [first.isoformat()]
    assert not any(text in str(confirmed) for text in [first_id, latest.scheduled_task_id, *sent])
    if damage == 'revoked':
        update(queue, grant, 'revoke')
    elif damage == 'clipped':
        monkeypatch.setattr(owner_schedules, 'MAX_SCHEDULES', 1)
    else:
        with queue._connect() as conn:
            if damage == 'blank_receipt':
                conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='' WHERE message_id=?",
                             (latest.scheduled_task_id,))
            elif damage == 'earlier_changed':
                conn.execute("UPDATE v2_conversation_events SET content='Different' WHERE source_message_id=?",
                             ('outbound:scheduled:' + first_id,))
            else:
                statement = ('DELETE FROM v2_conversation_events' if damage == 'missing'
                             else "UPDATE v2_conversation_events SET source='unknown'")
                conn.execute(statement + ' WHERE source_message_id=?', ('outbound:scheduled:' + latest.scheduled_task_id,))
    facts = view(queue, ask(queue, owner, 13), schedule_read=True)
    assert 'earlier_accepted_due_local' not in facts
    if damage in ('revoked', 'clipped', 'earlier_changed'):
        assert facts['accepted_due_local'] == [second.isoformat()]
    else:
        assert 'accepted_due_local' not in facts
    assert facts['accepted_window_incomplete']
    assert 'explain the incomplete records' in timing_guidance(facts)


@pytest.mark.parametrize('variant', ['same_chat', 'damaged', 'clipped', 'missing', 'other_chat'])
def test_coincident_alert_times_cannot_establish_which_receipt_matched(ready, monkeypatch, variant):
    queue, atomic, context = ready
    owner = atomic.task.user
    users = V2UserStore(queue.db_path)
    users.set_timezone('UTC', owner)
    due, _, _ = create(ready, delegated=False)
    if variant == 'other_chat':
        users.bind_address(user_id=owner, integration_id='telegram-test', provider_key='telegram',
                           provider_user_id='456')
    latest = schedule_door(queue, owner, due, destination=456 if variant == 'other_chat' else 123)
    queue._owner_schedule_clock = lambda: due + timedelta(seconds=1)
    sent = []
    deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                          send=lambda **kw: sent.append(kw['text']) or str(800 + len(sent)), stopping=lambda: False)
    assert sorted(sent) == ['Check the door', 'Check the oven']
    if variant in ('damaged', 'clipped'):
        with queue._connect() as conn:
            conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='' WHERE message_id=?",
                         (latest.scheduled_task_id,))
    if variant == 'clipped':
        monkeypatch.setattr(owner_schedules, 'MAX_SCHEDULES', 1)
    if variant == 'missing':
        with queue._connect() as conn:
            conn.execute("DELETE FROM v2_conversation_events WHERE source_message_id=?",
                         ('outbound:scheduled:' + latest.scheduled_task_id,))
    for number, read in [(12, False), (13, True)]:
        facts = view(queue, ask(queue, owner, number), schedule_read=read)
        if variant == 'other_chat':
            assert facts['accepted_due_local'] == [due.isoformat()]
            assert 'ambiguous_receipt_time' not in facts
        else:
            assert 'accepted_due_local' not in facts and 'earlier_accepted_due_local' not in facts
            assert facts.get('ambiguous_receipt_time') or facts.get('accepted_window_incomplete')
            if variant in ('same_chat', 'damaged'):
                assert facts['ambiguous_receipt_time']
                assert 'Overlapping due times' in timing_guidance(facts)
        assert not any(text in str(facts) for text in [latest.scheduled_task_id, *sent])


@pytest.mark.parametrize('spelling', ['offset', 'zulu', 'fraction', 'changed_clock', 'shifted_omitted', 'legacy_omitted'])
@pytest.mark.parametrize('clipped', [False, True])
def test_changed_schedule_cannot_hide_a_collision(ready, monkeypatch, spelling, clipped):
    queue, atomic, context = ready
    owner = atomic.task.user
    due, first_id, _ = create(ready, delegated=False)
    latest = schedule_door(queue, owner, due)
    queue._owner_schedule_clock = lambda: due + timedelta(seconds=3)
    sent = []
    deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                          send=lambda **kw: sent.append(kw['text']) or str(800 + len(sent)), stopping=lambda: False)
    assert len(sent) == 2
    replacement = {
        'offset': due.astimezone(timezone(timedelta(minutes=345))).isoformat(),
        'zulu': due.isoformat().replace('+00:00', 'Z'),
        'fraction': due.isoformat(timespec='microseconds').replace('+00:00', '0+00:00'),
        'changed_clock': (due + timedelta(seconds=1)).isoformat(),
        'shifted_omitted': (due + timedelta(seconds=1)).isoformat(),
        'legacy_omitted': (due + timedelta(seconds=1)).isoformat(),
    }[spelling]
    with queue._connect() as conn:
        conn.execute("UPDATE v2_scheduled_tasks SET schedule_json=json_set(schedule_json,'$.run_at',?) "
                     "WHERE scheduled_task_id=?", (replacement, latest.scheduled_task_id))
        if clipped:
            monkeypatch.setattr(owner_schedules, 'MAX_SCHEDULES', 1)
            # Exercise the invalid record both inside and outside the window.
            target = first_id if spelling == 'changed_clock' else latest.scheduled_task_id
            conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='' WHERE message_id=?",
                         (target,))
        if spelling == 'legacy_omitted':
            conn.execute("UPDATE v2_owner_telegram_replies SET scheduled_due_at=NULL, acceptance_observed_at=NULL")
    task = ask(queue, owner, 12)
    facts = view(queue, task, schedule_read=True)
    assert 'accepted_due_local' not in facts and 'earlier_accepted_due_local' not in facts
    assert facts.get('ambiguous_receipt_time') or facts.get('accepted_window_incomplete')
    if clipped and spelling not in ('changed_clock', 'legacy_omitted'):
        assert facts.get('ambiguous_receipt_time')
    if spelling in ('shifted_omitted', 'legacy_omitted'):
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import planning_checks_locked
        with queue._connect() as conn:
            evidence = planning_checks_locked(conn, task, queue._owner_schedule_clock(), timezone.utc,
                                              schedule_read=True, target=due)
            assert evidence.get('accepted_window_incomplete') or evidence.get('ambiguous_receipt_time')
            assert not any(key in evidence for key in ('accepted_due_local', 'earlier_accepted_due_local',
                                                      'acceptance_observed_local'))


@pytest.mark.parametrize('value', [None, 42, False, '2026-12-25', '2026-12-25T12:45:00',
    '2026-12-25T12:45:00+00:60', '2026-12-25T12:45:00.1234567Z', '2026-12-25T12:45:00+24:00',
    '2026-02-29T12:45:00+00:00', '0001-01-01T00:00:00+01:00'])
def test_receipt_lookup_requires_a_single_exact_instant(value):
    assert owner_schedules.receipt_target({'receipt_due_at': value}) is None


@pytest.mark.parametrize('change', ['valid', 'other_chat', 'forwarded', 'revoked', 'expired',
                                    'cancelled', 'stale_claim', 'altered_actor', 'withdrawn_receipt'])
def test_receipt_lookup_rechecks_chat_permission_and_claim(ready, change):
    queue, atomic, context = ready
    owner = atomic.task.user
    users = V2UserStore(queue.db_path)
    users.set_timezone('UTC', owner)
    due, key, grant = create(ready)
    now = due + timedelta(seconds=1)
    queue._owner_schedule_clock = lambda: now
    sent = []
    deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                          send=lambda **kw: sent.append(kw['text']) or '725', stopping=lambda: False)
    if change == 'other_chat':
        users.bind_address(user_id=owner, integration_id='telegram-test', provider_key='telegram',
                           provider_user_id='456')
    current = ask(queue, owner, 12, chat=456 if change == 'other_chat' else 123, forwarded=change == 'forwarded')
    claim = queue.claim_next()
    task = TaskState.from_message(claim.message, message_id=current.message_id)
    task.task_id = current.message_id
    invocation = SimpleNamespace(task=task, messages=queue, claim_receipt=claim.claim_receipt,
                                 cancellation_checker=lambda: False)
    local = due.astimezone(ZoneInfo('Asia/Kathmandu')).isoformat()
    args = {'receipt_due_at': local}
    assert owner_schedules.receipt_target(dict(args, review_commitments=True)) is None
    assert owner_schedules.receipt_target(args) == due
    assert owner_schedules.receipt_target({'receipt_due_at': due.isoformat().replace('+00:00', 'Z')}) == due
    if change in ('other_chat', 'forwarded'):
        assert not owner_schedules.valid_schedules_observation(owner, args,
            {'status': 'complete', 'receipt_verification': 'accepted', 'accepted_due_local': [due.isoformat()]},
            context=invocation)
        if change == 'other_chat':
            assert owner_schedules.execute_owner_schedules(args, context=invocation) == {
                'status': 'complete', 'receipt_verification': 'inconclusive'}
        return
    result = owner_schedules.execute_owner_schedules(args, context=invocation)
    assert result == {'status': 'complete', 'receipt_verification': 'accepted', 'accepted_due_local': [due.isoformat()]}
    assert key not in str(result) and sent == ['Check the oven'] and sent[0] not in str(result)
    if change == 'revoked':
        update(queue, grant, 'revoke')
    elif change == 'expired':
        now += timedelta(minutes=2)
    elif change == 'cancelled':
        invocation.cancellation_checker = lambda: True
    elif change == 'stale_claim':
        invocation.claim_receipt = context.claim_receipt
    elif change == 'altered_actor':
        task.user = 'other'
    elif change == 'withdrawn_receipt':
        with queue._connect() as conn:
            conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='' WHERE message_id=?", (key,))
    assert owner_schedules.valid_schedules_observation(owner, args, result, context=invocation) == (change == 'valid')
