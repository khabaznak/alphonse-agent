"""Grant races with a real fenced checkpoint, SQLite receipts and simulated Telegram."""
from datetime import datetime
import json

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_delivery import stage_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import send_failure_reply
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import verified_telegram_origin_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import deliver_due_reminders
from alphonse.agent_v2.evaluation import dojo_reminder_revocation
from test_owner_reminder_grants import update
from test_owner_reminder_management import _fixture, _review
from test_owner_telegram_handoff import ready


def _proposal(ready):
    atomic, store, due, grant, args = _fixture(ready)
    review = _review(atomic, store, args)
    reservation = atomic.reserve(expected_version=atomic.version, reservation_id='scope', kind='model',
        amounts=dict(actions=0, model_calls=1, input_tokens=100, output_tokens=50), now_ms=102,
        selected_decision=review['decision'], projection_fingerprint=review['projection_fingerprint'])
    atomic.settle_model(expected_version=reservation.version, reservation_id='scope', outcome='success',
        input_tokens=3, output_tokens=2, reviewed_decision=review['decision'],
        projection_fingerprint=review['projection_fingerprint'])
    return atomic, due, grant, review


def _failure(atomic):
    sent = []
    status = send_failure_reply(atomic.queue, atomic.receipt, atomic.task, cancelled=lambda: False,
                                send=lambda **kw: sent.append(kw) or '733')
    assert status == 'provider_accepted'
    reply, = sent
    assert reply['chat_id'] == '123'
    text = reply['text']
    assert all(fragment not in text for fragment in ('Test lights', 'Test sound', 'Prepare the room', 'scheduled_task_'))
    return text


def test_revocation_during_review_uses_settled_reply_language():
    events = []
    result = dojo_reminder_revocation.run(events.append)
    assert result['revocation_exercised'] and not result['timed_out']
    revoked, = [row for row in events if row['event'] == 'revoked']
    assert revoked['cancelled'] == 1
    assert result['original_send_suppressed'] and not result['changes']
    assert result['schedule_count'] == 1 and result['records'][0]['delivery'] is None
    assert datetime.fromisoformat(result['observed_until']) > datetime.fromisoformat(result['original_due'])
    _, reply = result['fake_telegram_sends']
    assert 'Cambió el permiso' in reply['text'] and 'No programé otro' in reply['text']
    assert 'aviso puntual' in reply['text'] and 'equipo' not in reply['text']


@pytest.mark.parametrize('change', ['revoke', 'pause', 'replace', 'expired', 'unchanged'])
def test_only_withdrawn_same_chat_grant_yields_a_grant_notice(ready, change):
    queue, _, _ = ready
    atomic, _, grant, _ = _proposal(ready)
    if change in ('revoke', 'pause'):
        update(queue, grant, change)
    elif change == 'replace':
        update(queue, grant, 'allow', confirm_create=True, confirm_manage=False, activity=None, expires_at=None)
    elif change == 'expired':
        queue._owner_schedule_clock = lambda: datetime.fromisoformat(grant['expires_at'])
    text = _failure(atomic)
    if change == 'unchanged':
        assert 'permission changed' not in text
    elif change == 'expired':
        assert 'Don’t rely' in text and 'cancelled' not in text
    else:
        assert 'cancelled before' in text and 'one-time reminder' in text


def test_after_save_replaces_only_a_staged_conversation_reply(ready):
    queue, _, _ = ready
    atomic, _, grant, review = _proposal(ready)
    atomic.manage_owner_reminder(**review)
    with atomic._transaction() as conn:
        origin = verified_telegram_origin_locked(conn, atomic.task.message_id)
        stale = {k: origin[k] for k in ('owner_id', 'message_id', 'provider_user_id', 'chat_id',
                                        'integration_id', 'provider_message_id')}
        stale['text'] = 'Test sound reminder saved'
        stage_locked(conn, stale, verify=lambda _, candidate: candidate == stale)
    assert update(queue, grant, 'revoke')['cancelled'] == 1
    assert 'updated reminder was cancelled' in _failure(atomic)


@pytest.mark.parametrize('case', ['accepted', 'unconfirmed', 'missing', 'altered_text', 'altered_destination',
                                  'blank_id', 'altered_marker', 'altered_origin'])
def test_revocation_after_dispatch_never_replays_or_claims_device_delivery(ready, case):
    queue, _, context = ready
    atomic, due, grant, review = _proposal(ready)
    key = review['decision']['arguments']['scheduled_task_id']
    queue._owner_schedule_clock = lambda: due
    attempts = []

    def deliver():
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
            send=lambda **kw: attempts.append(kw) or ('' if case == 'unconfirmed' else '725'), stopping=lambda: False)

    deliver()
    assert len(attempts) == 1
    assert update(queue, grant, 'revoke')['cancelled'] == 0
    with queue._connect() as conn:
        if case == 'missing':
            conn.execute('DELETE FROM v2_owner_telegram_replies WHERE message_id=?', (key,))
        if case == 'altered_text':
            conn.execute("UPDATE v2_owner_telegram_replies SET text='Other' WHERE message_id=?", (key,))
        if case == 'altered_destination':
            conn.execute("UPDATE v2_owner_telegram_replies SET chat_id='222' WHERE message_id=?", (key,))
        if case == 'blank_id':
            conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='' WHERE message_id=?", (key,))
        if case == 'altered_marker':
            mid = atomic.task.message_id
            raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                          (mid,)).fetchone()[0])
            raw['metadata']['owner_reminder_grant_review']['target'] = 'another'
            conn.execute('UPDATE v2_task_checkpoints SET task_state_json=? WHERE task_id=?', (json.dumps(raw), mid))
        if case == 'altered_origin':
            conn.execute("UPDATE v2_scheduled_tasks SET payload_json='{}' WHERE scheduled_task_id=?", (key,))
    text = _failure(atomic)
    assert 'cancelled' not in text and 'was saved' not in text
    if case == 'accepted':
        assert 'Telegram already accepted' in text and 'can’t confirm delivery' in text
    elif case in ('unconfirmed', 'blank_id', 'missing'):
        assert 'may already have gone out' in text
    else:
        assert 'permission changed' not in text and 'accepted' not in text
    deliver()
    assert len(attempts) == 1
