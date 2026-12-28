"""A failed cancellation review must report only the live, verified alert state."""
from datetime import datetime, timedelta
import json

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff as handoff
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import deliver_due_reminders
from test_owner_cancel_updates import _later
from test_owner_reminder_grants import update
from test_owner_telegram_cancel_failure import _send, _timeout
from test_owner_telegram_handoff import ready


def _deliver(ready, key, *, accepted=True):
    queue, _, context = ready
    with queue._connect() as conn:
        due = conn.execute('SELECT next_run_at FROM v2_scheduled_tasks WHERE scheduled_task_id=?', (key,)).fetchone()[0]
    queue._owner_schedule_clock = lambda: datetime.fromisoformat(due) + timedelta(seconds=2)
    alerts = []
    for _ in range(2):
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
            send=lambda **kw: alerts.append(kw) or ('821' if accepted else ''), stopping=lambda: False)
    assert len(alerts) == 1


@pytest.mark.parametrize('accepted', [True, False])
@pytest.mark.parametrize('language', ['en', 'es-MX'])
def test_interrupted_review_rechecks_accepted_and_uncertain_sends(ready, accepted, language):
    atomic, key, _ = _timeout(ready, before=True, language=language)
    _deliver(ready, key, accepted=accepted)
    assert _send(atomic) == {
        ('en', True): 'I couldn’t cancel the reminder. Telegram already accepted it. I can’t confirm delivery to your device.',
        ('en', False): 'I couldn’t confirm the cancellation. The alert may already have gone out. '
                       'Check this chat before requesting another.',
        ('es-MX', True): 'No pude cancelar el aviso. Telegram ya lo aceptó. No puedo confirmar que llegó a tu dispositivo.',
        ('es-MX', False): 'No pude confirmar la cancelación. El aviso puede haber salido. '
                          'Revisa este chat antes de pedir otro.',
    }[language, accepted]


@pytest.mark.parametrize('damage', ['id', 'hash', 'missing_hash', 'due', 'recipient', 'origin', 'grant', 'newer', 'binding',
                                    'reservation', 'goal', 'retired'])
def test_cancel_review_proof_fails_closed(ready, damage):
    queue, _, _ = ready
    atomic, key, grant = _timeout(ready, before=True, delegated=True)
    if damage == 'grant':
        update(queue, grant, 'revoke')
    elif damage == 'newer':
        _later(queue, 44, 'Never mind, keep the reminder.')
    elif damage in ('binding', 'reservation', 'goal'):
        mid = atomic.task.message_id
        with queue._connect() as conn:
            raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                          (mid,)).fetchone()[0])
            if damage == 'goal':
                raw['goal'] = 'Another change.'
            else:
                field = 'binding' if damage == 'binding' else 'reservation_id'
                raw['metadata']['owner_cancel_review'][field] = 'changed'
            conn.execute('UPDATE v2_task_checkpoints SET task_state_json=? WHERE task_id=?', (json.dumps(raw), mid))
    else:
        _deliver(ready, key)
        with queue._connect() as conn:
            sql = {
                'id': "UPDATE v2_owner_telegram_replies SET reply_provider_message_id='different' WHERE message_id=?",
                'hash': "UPDATE v2_owner_telegram_replies SET reminder_receipt_sha256='damaged' WHERE message_id=?",
                'missing_hash': 'UPDATE v2_owner_telegram_replies SET reminder_receipt_sha256=NULL WHERE message_id=?',
                'due': "UPDATE v2_owner_telegram_replies SET scheduled_due_at='other' WHERE message_id=?",
                'recipient': "UPDATE v2_owner_telegram_replies SET chat_id='456' WHERE message_id=?",
                'origin': 'DELETE FROM v2_owner_schedule_telegram_origins WHERE scheduled_task_id=?',
                'retired': "UPDATE v2_scheduled_tasks SET status='cancelled' WHERE scheduled_task_id=?",
            }[damage]
            assert conn.execute(sql, (key,)).rowcount == 1
    assert _send(atomic) == 'I couldn’t finish this request or confirm the outcome.'


def test_pending_draft_must_follow_delivery_before_dispatch(ready, monkeypatch):
    atomic, key, _ = _timeout(ready, before=True)
    dispatch = handoff.dispatch_once
    sent = []

    def race(path, mid, **options):
        _deliver(ready, key)
        return dispatch(path, mid, **options)

    monkeypatch.setattr(handoff, 'dispatch_once', race)
    with pytest.raises(handoff.TelegramReplyUnavailable):
        handoff.send_failure_reply(atomic.queue, atomic.receipt, atomic.task, cancelled=lambda: False,
                                   send=lambda **kw: sent.append(kw) or '730')
    assert not sent
    monkeypatch.setattr(handoff, 'dispatch_once', dispatch)
    assert 'Telegram already accepted it.' in _send(atomic)
