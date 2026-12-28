"""Exercise a direct cancellation when acceptance overtakes the independent review."""
from datetime import datetime, timedelta, timezone
import json
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop import owner_schedule_cancel
from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff as handoff
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_delivery import reminder_receipt_digest
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import STATE_KEY
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


@pytest.mark.parametrize('case', ['accepted', 'spanish', 'mixed', 'unknown', 'lost', 'legacy'])
def test_late_cancellation_receipt(monkeypatch, case):
    save = 'In a minute remind me to check the oven.'
    cancel = 'Cancela el aviso del horno.' if case == 'spanish' else 'Cancel the oven reminder.'
    if case == 'mixed':
        cancel += ' What is seven times eight?'
    fallback = 'I could not cancel the reminder.' + (' Seven times eight is 56.' if case == 'mixed' else '')
    calls, reviews, fenced = [], [], []

    def advance():
        future = datetime.now(timezone.utc) + timedelta(minutes=2)
        queue._owner_schedule_clock = lambda: future
        while time.monotonic() < deadline:
            with queue._connect() as conn:
                _, rows = _ledger(conn, owner.user_id)
            if rows[0]['delivery'] == ('started_unconfirmed' if case == 'lost' else 'provider_accepted'):
                if case == 'legacy':
                    with queue._connect() as conn:
                        conn.execute('UPDATE v2_owner_telegram_replies SET reminder_receipt_sha256=NULL WHERE message_id=?',
                                     (key,))
                return
            time.sleep(.02)
        raise TimeoutError('missing alert delivery')

    dispatch = handoff.dispatch_once

    def intercept(path, mid, *, verify, send):
        def checked(conn, reply):
            if case == 'accepted' and len(fake.inbox) == 2 and not fenced:
                with monkeypatch.context() as changed:
                    changed.setattr(owner_schedule_cancel, 'subsequent_updates_locked',
                                    lambda *args: (('newer', 'Actually, leave it active.'),))
                    with pytest.raises(handoff.TelegramReplyUnavailable):
                        verify(conn, reply)
                for column in ('reply_provider_message_id', 'scheduled_due_at', 'reminder_receipt_sha256'):
                    conn.execute('SAVEPOINT receipt_probe')
                    try:
                        conn.execute(f'UPDATE v2_owner_telegram_replies SET {column}=? WHERE message_id=?',
                                     ('123456', key))
                        with pytest.raises(handoff.TelegramReplyUnavailable):
                            verify(conn, reply)
                        if column == 'reply_provider_message_id':
                            # Even an internally valid *different* receipt cannot
                            # replace the one used to select the late notice.
                            row = conn.execute('SELECT * FROM v2_owner_telegram_replies WHERE message_id=?',
                                               (key,)).fetchone()
                            conn.execute('UPDATE v2_owner_telegram_replies SET reminder_receipt_sha256=? WHERE message_id=?',
                                         (reminder_receipt_digest(row, '123456'), key))
                            with pytest.raises(handoff.TelegramReplyUnavailable):
                                verify(conn, reply)
                    finally:
                        conn.execute('ROLLBACK TO receipt_probe')
                        conn.execute('RELEASE receipt_probe')
                fenced.append(mid)
            return verify(conn, reply)
        return dispatch(path, mid, verify=checked, send=send)

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            review = request.metadata.get('owner_reasoning_review')
            turn = len(fake.inbox)
            calls.append((turn, review or 'plan'))
            if review == 'schedule_scope':
                value = dict(supported=True)
                if turn == 1:
                    value.update(requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
                else:
                    reviews.append(json.loads(request.prompt.split('\n\n', 1)[1]))
                    advance()
                if 'receipt_completes_request' in request.output_schema['required']:
                    value['receipt_completes_request'] = turn == 1 or case != 'mixed'
            elif calls.count((turn, 'plan')) == 1:
                args = dict(request_quote=save, run_at=(datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat(),
                            reminder={'message': 'Check oven.', 'confirmation': 'Saved for {date} at {time}.'})
                if turn == 2:
                    args = dict(operation='cancel', request_quote=cancel, scheduled_task_id=key)
                value = dict(kind='tool', tool_id='native.scheduled_task', arguments=args, text=None)
                if turn == 1 or case != 'unknown':
                    value['reply_language'] = 'es-MX' if turn == 2 and case == 'spanish' else 'en'
            else:
                value = dict(kind='answer', tool_id=None, arguments=None, text=fallback if turn == 2 else 'Saved.')
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 10, 'output_tokens': 10})

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    monkeypatch.setattr(handoff, 'dispatch_once', intercept)
    with dojo.telegram_session('offline', lambda _: None, prompt=save, zone='UTC', transport=Owner) as session:
        queue, owner, _, daemon, fake = session
        deadline = time.monotonic() + 15
        daemon.start()
        try:
            fake.offer(save)
            _, records = _wait(queue, owner, deadline, 1, 0)
            key = records[0]['id']
            if case == 'lost':
                fake.lose_receipt_for = records[0]['text']
            fake.offer(cancel)
            replies, records = _wait(queue, owner, deadline, 2, 0)
        finally:
            daemon.stop()
        with queue._connect() as conn:
            mid = conn.execute("SELECT message_id FROM v2_owner_telegram_ingress WHERE provider_message_id='2'").fetchone()[0]
            raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                          (mid,)).fetchone()[0])
            assert handoff.verify_finalized_telegram_reply_locked(conn, mid)
            history = conn.execute('SELECT content FROM v2_conversation_events WHERE source_message_id=?',
                                   ('outbound:owner:' + mid,)).fetchone()[0]
    assert [c['operation'] for c in fake.commits] == ['create']
    assert len(fake.sent) == 3 and fake.sent[1]['text'] == 'Check oven.'
    assert history == fake.sent[int(replies['2']) - 101]['text']
    review, = reviews
    fast = case in ('accepted', 'spanish')
    assert [role for turn, role in calls if turn == 2] == ['plan', 'schedule_scope'] + ([] if fast else ['plan'])
    assert bool(fenced) == (case == 'accepted')
    if fast:
        assert history == review['receipt_if_already_accepted']
        assert ('Si te llega' if case == 'spanish' else 'disregard') in history
        assert 'Telegram' in history and history != review['receipt_if_cancelled']
        state = raw['metadata'][STATE_KEY]['state']
        assert not state['evidence_sources'] and state['status'] == 'completed'
        rejection, = state['action_rejections'].values()
        assert rejection['reason'] == 'owner_cancel_provider_accepted'
    else:
        assert history == fallback
