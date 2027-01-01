"""Standalone receipt, mixed requests and refusal with a real listener and fake provider."""
from datetime import datetime, timedelta, timezone
import json
import re
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait
from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff as handoff


@pytest.mark.parametrize('case', ['standalone', 'spanish', 'mixed', 'refused', 'unknown'])
def test_cancellation_confirmation(monkeypatch, case):
    prompt = 'Remind me to check the oven in one minute.'
    cancel = 'Cancela el aviso del horno.' if case == 'spanish' else 'Cancel the oven reminder.'
    if case == 'mixed':
        cancel += ' What is seven times eight?'
    calls = []
    reviews = []
    confirmation = ('Cancelé el recordatorio antes de enviarlo.' if case == 'spanish' else
                    'I cancelled the reminder before it was sent.')
    answer = 'I cancelled it. Seven times eight is 56.' if case == 'mixed' else 'I cancelled it.'
    if case == 'refused':
        answer = 'Which reminder do you mean?'

    checked = []
    if case == 'standalone':
        dispatch_once = handoff.dispatch_once

        def intercept(path, mid, *, verify, send):
            def check(conn, reply):
                if reply['text'] == confirmation and not checked:
                    key = reviews[1]['proposed_action']['scheduled_task_id']
                    conn.execute('SAVEPOINT probe_staging')
                    try:
                        conn.execute("""INSERT INTO v2_owner_telegram_replies
                            (message_id,owner_id,integration_id,provider_user_id,chat_id,provider_message_id,text,status)
                            VALUES (?,?,'telegram-test','123','123','1','Check oven.','pending')""",
                            (key, reply['owner_id']))
                        assert verify(conn, reply)
                        for field in ('reply_provider_message_id', 'acceptance_observed_at', 'reminder_receipt_sha256'):
                            conn.execute('SAVEPOINT probe_field')
                            conn.execute(f'UPDATE v2_owner_telegram_replies SET {field}=? WHERE message_id=?', ('765', key))
                            with pytest.raises(handoff.TelegramReplyUnavailable):
                                verify(conn, reply)
                            conn.execute('ROLLBACK TO probe_field')
                            conn.execute('RELEASE probe_field')
                        checked.append(key)
                    finally:
                        conn.execute('ROLLBACK TO probe_staging')
                        conn.execute('RELEASE probe_staging')
                return verify(conn, reply)
            return dispatch_once(path, mid, verify=check, send=send)

        monkeypatch.setattr(handoff, 'dispatch_once', intercept)

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            review = request.metadata.get('owner_reasoning_review')
            calls.append(review or 'plan')
            if review:
                data = json.loads(request.prompt.split('\n\n', 1)[1])
                reviews.append(data)
                value = dict(supported=True)
                if review == 'schedule_recovery':
                    assert data['verified_changes'] == {} and data['proposed_reply'] == answer
                    value.update(claimed_changes=[], independent_request='', independent_reply='')
                if 'requested_cadence' in request.output_schema['required']:
                    value.update(requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
                if data.get('proposed_action', {}).get('operation') == 'cancel':
                    value.update(supported=case != 'refused')
                    if 'receipt_completes_request' in request.output_schema['required']:
                        value.update(receipt_completes_request=case != 'mixed')
            elif len(calls) == 1:
                due = datetime.now(timezone.utc) + timedelta(minutes=1)
                args = dict(request_quote=prompt, run_at=due.isoformat(), reminder={'message': 'Check oven.'})
                value = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
            elif len(calls) == 4:
                checks, _ = json.JSONDecoder().raw_decode(re.search(
                    r'"same_chat_checks"\s*:\s*(\[.*)', request.prompt).group(1))
                args = dict(request_quote=cancel, operation='cancel', scheduled_task_id=checks[0]['scheduled_task_id'])
                value = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
                if case != 'unknown':
                    value.update(reply_language='es-MX' if case == 'spanish' else 'en')
            else:
                value = dict(kind='answer', tool_id=None, text='Saved.' if len(calls) == 3 else answer, arguments=None)
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    with dojo.telegram_session('offline', lambda event: None, prompt=prompt, zone='UTC', transport=Owner) as session:
        queue, owner, _, daemon, fake = session
        deadline = time.monotonic() + 12
        daemon.start()
        try:
            for turn, text in enumerate((prompt, cancel), 1):
                fake.offer(text)
                _, records = _wait(queue, owner, deadline, turn, 0)
        finally:
            daemon.stop()
    assert calls[:5] == ['plan', 'schedule_scope', 'plan', 'plan', 'schedule_scope']
    assert reviews[1].get('receipt_if_cancelled') == (None if case == 'unknown' else confirmation)
    if case == 'unknown':
        assert 'only_pending_reminder' not in reviews[1]
        assert reviews[1]['existing_commitments'][0]['prompt'] == prompt
    else:
        review = reviews[1]
        assert review['owner_request'] == cancel
        assert review['only_pending_reminder'] == {
            'prompt': prompt, 'message': 'Check oven.', 'next_run_at': reviews[0]['proposed_action']['run_at']}
        assert review['proposed_action'] == {'operation': 'cancel', 'scheduled_task_id': records[0]['id']}
        assert [turn['content'] for turn in review['recent_conversation']] == [prompt, 'Saved.']
        assert 'existing_commitments' not in review and 'target' not in review
        assert 'Telegram' in review['receipt_if_already_accepted']
    used = case in ('standalone', 'spanish')
    assert len(calls) == (5 if used else 7 if case == 'refused' else 6)
    if case == 'refused':
        assert calls[-1] == 'schedule_recovery'
    assert [record['status'] for record in records] == ['active' if case == 'refused' else 'cancelled']
    assert len(checked) == int(case == 'standalone')
    assert len(fake.sent) == 2
    if case == 'refused':
        assert 'original reminder is still active' in fake.sent[1]['text']
    else:
        assert fake.sent[1]['text'] == (confirmation if used else answer)
