"""Only an identical rejected proposal can avoid another recovery review."""
from datetime import datetime, timedelta, timezone
import json
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_grants import manage_grants
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import STATE_KEY
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


@pytest.mark.parametrize('case', ['same', 'same_again', 'revision', 'pause', 'read', 'question', 'grant', 'newer'])
def test_repeat_denied_schedule_reply(monkeypatch, case):
    save = 'In five minutes remind me to take out the cake.'
    cancel = 'Cancel the cake reminder.'
    false = 'The reminder was cancelled.'
    correction = 'I could not cancel it.'
    plans, reviews = [], []

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            turn = len(fake.inbox)
            purpose = request.metadata.get('owner_reasoning_review')
            if purpose == 'schedule_scope':
                value = dict(supported=turn == 1)
                if turn == 1:
                    value.update(requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
                if 'receipt_completes_request' in request.output_schema['required']:
                    value.update(receipt_completes_request=True)
            elif purpose == 'schedule_recovery':
                data = json.loads(request.prompt.split('\n\n', 1)[1])
                reviews.append((turn, data))
                changed = data['proposed_reply'] == correction
                claims = [] if changed else [dict(operation='cancel', id=target)]
                value = dict(supported=changed, claimed_changes=claims, independent_request='', independent_reply='')
                if 'cancel_choices' in request.output_schema['required']:
                    value['cancel_choices'] = []
                    value['unrelated_request'] = ''
            else:
                step = sum(t == turn for t, _ in plans)
                plans.append((turn, request.prompt))
                if case == 'newer' and turn == 3:
                    value = dict(kind='answer', tool_id=None, text='48.', arguments=None)
                elif step == 0:
                    if turn == 1:
                        due = datetime.now(timezone.utc) + timedelta(minutes=5)
                        args = dict(request_quote=save, run_at=due.isoformat(), reminder={'message': 'Take out the cake.'})
                    else:
                        args = dict(request_quote=cancel, operation='cancel', scheduled_task_id=target)
                    value = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args, reply_language='en')
                elif step == 2 and case == 'read':
                    value = dict(kind='tool', tool_id='native.owner_schedules', text=None, arguments={})
                else:
                    if step == 2 and case == 'pause':
                        runtime.owner_schedule_store.pause_task(target)
                    if step == 2 and case == 'grant':
                        destination, = manage_grants(queue, {'action': 'list'})['destinations']
                        manage_grants(queue, dict(action='allow', destination=destination['destination'],
                                      version=destination['version'], confirm_create=True, confirm_manage=True,
                                      activity=None, expires_at=None))
                    if step == 2 and case == 'newer':
                        fake.offer('Keep it. What is six times eight?')
                        while time.monotonic() < deadline:
                            with queue._connect() as conn:
                                if conn.execute("""SELECT 1 FROM v2_owner_telegram_ingress
                                    WHERE provider_message_id='3'""").fetchone():
                                    break
                            time.sleep(.01)
                    text = correction if step == 2 and case == 'revision' else false
                    kind = 'question' if step == 2 and case == 'question' else 'answer'
                    value = dict(kind=kind, tool_id=None, text='Saved.' if turn == 1 else text, arguments=None)
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    with dojo.telegram_session('offline', lambda event: None, prompt=save, zone='UTC', transport=Owner) as session:
        queue, owner, runtime, daemon, fake = session
        deadline = time.monotonic() + 15
        daemon.start()
        try:
            prompts = [save, cancel] + ([cancel] if case == 'same_again' else [])
            for turn, prompt in enumerate(prompts, 1):
                fake.offer(prompt)
                expected = 3 if turn == 2 and case == 'newer' else turn
                _, (record,) = _wait(queue, owner, deadline, expected, 0)
                target = record['id']
            if case == 'grant':
                with queue._connect() as conn:
                    raw, = conn.execute("""SELECT c.task_state_json FROM v2_task_checkpoints c
                        JOIN v2_owner_telegram_ingress i ON c.task_id=i.message_id
                        WHERE i.provider_message_id='2'""").fetchone()
                assert json.loads(raw)['metadata'][STATE_KEY]['state']['blocker'] == 'candidate_evidence_changed_or_revoked'
        finally:
            daemon.stop()

    assert [c['operation'] for c in fake.commits] == ['create']
    assert record['status'] == ('paused' if case == 'pause' else 'active')
    assert len(fake.sent) == expected and all(send['text'] != false for send in fake.sent)
    assert any('A schedule reply was not verified' in prompt for _, prompt in plans)
    assert reviews[0][1]['proposed_reply'] == false
    if case in ('same', 'same_again', 'grant'):
        for turn in range(2, len(prompts) + 1):
            assert sum(t == turn for t, _ in plans) == 3
            assert sum(t == turn for t, _ in reviews) == 1
    else:
        assert len(reviews) == 2
        if case == 'revision':
            assert reviews[1][1]['proposed_reply'] == correction
            assert 'original reminder is still active' in fake.sent[-1]['text']
        elif case == 'read':
            assert reviews[1][1]['schedule_reads'] and not reviews[0][1]['schedule_reads']
