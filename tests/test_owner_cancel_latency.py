"""A paused commitment can still matter to authorization and to the final reply."""
from datetime import datetime, timedelta, timezone
import json
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_cancel import direct_cancel_evidence, sole_active_target
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


@pytest.mark.parametrize('case', ['unrelated', 'related', 'active', 'mixed', 'resumed'])
def test_telegram_cancel_with_other_work(monkeypatch, case):
    other = 'garden lights' if case != 'related' else 'upstairs oven'
    prompts = [f'In five minutes remind me to check the {other}.',
               'In three minutes remind me to check the kitchen oven.',
               'Cancel the kitchen oven reminder.']
    if case == 'mixed':
        prompts[-1] += ' What is six times eight?'
    calls = []
    reviews = []
    confirmation = 'I cancelled the reminder before it was sent.'
    answer = 'The kitchen oven reminder was cancelled.'
    if case == 'mixed':
        answer += ' Six times eight is 48.'
    if case == 'resumed':
        answer = 'I could not confirm the change.'

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            review = request.metadata.get('owner_reasoning_review')
            turn = len(fake.inbox)
            first = not any(number == turn for number, _ in calls)
            calls.append((turn, review or 'plan'))
            if review:
                data = json.loads(request.prompt.split('\n\n', 1)[1])
                value = dict(supported=True)
                if turn < 3:
                    value.update(requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
                elif review == 'schedule_recovery':
                    value.update(claimed_changes=[], independent_request='', independent_reply='')
                elif review == 'schedule_scope':
                    reviews.append(data)
                    if 'receipt_completes_request' in request.output_schema['required']:
                        value.update(receipt_completes_request=case not in ('related', 'mixed'))
                    if case == 'resumed':
                        runtime.owner_schedule_store.resume_task(earlier)
            elif first:
                if turn < 3:
                    due = datetime.now(timezone.utc) + timedelta(minutes=5 if turn == 1 else 3)
                    args = dict(request_quote=prompts[turn - 1], run_at=due.isoformat(),
                                reminder={'message': 'Check the ' + (other if turn == 1 else 'kitchen oven') + '.'})
                else:
                    args = dict(request_quote=prompts[-1], operation='cancel', scheduled_task_id=target)
                value = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args, reply_language='en')
            else:
                value = dict(kind='answer', tool_id=None, text='Saved.' if turn < 3 else answer, arguments=None)
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    with dojo.telegram_session('offline', lambda event: None, prompt=prompts[0], zone='UTC', transport=Owner) as session:
        queue, owner, runtime, daemon, fake = session
        deadline = time.monotonic() + 15
        daemon.start()
        try:
            for turn, prompt in enumerate(prompts, 1):
                fake.offer(prompt)
                _, records = _wait(queue, owner, deadline, turn, 0)
                if turn == 1:
                    earlier = records[0]['id']
                    if case != 'active':
                        runtime.owner_schedule_store.pause_task(earlier)
                if turn == 2:
                    target = records[1]['id']
        finally:
            daemon.stop()

    review, = reviews
    assert {item['scheduled_task_id']: item['prompt'] for item in review['existing_commitments']} == {
        earlier: prompts[0], target: prompts[1]}
    assert review.get('receipt_if_cancelled') == (None if case == 'active' else confirmation)
    assert [row['status'] for row in records] == [
        'active' if case in ('active', 'resumed') else 'paused', 'active' if case == 'resumed' else 'cancelled']
    assert len(fake.sent) == 3
    if case == 'resumed':
        assert fake.sent[-1]['text'] != confirmation
        assert not any(row['operation'] == 'cancel' for row in fake.commits)
    else:
        expected = ['plan', 'schedule_scope'] + ([] if case == 'unrelated' else ['plan'])
        assert [step for number, step in calls if number == 3] == expected
        assert fake.sent[-1]['text'] == (confirmation if case == 'unrelated' else answer)


def test_receipt_requires_exactly_one_active_target_and_no_runnable_peers():
    active = dict(scheduled_task_id='a', status='active')
    paused = dict(scheduled_task_id='b', status='paused', next_run_at=None)
    assert sole_active_target([active, paused], 'a')
    assert not sole_active_target([active, paused], 'b')
    assert not sole_active_target([paused], 'b')
    assert not sole_active_target([active, dict(paused, next_run_at='unexpected')], 'a')
    assert not sole_active_target([active, dict(paused, status='unknown')], 'a')


def test_direct_projection_keeps_context_and_only_removes_matching_work():
    due = '2026-12-28T19:00:00+00:00'
    request = 'Me dijo “cancela el aviso de la cena”. No lo canceles.'
    row = dict(scheduled_task_id='a', prompt='Avísame de la cena.', next_run_at=due, status='active',
               last_result_due_at=None, timezone='UTC', schedule_json=json.dumps(dict(kind='once', run_at=due)))
    target = dict(id='a', prompt=row['prompt'], name='Cocina', next_run_at=due,
                  message='Revisar cena.', status='active')
    action = dict(operation='cancel', scheduled_task_id='a', request_quote=request)
    evidence = dict(owner_request=request, proposed_action=action, target=target, existing_commitments=[row],
                    owner_timezone='UTC', owner_time=dict(timezone='UTC', sampled_local=due),
                    recent_conversation=[dict(role='user', content='Espera…', content_truncated=True)],
                    receipt_if_cancelled='Cancelé.', receipt_if_already_accepted='Ya era tarde.')
    projection = direct_cancel_evidence(evidence)
    assert projection['owner_request'] == request
    assert projection['only_pending_reminder']['name'] == 'Cocina'
    assert projection['recent_conversation'] == evidence['recent_conversation']
    assert 'existing_commitments' not in projection
    assert evidence['proposed_action']['request_quote'] == request
    for changed in (
        dict(corrections=['No lo canceles.']),
        dict(subsequent_messages=['Espera.']),
        dict(proposed_action=dict(action, request_quote='cancela el aviso de la cena')),
        dict(target=dict(target, delivery='accepted')),
        dict(target=dict(target, id='b')),
        dict(existing_commitments=[row, dict(row, status='paused')]),
        dict(existing_commitments=[dict(row, prompt='Otro aviso')]),
        dict(existing_commitments=[dict(row, timezone='Europe/Madrid')]),
        dict(existing_commitments=[dict(row, schedule_json=json.dumps(dict(kind='daily')))]),
    ):
        full = evidence | changed
        assert direct_cancel_evidence(full) is full
