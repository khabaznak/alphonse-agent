"""A refused cancellation should direct the next decision to live evidence for that target."""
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


@pytest.mark.parametrize('case', ['direct', 'mixed', 'paused', 'read', 'repeat', 'other', 'new_turn'])
def test_refusal_guidance_uses_current_private_target(monkeypatch, case):
    question, answer = ('¿Cuánto es seis por ocho?', 'Son 48.') if case == 'mixed' else ('', '')
    save = 'En cinco minutos recuérdame revisar la puerta.'
    cancel = ('Cancela el aviso de la puerta. ' + question).strip()
    prompts = [save, cancel] if case != 'other' else ['En diez minutos recuérdame regar.', save, cancel]
    refusal_turn = len(prompts)
    if case == 'new_turn':
        prompts.append('Ahora sí, cancela el aviso de la puerta.')
    plans = []
    reviews = []

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            turn = len(fake.inbox)
            purpose = request.metadata.get('owner_reasoning_review')
            if purpose == 'schedule_scope':
                reviews.append(turn)
                value = dict(supported=turn != refusal_turn)
                if turn < refusal_turn:
                    value.update(requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
                if 'receipt_completes_request' in request.output_schema['required']:
                    value.update(receipt_completes_request=True)
                if turn == refusal_turn and case == 'paused':
                    runtime.owner_schedule_store.pause_task(target)
            elif purpose == 'schedule_independent':
                value = dict(answer=answer)
            elif purpose == 'schedule_recovery':
                data = json.loads(request.prompt.split('\n\n', 1)[1])
                if case == 'paused':
                    assert 'same_chat_checks' not in data
                else:
                    check, = data['same_chat_checks']
                    assert check['scheduled_task_id'] == target and check['cancellation_refused']
                    assert check['delivery'] == 'pending'
                    assert 'reminder_options' not in data
                value = dict(supported=True, claimed_changes=[], independent_request=question,
                             independent_reply=answer)
            else:
                step = sum(t == turn for t, _ in plans)
                plans.append((turn, request.prompt))
                if step == 0:
                    if turn < refusal_turn:
                        door = prompts[turn - 1] == save
                        due = datetime.now(timezone.utc) + timedelta(minutes=5 if door else 10)
                        args = dict(request_quote=prompts[turn - 1], run_at=due.isoformat(),
                                    reminder={'message': 'Revisa la puerta.' if door else 'Riega.'})
                    else:
                        args = dict(request_quote=prompts[turn - 1], operation='cancel', scheduled_task_id=target)
                    value = dict(kind='tool', text=None, arguments=args, tool_id='native.scheduled_task',
                                 reply_language='es')
                elif case == 'read' and step == 1 and turn == refusal_turn:
                    value = dict(kind='tool', text=None, arguments={}, tool_id='native.owner_schedules')
                elif case == 'repeat' and step == 1 and turn == refusal_turn:
                    args = dict(request_quote=cancel, operation='cancel', scheduled_task_id=target)
                    value = dict(kind='tool', text=None, arguments=args, tool_id='native.scheduled_task')
                else:
                    text = ('No pude verificar la cancelación. ' + answer).strip()
                    value = dict(kind='answer', text=text, tool_id=None, arguments=None)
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
                if turn == refusal_turn - 1:
                    target = records[-1]['id']
        finally:
            daemon.stop()

    assert reviews == list(range(1, len(prompts) + 1))
    assert [r['operation'] for r in fake.commits] == (
        ['create'] * (refusal_turn - 1) + (['cancel'] if case == 'new_turn' else []))
    assert records[-1]['status'] == {'paused': 'paused', 'new_turn': 'cancelled'}.get(case, 'active')
    if case == 'mixed':
        assert answer in fake.sent[-1]['text']
    followups = [prompt for turn, prompt in plans if turn == refusal_turn]
    assert len(followups) == (3 if case in ('read', 'repeat') else 2)
    assert 'cancellation_refused' not in followups[0]
    assert all('cancellation_refused' not in prompt for turn, prompt in plans if turn != refusal_turn)
    for prompt in followups[1:]:
        if case == 'paused':
            assert 'cancellation_refused' not in prompt
            continue
        checks, _ = json.JSONDecoder().raw_decode(re.search(r'"same_chat_checks"\s*:\s*(\[.*)', prompt).group(1))
        refused, = [item for item in checks if item.get('cancellation_refused')]
        assert refused['scheduled_task_id'] == target and refused['delivery'] == 'pending'
        assert 'material gap or changed evidence' in prompt
