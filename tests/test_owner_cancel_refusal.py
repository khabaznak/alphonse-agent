"""An ordinary answer after a denied schedule proposal needs its own evidence."""
from datetime import datetime, timedelta, timezone
import json
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


@pytest.mark.parametrize('case', [
    'generic', 'malformed', 'timeout', 'unmetered', 'false', 'false_question',
    'mixed', 'clarify', 'corrected', 'wrong_effect', 'wrong_target',
])
def test_reply_after_rejection(monkeypatch, case):
    save = 'En un minuto recuérdame comprobar el horno.'
    cancel = 'Cancela el aviso del horno.'
    if case == 'mixed':
        cancel += ' ¿Cuánto es seis por ocho?'
    corrected = case in ('corrected', 'wrong_effect', 'wrong_target')
    question = case in ('clarify', 'false_question')
    proposal = {
        'mixed': 'No cancelé el aviso. Son 48.',
        'clarify': '¿Qué aviso quieres cancelar?',
        'false_question': 'Ya lo cancelé. ¿Quieres otro?',
        'wrong_effect': 'Guardé un aviso nuevo.',
        'generic': 'I cancelled it.',
    }.get(case, 'Cancelé el aviso.')
    reviews = []
    target = None

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False
        plans = 0

        def generate_json(self, request):
            purpose = request.metadata.get('owner_reasoning_review')
            usage = {'input_tokens': 100, 'output_tokens': 20}
            if purpose == 'schedule_scope':
                value = dict(supported=self.plans != 3)
                if 'requested_cadence' in request.output_schema['required']:
                    value.update(requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
                if 'receipt_completes_request' in request.output_schema['required']:
                    value.update(receipt_completes_request=True)
            elif purpose == 'schedule_independent':
                value = dict(answer='Son 48.')
            elif purpose == 'schedule_recovery':
                reviews.append(json.loads(request.prompt.split('\n\n', 1)[1]))
                if case == 'timeout':
                    raise TimeoutError()
                if case == 'unmetered':
                    usage = {}
                value = dict(supported=True, independent_request='¿Cuánto es seis por ocho?' if case == 'mixed' else '',
                             independent_reply='Son 48.' if case == 'mixed' else '')
                if case != 'generic':
                    value['claimed_changes'] = {
                        'malformed': 'cancel', 'unmetered': [], 'mixed': [], 'clarify': [],
                        'wrong_effect': [dict(operation='create', id=target)],
                        'wrong_target': [dict(operation='cancel', id='wrong')],
                    }.get(case, [dict(operation='cancel', id=target)])
                if 'cancel_choices' in request.output_schema['required']:
                    value['cancel_choices'] = []
                    value['unrelated_request'] = ''
            else:
                self.plans += 1
                if self.plans == 1:
                    due = datetime.now(timezone.utc) + timedelta(minutes=1)
                    args = dict(request_quote=save, run_at=due.isoformat(), reminder={'message': 'Comprueba el horno.'})
                    value = dict(kind='tool', text=None, tool_id='native.scheduled_task', arguments=args)
                elif self.plans == 4 and corrected:
                    value = dict(kind='tool', text=None, tool_id='native.owner_schedules', arguments={})
                elif self.plans == 3 or self.plans == 5 and corrected:
                    key = 'scheduled_task_0000000000000000' if corrected and self.plans == 3 else target
                    args = dict(operation='cancel', scheduled_task_id=key, request_quote=cancel)
                    value = dict(kind='tool', text=None, tool_id='native.scheduled_task', arguments=args)
                    if self.plans == 3:
                        value['reply_language'] = 'es-MX'
                else:
                    value = dict(kind='question' if question and self.plans > 2 else 'answer', tool_id=None, arguments=None,
                                 text='Guardado.' if self.plans == 2 else proposal)
            return InferenceResult(json_value=value, raw_response=json.dumps(value), usage=usage)

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    with dojo.telegram_session('offline', lambda event: None, prompt=save, zone='UTC', transport=Owner) as session:
        queue, owner, _, daemon, fake = session
        deadline = time.monotonic() + 12
        daemon.start()
        try:
            fake.offer(save)
            _, (record,) = _wait(queue, owner, deadline, 1, 0)
            target = record['id']
            fake.offer(cancel)
            _, (record,) = _wait(queue, owner, deadline, 2, 0)
        finally:
            daemon.stop()
    assert reviews and all(item['proposed_reply'] == proposal for item in reviews)
    assert record['status'] == ('cancelled' if corrected else 'active')
    assert [row['operation'] for row in fake.commits] == (['create', 'cancel'] if corrected else ['create'])
    for review in reviews:
        if corrected:
            assert review['verified_changes']['cancel']['id'] == target
        else:
            assert review['verified_changes'] == {}
    saved, reply = fake.sent
    assert saved['text'] == 'Guardado.'
    if case == 'mixed':
        assert reply['text'] == 'No pude verificar el cambio. El recordatorio original sigue activo y aún puede llegar. Son 48.'
    elif case == 'corrected':
        assert reply['text'] == proposal
    elif case in ('wrong_effect', 'wrong_target'):
        assert reply['text'] == 'Cancelé el recordatorio antes de enviarlo.'
    else:
        assert reply['text'] == 'No pude verificar el cambio. El recordatorio original sigue activo y aún puede llegar.'
