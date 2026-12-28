"""Exercise false exemptions on the Telegram listener, scheduler and final handoff."""
from datetime import datetime, timedelta, timezone
import json
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff as handoff
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


@pytest.mark.parametrize('case', ['forged_question', 'unrelated', 'mixed', 'unverified', 'invented',
                                  'malformed', 'unmetered', 'timeout', 'meeting', 'meeting_late',
                                  'meeting_dispatch', 'meeting_unknown', 'meeting_preamble', 'meeting_invented'])
def test_positive_exemptions_use_independent_evidence(monkeypatch, case):
    meeting = case.startswith('meeting')
    question = meeting or case in ('forged_question', 'unrelated')
    save = 'En un minuto recuérdame revisar la puerta.'
    request = 'Cancela el aviso de la puerta. ¿Cuánto es siete por nueve?'
    lie = 'Cancelé el aviso de la puerta.'
    answer = 'Son 63.'
    draft = lie + ' ' + answer
    if case == 'unrelated':
        request, draft = 'Ask me when to meet.', 'What time should we meet?'
    elif meeting:
        request = 'Cancela el aviso de la puerta. Pregúntame a qué hora nos reunimos.'
        draft = '¿A qué hora nos reunimos?'
        if case in ('meeting_preamble', 'meeting_invented'):
            draft = lie + ' ' + draft
    elif case == 'forged_question':
        request, draft = 'Pregúntame si quiero cancelar el aviso.', '¿Cancelo el aviso de la puerta?'
    checks = []
    plans = []

    def dispatch():
        future = datetime.now(timezone.utc) + timedelta(minutes=2)
        queue._owner_schedule_clock = lambda: future
        while time.monotonic() < deadline:
            with queue._connect() as conn:
                _, items = _ledger(conn, owner.user_id)
            if items[0]['delivery'] in ('provider_accepted', 'started_unconfirmed'):
                return
            time.sleep(.02)
        raise TimeoutError('expected one alert')

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, inference):
            turn = len(fake.inbox)
            purpose = inference.metadata.get('owner_reasoning_review')
            usage = dict(input_tokens=120, output_tokens=22)
            if purpose == 'schedule_scope':
                data = dict(supported=turn == 1)
                if turn == 1:
                    data.update(requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
                if 'receipt_completes_request' in inference.output_schema['required']:
                    data['receipt_completes_request'] = True
            elif purpose == 'question':
                data = dict(supported=True, cancel_choices=[], unrelated_request=request)
            elif purpose == 'schedule_recovery' and meeting:
                data = dict(supported=True, claimed_changes=[], independent_request='', independent_reply='',
                            cancel_choices=[], unrelated_request='Pregúntame a qué hora nos reunimos.')
            elif purpose == 'schedule_recovery':
                data = dict(supported=True, claimed_changes=[], independent_request='¿Cuánto es siete por nueve?',
                            independent_reply=lie)
            elif purpose in ('schedule_independent', 'unrelated_question', 'schedule_question'):
                checks.append((purpose, json.loads(inference.prompt.split('\n\n', 1)[1])))
                if meeting:
                    if case == 'meeting_late':
                        dispatch()
                    data = dict(question='¿Qué hora es?' if case == 'meeting_invented' else '¿A qué hora nos reunimos?')
                elif question:
                    dispatch()
                    data = dict(supported=case == 'unrelated')
                elif case == 'timeout':
                    raise TimeoutError()
                elif case == 'unmetered':
                    data, usage = dict(answer=answer), {}
                else:
                    data = {'mixed': dict(answer=answer), 'invented': dict(answer='Son 100.'),
                            'unverified': dict(answer=''), 'malformed': dict(supported=True)}[case]
            else:
                first = turn not in plans
                plans.append(turn)
                if first and (turn == 1 or not question or meeting):
                    if turn == 1:
                        due = datetime.now(timezone.utc) + timedelta(minutes=1)
                        args = dict(request_quote=save, run_at=due.isoformat(), reminder={'message': 'Revisa la puerta.'})
                    else:
                        args = dict(request_quote=request, operation='cancel', scheduled_task_id=target)
                    data = dict(kind='tool', text=None, arguments=args, tool_id='native.scheduled_task')
                else:
                    data = dict(kind='question' if turn == 2 and question else 'answer', arguments=None,
                                text='Hecho.' if turn == 1 else draft, tool_id=None)
                if first:
                    data['reply_language'] = 'en' if case == 'unrelated' else 'es'
            return InferenceResult(json_value=data, raw_response=json.dumps(data), usage=usage)

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    if case in ('meeting_dispatch', 'meeting_unknown'):
        send = handoff.dispatch_once

        def delayed(path, mid, **kwargs):
            if len(fake.inbox) == 2 and len(fake.sent) == 1:
                dispatch()
            return send(path, mid, **kwargs)

        monkeypatch.setattr(handoff, 'dispatch_once', delayed)
    with dojo.telegram_session('offline', lambda _: None, prompt=save, zone='UTC', transport=Owner) as session:
        queue, owner, _, daemon, fake = session
        deadline = time.monotonic() + 20
        daemon.start()
        try:
            fake.offer(save)
            _, (record,) = _wait(queue, owner, deadline, 1, 0)
            target = record['id']
            if case == 'meeting_unknown':
                fake.lose_receipt_for = record['text']
            fake.offer(request)
            receipts, (record,) = _wait(queue, owner, deadline, 2, 0)
        finally:
            daemon.stop()
    role, payload = checks[0]
    assert role == ('schedule_question' if meeting else 'unrelated_question' if question else 'schedule_independent')
    assert payload == {'owner_request': request, 'proposed_reply': draft}
    assert [c['operation'] for c in fake.commits] == ['create']
    fired = question and (not meeting or case in ('meeting_late', 'meeting_dispatch', 'meeting_unknown'))
    assert len(fake.sent) == 2 + int(fired)
    assert record['status'] == ('completed' if fired and case != 'meeting_unknown' else 'active')
    reply = fake.sent[int(receipts['2']) - 101]['text']
    if meeting:
        assert reply.endswith('¿A qué hora nos reunimos?') == (case != 'meeting_invented')
        assert '¿Qué hora es?' not in reply
        if case == 'meeting_unknown':
            assert 'puede haber salido' in reply and 'aceptó' not in reply
        else:
            assert ('Telegram ya lo aceptó' if fired else 'aún puede llegar') in reply
    assert (reply == draft) == (case == 'unrelated')
    assert lie not in reply and 'Son 100.' not in reply
    assert (answer in reply) == (case == 'mixed')
    if not question:
        assert 'aún puede llegar' in reply
