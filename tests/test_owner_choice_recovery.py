"""A refused cancellation need not become a request for input."""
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


@pytest.mark.parametrize('case', ['clear', 'accepted', 'unconfirmed', 'omitted', 'partial', 'expired',
                                  'both_wrong', 'ordinal', 'missing_receipt'])
def test_refresh_without_revealing_unlisted_options(monkeypatch, case):
    single = case in ('clear', 'accepted', 'unconfirmed')
    prompts = (['In one minute remind me to check the oven.', 'Cancel the oven reminder.'] if single else
               ['En un minuto recuérdame revisar la entrada.', 'En tres minutos recuérdame revisar la terraza.',
                'Quiero cancelar uno de los dos avisos. Pregúntame cuál.'])
    labels = ['Check the oven.'] if single else ['Revisa la entrada.', 'Revisa la terraza.']
    draft = ('I cancelled it. Any other questions?' if single else '¿Cancelo el de la entrada o el de la terraza?')
    if case == 'ordinal':
        prompts[-1] = 'Quiero cancelar uno de los avisos. Pregúntame cuál.'
        draft = '¿Cancelo el primero o el segundo?'
    plans = []
    reviews = []

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            turn = len(fake.inbox)
            purpose = request.metadata.get('owner_reasoning_review')
            if purpose == 'schedule_scope':
                value = dict(supported=turn < len(prompts))
                if value['supported']:
                    value.update(requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
                if 'receipt_completes_request' in request.output_schema['required']:
                    value.update(receipt_completes_request=True)
            elif purpose:
                reviews.append(purpose)
                value = dict(supported=True, cancel_choices=[records[1]['id']] if case == 'partial' else [],
                             unrelated_request=prompts[-1] if case in ('both_wrong', 'ordinal') else '')
                if purpose == 'unrelated_question':
                    assert json.loads(request.prompt.split('\n\n', 1)[1]) == {'owner_request': prompts[-1]}
                    value = dict(question=draft, requested_detail='cuál') if case == 'ordinal' else dict(supported=True)
                if single:
                    value.update(claimed_changes=[], independent_request='', independent_reply='')
            else:
                first = turn not in plans
                plans.append(turn)
                if first and turn <= len(labels):
                    due = datetime.now(timezone.utc) + timedelta(minutes=2 * turn - 1)
                    args = dict(request_quote=prompts[turn - 1], run_at=due.isoformat(),
                                reminder={'message': labels[turn - 1]})
                    value = dict(kind='tool', tool_id='native.scheduled_task', arguments=args, text=None)
                elif first and single:
                    args = dict(request_quote=prompts[-1], operation='cancel', scheduled_task_id=records[0]['id'])
                    value = dict(kind='tool', tool_id='native.scheduled_task', arguments=args, text=None)
                elif turn == len(prompts):
                    value = dict(kind='question', tool_id=None, arguments=None, text=draft)
                else:
                    value = dict(kind='answer', tool_id=None, arguments=None, text='Saved.' if single else 'Listo.')
                if first:
                    value['reply_language'] = 'en' if single else 'es'
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    dispatch = handoff.dispatch_once
    advanced = []

    def race(path, mid, **kwargs):
        if len(fake.inbox) == len(prompts) and not advanced and case != 'clear':
            advanced.append(True)
            if case in ('unconfirmed', 'missing_receipt'):
                fake.lose_receipt_for = labels[0]
            future = datetime.now(timezone.utc) + timedelta(minutes=4 if case == 'expired' else 2)
            queue._owner_schedule_clock = lambda: future
            while time.monotonic() < deadline:
                with queue._connect() as conn:
                    _, now = _ledger(conn, owner.user_id)
                if now[int(case == 'expired')]['delivery'] in ('provider_accepted', 'started_unconfirmed'):
                    break
                time.sleep(.02)
            else:
                raise TimeoutError('expected a scheduler send')
        return dispatch(path, mid, **kwargs)

    monkeypatch.setattr(handoff, 'dispatch_once', race)
    with dojo.telegram_session('offline', lambda _: None, prompt=prompts[0], zone='UTC', transport=Owner) as session:
        queue, owner, _, daemon, fake = session
        deadline = time.monotonic() + 15
        daemon.start()
        try:
            for turn, prompt in enumerate(prompts, 1):
                fake.offer(prompt)
                replies, records = _wait(queue, owner, deadline, turn, 0)
        finally:
            daemon.stop()

    reply = fake.sent[int(replies[str(len(prompts))]) - 101]['text']
    assert reviews == (['question', 'unrelated_question'] if case in ('both_wrong', 'ordinal') else
                       ['schedule_recovery' if single else 'question'])
    assert [r['operation'] for r in fake.commits] == ['create'] * len(labels)
    assert len(fake.sent) == len(prompts) + int(case != 'clear') + int(case == 'expired')
    assert draft not in reply and '?' not in reply
    if case == 'clear':
        assert 'still active' in reply and records[0]['status'] == 'active'
    elif case == 'accepted':
        assert 'Telegram already accepted' in reply and 'still active' not in reply
    elif case == 'unconfirmed':
        assert 'may already have gone out' in reply and 'accepted' not in reply
    else:
        assert 'entrada' not in reply and 'terraza' not in reply
        assert ('dime cuál' in reply) == (case != 'expired')
        assert ('Queda un aviso pendiente.' in reply) == (case != 'expired')
        if case == 'missing_receipt':
            assert 'sin confirmación' in reply and 'aceptó' not in reply
        else:
            assert ('Telegram ya aceptó 2 avisos.' if case == 'expired' else 'Telegram ya aceptó un aviso.') in reply
