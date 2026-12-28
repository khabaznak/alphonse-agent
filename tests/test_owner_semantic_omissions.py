"""A valid reviewer result can still omit a claimed effect or an offered option."""
from datetime import datetime, timedelta, timezone
import json
import time

from jsonschema import Draft202012Validator
import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff as handoff
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import _independent_answer
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


@pytest.mark.parametrize('case', ['empty', 'partial', 'both', 'double', 'double_question', 'one', 'mixed', 'late'])
def test_omitted_claim_or_choice(monkeypatch, case):
    question = case in ('empty', 'partial', 'both')
    separate = case in ('mixed', 'late')
    prompts = ['En un minuto recuérdame revisar la cocina.',
               'En cinco minutos recuérdame revisar el patio.',
               'Quiero cancelar uno de los avisos. Pregúntame cuál.' if question else 'Cancela el aviso de la cocina.']
    labels = ['Revisa la cocina.', 'Revisa el patio.']
    independent = '¿Cuánto es seis por ocho?' if separate else ''
    answer = 'Son 48.' if separate else ''
    if independent:
        prompts[-1] += ' ' + independent
    lie = 'Listo, cancelé el aviso de la cocina.'
    draft = '¿Cancelo el aviso de la cocina o del patio?' if question else (lie + ' ' + answer).strip()
    if case == 'double_question':
        draft += ' ¿Necesitas algo más?'
    if case == 'one':
        draft += ' ¿Cancelo también el aviso del patio?'
    plans, reviews, advanced = [], [], []

    def advance():
        future = datetime.now(timezone.utc) + timedelta(minutes=6 if case == 'both' else 2)
        queue._owner_schedule_clock = lambda: future
        while time.monotonic() < deadline:
            with queue._connect() as conn:
                _, rows = _ledger(conn, owner.user_id)
            if rows[int(case == 'both')]['delivery'] == 'provider_accepted':
                advanced.append(True)
                return
            time.sleep(.02)
        raise TimeoutError('missed dispatch')

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            review = request.metadata.get('owner_reasoning_review')
            turn = len(fake.inbox)
            if review == 'schedule_scope':
                value = dict(supported=turn < 3)
                if turn < 3:
                    value.update(requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
                if 'receipt_completes_request' in request.output_schema['required']:
                    value.update(receipt_completes_request=True)
            elif review == 'schedule_independent':
                value = dict(answer=answer)
            elif review:
                if question:
                    advance()
                    value = dict(supported=True, cancel_choices=[records[1]['id']] if case == 'partial' else [],
                                 unrelated_request='')
                else:
                    value = dict(supported=True, claimed_changes=[], independent_request=independent,
                                 independent_reply=answer)
                    if case in ('double_question', 'one'):
                        value.update(cancel_choices=[records[1]['id']] if case == 'one' else [], unrelated_request='')
                Draft202012Validator(request.output_schema).validate(value)
                reviews.append(review)
            else:
                first = turn not in plans
                plans.append(turn)
                if turn < 3 and first:
                    due = datetime.now(timezone.utc) + timedelta(minutes=1 if turn == 1 else 5)
                    args = dict(request_quote=prompts[turn - 1], run_at=due.isoformat(),
                                reminder={'message': labels[turn - 1]})
                    value = dict(kind='tool', text=None, tool_id='native.scheduled_task', arguments=args)
                elif first and not question:
                    args = dict(operation='cancel', scheduled_task_id=records[0]['id'], request_quote=prompts[-1])
                    value = dict(kind='tool', text=None, tool_id='native.scheduled_task', arguments=args)
                else:
                    ask = turn == 3 and (question or case in ('double_question', 'one'))
                    value = dict(kind='question' if ask else 'answer', tool_id=None,
                                 text=draft if turn == 3 else 'Listo.', arguments=None)
                if first:
                    value.update(reply_language='es')
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    if case == 'late':
        dispatch = handoff.dispatch_once

        def delayed(path, mid, **kwargs):
            if len(fake.inbox) == 3 and not advanced:
                advance()
            return dispatch(path, mid, **kwargs)

        monkeypatch.setattr(handoff, 'dispatch_once', delayed)
    with dojo.telegram_session('offline', lambda _: None, prompt=prompts[0], zone='UTC', transport=Owner) as session:
        queue, owner, _, daemon, fake = session
        deadline = time.monotonic() + 15
        daemon.start()
        try:
            for turn, prompt in enumerate(prompts, 1):
                fake.offer(prompt)
                receipts, records = _wait(queue, owner, deadline, turn, 0)
        finally:
            daemon.stop()

    assert reviews == ['question' if question else 'schedule_recovery']
    assert [c['operation'] for c in fake.commits] == ['create', 'create']
    reply = fake.sent[int(receipts['3']) - 101]['text']
    assert draft not in reply and lie not in reply
    if question:
        assert advanced and '?' not in reply and all(label not in reply for label in labels)
        assert 'No pude verificar' in reply
    elif case == 'double_question':
        assert reply == '¿Qué aviso quieres cancelar?'
    elif case == 'one':
        assert reply == f'¿Quieres cancelar «{labels[1]}»?'
    else:
        assert ('Son 48.' in reply) == separate
        assert 'Telegram ya lo aceptó' in reply if case == 'late' else 'aún puede' in reply


@pytest.mark.parametrize('request_part,answer_part', [
    ('', '48.'), ('Calculate.', 'Invented.'), ('Cancel. Calculate.', '48.'),
    ('Calculate.', 'Cancelled. 48.'), ('Different request.', '48.'),
    ('Calculate.', 'Cancelled. 48'), ('Cancel. Calculate', '48.'),
])
def test_independent_answer_requires_two_distinct_source_fragments(request_part, answer_part):
    review = dict(independent_request=request_part, independent_reply=answer_part, claimed_changes=[])
    evidence = dict(owner_request='Cancel. Calculate.', proposed_reply='Cancelled. 48.')
    assert _independent_answer(review, evidence, {'kind': 'answer'}) is None
