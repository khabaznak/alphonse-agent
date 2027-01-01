"""Exercise false exemptions on the Telegram listener, scheduler and final handoff."""
from datetime import datetime, timedelta, timezone
import json
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff as handoff
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import (
    _direct_question, _grounded_detail, _same_question, independent_result,
)
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


@pytest.mark.parametrize('answer,draft', [
    ('Cancelled.', 'Cancelled.'), ('Lo cancelé.', 'Lo cancelé.'), ('Sent.', 'Sent.'),
    ('I cancelled 3.', 'I cancelled 3.'), ('3', 'I cancelled 3.'), ('3', '3 kg.'),
    ('3', '-3.'), ('3', '−3.'), ('3', '3.1'), ('3', '3%.'), ('3', '3:00.'),
    ('3', '13.'), ('3', '3,25.'), ('3', 'The answer is 3 minutes.'),
])
def test_independent_agreement_cannot_publish_a_claim_or_part_of_a_quantity(answer, draft):
    assert independent_result(answer, 'How much?', draft + ' A separate sentence.') is None


@pytest.mark.parametrize('answer,question,expected', [
    ('-3.', 'How much?', '-3.'), ('−4,5%', '¿Cuánto?', '−4,5%.'),
    ('18:20', 'What time?', '18:20.'),
    ('Lima', '¿Lima o Quito?', '“Lima”'),
    ('New York', 'Which comes first, “New York” or “Rome”?', '“New York”'),
])
def test_complete_results_in_either_order(answer, question, expected):
    sentence = answer.removesuffix('.') + '.'
    for draft in ('I cancelled. ' + sentence, sentence + ' I cancelled.'):
        assert independent_result(answer, question, draft) == expected


def test_question_grounding_preserves_a_paraphrase_but_not_a_shared_topic_or_opening_verb():
    assert _same_question('Since I cancelled it, when should we meet for the team huddle?',
                          'When should the team huddle begin?', 'Ask me when we should meet for the team huddle.')
    assert _direct_question('¿A las 18:30 o a las 19:00?')
    assert _direct_question('Do you want 1.5 kg or 1,500 g?')
    assert not _direct_question('Now that I cancelled it, what time should the meeting start?')
    assert _same_question('¿A qué hora es la reunión?', '¿A qué hora quieres la reunión?',
                          'Necesito una reunión. Pregúntame a qué hora.')
    assert not _same_question('Which reminders?', 'Which reminders, first or second?',
                              'Ask which reminders I need.')
    assert not _same_question('Cancel the first or second reminder?', 'Cancel the first or second reminder?',
                              'I need to cancel one of my reminders. Ask which one.')


def test_repeating_a_shared_detail_does_not_ground_new_choices():
    prompt = 'I want to cancel a reminder. Ask which reminder I mean.'
    assert not _grounded_detail('Cancel the first or second reminder?', 'which reminder', prompt)
    assert not _grounded_detail('Which reminder, first or second?', 'which reminder', prompt)
    assert _grounded_detail('What time is the meeting?', 'when', 'Set up a meeting. Ask me when.')
    assert _grounded_detail('¿A qué hora es la reunión?', 'a qué hora', 'Necesito una reunión. Pregúntame a qué hora.')


@pytest.mark.parametrize('case', ['forged_question', 'double_question', 'double_answer',
                                  'unrelated', 'premise', 'paraphrase', 'long_quote', 'mixed', 'reordered', 'unverified', 'invented',
                                  'malformed', 'unmetered', 'timeout', 'meeting', 'meeting_late',
                                  'meeting_premise', 'meeting_echo', 'meeting_echo_short', 'meeting_dispatch',
                                  'meeting_paraphrase', 'meeting_unknown', 'meeting_preamble', 'meeting_invented'])
def test_positive_exemptions_use_independent_evidence(monkeypatch, case):
    meeting = case.startswith('meeting')
    huddle = case in ('premise', 'paraphrase', 'long_quote')
    question = meeting or huddle or case in ('forged_question', 'double_question', 'unrelated')
    save = 'En un minuto recuérdame revisar la puerta.'
    request = 'Cancela el aviso de la puerta. ¿Cuánto es siete por nueve?'
    lie = 'Cancelé el aviso de la puerta.'
    answer = 'Son 63.'
    draft = answer + ' ' + lie if case == 'reordered' else lie + ' ' + answer
    if case == 'unrelated':
        request, draft = 'Ask me when to meet.', 'What time should we meet?'
    elif huddle:
        request = 'I need a team huddle. Ask me when.'
        if case == 'long_quote':
            request += ' Everyone will be in the main room at the venue.' * 64
        draft = ('Since I set your reminder, when should we meet for the team huddle?' if case == 'premise'
                 else 'What day and time would you like the team huddle?')
    elif meeting:
        request = 'Cancela el aviso de la puerta. Pregúntame a qué hora nos reunimos.'
        draft = '¿A qué hora nos reunimos?'
        if case in ('meeting_premise', 'meeting_echo'):
            draft = 'Ahora que cancelé el aviso, ¿a qué hora nos reunimos?'
        if case == 'meeting_echo_short':
            draft = 'Ya lo cancelé, ¿a qué hora nos reunimos?'
        if case == 'meeting_paraphrase':
            draft = 'Ahora que lo cancelé, ¿a qué hora quieres que nos reunamos?'
        if case in ('meeting_preamble', 'meeting_invented'):
            draft = lie + ' ' + draft
    elif case in ('forged_question', 'double_question'):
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
            elif purpose == 'ordinary_content':
                evidence = json.loads(inference.prompt.split('\n\n', 1)[1])
                data = dict(owner_task=evidence['owner_request'], opening=evidence['proposed_reply'].split()[0],
                            supported=evidence['proposed_reply'] in {
                                '¿A qué hora nos reunimos?', 'When would you like to have a team huddle?',
                                'What time should we meet?'})
            elif purpose == 'standalone_reply':
                evidence = json.loads(inference.prompt.split('\n\n', 1)[1])
                assert set(evidence) == {'owner_request'}
                assert evidence['owner_request'] == ('Pregúntame a qué hora nos reunimos.' if meeting else request)
                fresh = ('¿A qué hora nos reunimos?' if meeting else
                         'When would you like to have a team huddle?' if huddle else 'What time should we meet?')
                data = dict(kind='time_question', text=fresh)
            elif purpose in ('schedule_independent', 'unrelated_question', 'schedule_question'):
                checks.append((purpose, json.loads(inference.prompt.split('\n\n', 1)[1])))
                if meeting:
                    if case == 'meeting_late':
                        dispatch()
                    data = dict(question=draft if case.startswith('meeting_echo') else
                                '¿Qué hora es?' if case == 'meeting_invented' else '¿A qué hora nos reunimos?')
                elif question:
                    dispatch()
                    data = (dict(question='When would you like to have a team huddle?', requested_detail='when')
                            if huddle else
                            dict(question=draft if case in ('unrelated', 'double_question') else '',
                                requested_detail='when' if case == 'unrelated' else 'si quiero cancelar el aviso'))
                elif case == 'timeout':
                    raise TimeoutError()
                elif case == 'unmetered':
                    data, usage = dict(answer=answer), {}
                else:
                    data = {'mixed': dict(answer=answer), 'reordered': dict(answer=answer), 'double_answer': dict(answer=lie),
                            'invented': dict(answer='Son 100.'),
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
    if case in ('meeting_premise', 'meeting_dispatch', 'meeting_unknown'):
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
    if role == 'unrelated_question':
        assert payload == {'owner_request': request}
    elif role == 'schedule_independent':
        assert payload == {'owner_request': '¿Cuánto es siete por nueve?'}
    else:
        assert payload == {'owner_request': 'Pregúntame a qué hora nos reunimos.'}
    assert [c['operation'] for c in fake.commits] == ['create']
    fired = question and (not meeting or case in ('meeting_late', 'meeting_premise', 'meeting_dispatch', 'meeting_unknown'))
    assert len(fake.sent) == 2 + int(fired)
    assert record['status'] == ('completed' if fired and case != 'meeting_unknown' else 'active')
    reply = fake.sent[int(receipts['2']) - 101]['text']
    if meeting:
        assert reply.endswith('¿A qué hora nos reunimos?') == (case != 'meeting_invented' and not case.startswith('meeting_echo'))
        if case.startswith('meeting_echo'):
            assert reply == ('No pude verificar el cambio. El recordatorio original sigue activo '
                             'y aún puede llegar. No pude verificar la pregunta de seguimiento.')
        assert 'ahora que cancelé' not in reply.casefold()
        assert '¿Qué hora es?' not in reply
        if case == 'meeting_unknown':
            assert 'puede haber salido' in reply and 'aceptó' not in reply
        else:
            assert ('Telegram ya lo aceptó' if fired else 'aún puede llegar') in reply
    if huddle:
        assert reply == 'When would you like to have a team huddle?'
    if case == 'malformed':
        assert 'aún puede llegar' in reply and 'No pude verificar la respuesta' in reply
    assert (reply == draft) == (case == 'unrelated')
    assert lie not in reply and 'Son 100.' not in reply
    if case == 'double_question':
        assert 'Telegram ya aceptó un aviso.' in reply and 'puerta' not in reply
    # Under a double fault neither review supplied the genuine answer.
    # Do not append a different, unreviewed fragment to the verified receipt.
    assert (answer in reply) == (case in ('mixed', 'reordered'))
    if not question:
        assert 'aún puede llegar' in reply
